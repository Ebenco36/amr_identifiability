
"""Stage 4E: reconcile Stage 4D source candidates, then audit offset conventions.

No source data are modified. The temporary SQLite database contains pseudonymised
identifiers, is restricted to the local output directory, and is deleted on exit.
Only aggregated outputs are exported. This is a candidate-provenance screen, not
proof of source-event identity or of result availability.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


KEY = (
    "anon_id",
    "pat_enc_csn_id_coded",
    "order_proc_id_coded",
)

SITES = {
    "stanford": 61364,
    "ecuh": 56136,
    "utsw": 39294,
}

TIMES = (
    "order_time_jittered_utc",
    "order_time_jittered",
)

NULL = {
    "",
    "null",
    "none",
    "nan",
    "na",
    "n/a",
    "<na>",
    "<null>",
}

DAY_NS = 86_400_000_000_000

BASELINE = (
    4_850_020,
    2_475_967,
    42,
)

STAGE4D = {
    "stanford": {
        "positive_history_rows": 251710,
        "positive_history_episodes": 20216,
        "near_rows": 177936,
        "exact_rows": 87872,
        "near_episodes": 18068,
        "exact_episodes": 11770,
        "single_candidate_rows": 177173,
        "multiple_candidate_rows": 763,
    },
    "ecuh": {
        "positive_history_rows": 221010,
        "positive_history_episodes": 24253,
        "near_rows": 100226,
        "exact_rows": 99444,
        "near_episodes": 16392,
        "exact_episodes": 16392,
        "single_candidate_rows": 97053,
        "multiple_candidate_rows": 3173,
    },
    "utsw": {
        "positive_history_rows": 156743,
        "positive_history_episodes": 13711,
        "near_rows": 91317,
        "exact_rows": 89909,
        "near_episodes": 11242,
        "exact_episodes": 11242,
        "single_candidate_rows": 89513,
        "multiple_candidate_rows": 1804,
    },
}

METRICS = (
    "near_rows",
    "exact_rows",
    "floor_rows",
    "nearest_rows",
    "single_candidate_rows",
    "multiple_candidate_rows",
    "unique_floor_rows",
    "unique_nearest_rows",
    "row_residual_-1",
    "row_residual_+0",
    "row_residual_+1",
    "unique_residual_-1",
    "unique_residual_+0",
    "unique_residual_+1",
)


# ============================================================
# 1. NORMALISATION AND SOURCE RESOLUTION
# ============================================================

def norm(x):
    return " ".join(
        str(x).strip().casefold().split()
    )


def parse_time(s):
    return pd.to_datetime(
        s.astype(str).str.strip(),
        utc=True,
        errors="coerce",
        format="mixed",
    )


def nanoseconds(s):
    """Convert parsed UTC timestamps to explicit nanoseconds.

    Important:
    pandas datetime64[us] and datetime64[ns] have different
    integer representations.

    Never use astype(int64) without first forcing nanoseconds.
    """

    if s.isna().any():
        raise ValueError(
            "Unparseable timestamp in matching population"
        )

    return (
        s.dt.as_unit("ns")
        .astype("int64")
        .to_numpy()
    )


def source(root, suffix):
    matches = sorted(
        p
        for p in root.rglob(
            f"*microbiology_cultures_{suffix}.csv"
        )
        if p.is_file()
    )

    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one {suffix} source "
            f"under {root}: {matches}"
        )

    return matches[0]


def schema(path, extras):
    cols = pd.read_csv(
        path,
        nrows=0,
    ).columns.tolist()

    ts = next(
        (
            t
            for t in TIMES
            if t in cols
        ),
        None,
    )

    if (
        ts is None
        or not set(
            (*KEY, *extras)
        ).issubset(cols)
    ):
        raise ValueError(
            f"Invalid schema in {path}: {cols}"
        )

    return ts, list(
        dict.fromkeys(
            (*KEY, ts, *extras)
        )
    )


def offset_values(series):
    v = pd.to_numeric(
        series.map(norm),
        errors="coerce",
    ).to_numpy(
        dtype=float
    )

    finite = np.isfinite(v)

    integer = (
        finite
        & (
            v
            == np.floor(
                np.where(
                    finite,
                    v,
                    0,
                )
            )
        )
    )

    return v, integer


# ============================================================
# 2. VALIDATED ELIGIBLE CULTURE POPULATION
# ============================================================

def population(
    path,
    chunksize,
    strict=True,
):
    pops = {
        site: {}
        for site in SITES
    }

    n = 0
    observed = 0
    drugs = set()

    cols = [
        "source_site",
        *KEY,
        "order_time_jittered",
        "antibiotic",
        "is_eligible",
        "ast_observed",
    ]

    for df in pd.read_csv(
        path,
        usecols=cols,
        dtype=str,
        keep_default_na=False,
        na_filter=False,
        chunksize=chunksize,
    ):
        n += len(df)

        if (
            not df["is_eligible"].eq("1").all()
            or not df["ast_observed"].isin(
                ["0", "1"]
            ).all()
        ):
            raise ValueError(
                "Invalid opportunity flags"
            )

        observed += int(
            df["ast_observed"]
            .eq("1")
            .sum()
        )

        drugs.update(
            df["antibiotic"].map(norm)
        )

        unique = df[
            [
                "source_site",
                *KEY,
                "order_time_jittered",
            ]
        ].drop_duplicates()

        for row in unique.itertuples(
            index=False,
            name=None,
        ):
            site = row[0]

            if site not in pops:
                raise ValueError(
                    f"Unexpected site {site}"
                )

            key = tuple(
                str(v).strip()
                for v in row[1:4]
            )

            stamp = str(
                row[4]
            ).strip()

            if any(
                norm(v) in NULL
                for v in (*key, stamp)
            ):
                raise ValueError(
                    "Missing episode key or timestamp"
                )

            old = pops[site].setdefault(
                key,
                stamp,
            )

            if old != stamp:
                raise ValueError(
                    f"Conflicting index timestamp: {site}"
                )

    counts = {
        site: len(records)
        for site, records in pops.items()
    }

    if strict and (
        (n, observed, len(drugs)) != BASELINE
        or counts != SITES
    ):
        raise ValueError(
            f"Baseline mismatch: "
            f"{(n, observed, len(drugs))}, {counts}"
        )

    return pops


# ============================================================
# 3. SQLITE DATABASE
# ============================================================

def init_db(db):
    db.executescript(
        """
        CREATE TABLE history (
            hid INTEGER PRIMARY KEY,
            eid INTEGER NOT NULL,
            patient TEXT NOT NULL,
            org TEXT NOT NULL,
            drug TEXT NOT NULL,
            target_day TEXT NOT NULL,
            target_ns INTEGER NOT NULL,
            offset_days INTEGER NOT NULL
        );

        CREATE TABLE ast (
            patient TEXT NOT NULL,
            source_key TEXT NOT NULL,
            org TEXT NOT NULL,
            drug TEXT NOT NULL,
            source_day TEXT NOT NULL,
            source_ns INTEGER NOT NULL
        );
        """
    )


# ============================================================
# 4. INGEST POSITIVE-OFFSET HISTORICAL RESISTANCE
# ============================================================

def ingest_history(
    db,
    root,
    episodes,
    chunksize,
):
    keys = list(episodes)

    lookup = pd.MultiIndex.from_tuples(
        keys,
        names=KEY,
    )

    if not lookup.is_unique:
        raise ValueError(
            "Nonunique episode keys"
        )

    target = parse_time(
        pd.Series(
            [
                episodes[k]
                for k in keys
            ]
        )
    )

    # Explicit UTC nanosecond conversion.
    target_ns = nanoseconds(target)

    target_day = (
        target.dt.strftime("%Y-%m-%d")
        .to_numpy()
    )

    path = source(
        root,
        "microbial_resistance",
    )

    time_col, cols = schema(
        path,
        (
            "organism",
            "antibiotic",
            "resistant_time_to_culturetime",
        ),
    )

    stats = Counter()

    for df in pd.read_csv(
        path,
        usecols=cols,
        dtype=str,
        keep_default_na=False,
        na_filter=False,
        chunksize=chunksize,
    ):
        for key in KEY:
            df[key] = df[key].str.strip()

        ids = lookup.get_indexer(
            pd.MultiIndex.from_frame(
                df[list(KEY)]
            )
        )

        linked = ids >= 0

        if not linked.any():
            continue

        part = df.loc[linked]
        eids = ids[linked]

        actual = nanoseconds(
            parse_time(
                part[time_col]
            )
        )

        if not np.array_equal(
            actual,
            target_ns[eids],
        ):
            raise ValueError(
                "Historical index timestamps "
                "disagree with population"
            )

        vals, integer = offset_values(
            part[
                "resistant_time_to_culturetime"
            ]
        )

        orgs = (
            part["organism"]
            .map(norm)
            .to_numpy()
        )

        drugs = (
            part["antibiotic"]
            .map(norm)
            .to_numpy()
        )

        complete = np.array(
            [
                o not in NULL
                and d not in NULL
                for o, d in zip(
                    orgs,
                    drugs,
                )
            ],
            dtype=bool,
        )

        valid = (
            integer
            & (vals > 0)
            & complete
        )

        rows = [
            (
                int(eid),
                keys[int(eid)][0],
                o,
                d,
                target_day[int(eid)],
                int(target_ns[int(eid)]),
                int(offset),
            )
            for eid, o, d, offset in zip(
                eids[valid],
                orgs[valid],
                drugs[valid],
                vals[valid],
            )
        ]

        db.executemany(
            """
            INSERT INTO history (
                eid,
                patient,
                org,
                drug,
                target_day,
                target_ns,
                offset_days
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )

        stats["linked_history_rows"] += len(
            part
        )

        stats["positive_history_rows"] += len(
            rows
        )

    db.commit()

    patients = {
        k[0]
        for k in keys
    }

    return stats, patients


# ============================================================
# 5. INGEST RESISTANT SOURCE CULTURES
# ============================================================

def ingest_ast(
    db,
    root,
    patients,
    chunksize,
):
    path = source(
        root,
        "cohort",
    )

    time_col, cols = schema(
        path,
        (
            "organism",
            "antibiotic",
            "susceptibility",
        ),
    )

    stats = Counter()

    for df in pd.read_csv(
        path,
        usecols=cols,
        dtype=str,
        keep_default_na=False,
        na_filter=False,
        chunksize=chunksize,
    ):
        for key in KEY:
            df[key] = df[key].str.strip()

        df = df.loc[
            df["anon_id"].isin(
                patients
            )
        ]

        if df.empty:
            continue

        parsed = parse_time(
            df[time_col]
        )

        org = df["organism"].map(norm)
        drug = df["antibiotic"].map(norm)
        sir = df["susceptibility"].map(norm)

        keep = (
            parsed.notna()
            & sir.eq("resistant")
            & ~org.isin(NULL)
            & ~drug.isin(NULL)
        )

        if not keep.any():
            continue

        part = df.loc[keep]

        parsed = parsed.loc[
            keep
        ]

        # Explicit conversion to nanoseconds.
        ns = nanoseconds(parsed)

        days = (
            parsed.dt.strftime("%Y-%m-%d")
            .to_numpy()
        )

        rows = [
            (
                str(patient),
                "\x1f".join(key),
                o,
                d,
                day,
                int(epoch),
            )
            for (
                patient,
                key,
                o,
                d,
                day,
                epoch,
            ) in zip(
                part["anon_id"],
                part[list(KEY)].itertuples(
                    index=False,
                    name=None,
                ),
                org.loc[keep],
                drug.loc[keep],
                days,
                ns,
            )
        ]

        db.executemany(
            """
            INSERT INTO ast
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            rows,
        )

        stats[
            "resistant_ast_source_rows"
        ] += len(rows)

    db.commit()

    db.executescript(
        """
        CREATE INDEX history_join
        ON history (
            patient,
            org,
            drug
        );

        CREATE INDEX ast_join
        ON ast (
            patient,
            org,
            drug,
            source_day
        );
        """
    )

    return stats


# ============================================================
# 6. TIMESTAMP CONVENTIONS
# ============================================================

def conventions(
    target_ns,
    source_ns,
    offset,
):
    delta = (
        int(target_ns)
        - int(source_ns)
    )

    if delta <= 0:
        raise ValueError(
            "Candidate source time "
            "is not earlier than target"
        )

    floor_days = (
        delta // DAY_NS
    )

    # Nearest day with half-up rounding.
    nearest_days = (
        (2 * delta + DAY_NS)
        // (2 * DAY_NS)
    )

    return (
        floor_days == int(offset),
        nearest_days == int(offset),
        delta / DAY_NS,
    )


# ============================================================
# 7. ROW-LEVEL MATCHING AND RECONCILIATION
# ============================================================

def audit(
    db,
    site,
    expected=None,
    diagnostic_limit=3,
):
    """Match Stage 4D source candidates before comparing conventions."""

    sql = """
        SELECT
            h.hid,
            h.eid,
            h.target_ns,
            h.offset_days,

            CAST(
                julianday(h.target_day)
                - julianday(s.source_day)
                AS INTEGER
            ) - h.offset_days AS residual,

            s.source_key,
            s.source_ns

        FROM history AS h

        JOIN ast AS s
          ON h.patient = s.patient
         AND h.org = s.org
         AND h.drug = s.drug
         AND s.source_day < h.target_day

        WHERE ABS(
            (
                julianday(h.target_day)
                - julianday(s.source_day)
            ) - h.offset_days
        ) <= 1.01

        ORDER BY h.hid
    """

    counts = Counter()

    episode_sets = {
        name: set()
        for name in (
            "near",
            "exact",
            "floor",
            "nearest",
        )
    }

    prev_id = None
    prev_eid = None

    candidates = {}
    examples = []

    def finish():
        if prev_id is None:
            return

        counts["near_rows"] += 1

        episode_sets[
            "near"
        ].add(prev_eid)

        if len(candidates) == 1:
            counts[
                "single_candidate_rows"
            ] += 1
        else:
            counts[
                "multiple_candidate_rows"
            ] += 1

        residuals = {
            value[0]
            for value in candidates.values()
        }

        for residual in (-1, 0, 1):
            if residual in residuals:
                counts[
                    f"row_residual_{residual:+d}"
                ] += 1

        if 0 in residuals:
            counts["exact_rows"] += 1

            episode_sets[
                "exact"
            ].add(prev_eid)

        for kind, index in (
            ("floor", 1),
            ("nearest", 2),
        ):
            if any(
                value[index]
                for value in candidates.values()
            ):
                counts[
                    f"{kind}_rows"
                ] += 1

                episode_sets[
                    kind
                ].add(prev_eid)

        if len(candidates) == 1:
            value = next(
                iter(candidates.values())
            )

            counts[
                f"unique_residual_{value[0]:+d}"
            ] += 1

            if value[1]:
                counts[
                    "unique_floor_rows"
                ] += 1

            if value[2]:
                counts[
                    "unique_nearest_rows"
                ] += 1

    for (
        hid,
        eid,
        target_ns,
        offset,
        residual,
        source_key,
        source_ns,
    ) in db.execute(sql):

        if hid != prev_id:
            finish()

            candidates = {}

            prev_id = hid
            prev_eid = eid

        residual = int(
            residual
        )

        if residual not in (-1, 0, 1):
            raise ValueError(
                f"Unexpected calendar-day residual: "
                f"{residual}"
            )

        floor_ok, nearest_ok, elapsed = conventions(
            target_ns,
            source_ns,
            offset,
        )

        value = (
            residual,
            floor_ok,
            nearest_ok,
        )

        if (
            source_key in candidates
            and candidates[source_key] != value
        ):
            raise ValueError(
                "One source culture key has "
                "conflicting matching timestamps"
            )

        candidates[source_key] = value

        # Non-identifying timestamp diagnostic.
        if (
            len(examples) < diagnostic_limit
            and residual == 0
        ):
            delta = (
                int(target_ns)
                - int(source_ns)
            )

            examples.append({
                "reported_offset_days": int(offset),
                "utc_calendar_residual": residual,
                "elapsed_days": round(
                    elapsed,
                    6,
                ),
                "floor_days": int(
                    delta // DAY_NS
                ),
                "nearest_days": int(
                    (2 * delta + DAY_NS)
                    // (2 * DAY_NS)
                ),
                "target_time_utc": (
                    pd.Timestamp(
                        int(target_ns),
                        unit="ns",
                        tz="UTC",
                    ).isoformat()
                ),
                "source_time_utc": (
                    pd.Timestamp(
                        int(source_ns),
                        unit="ns",
                        tz="UTC",
                    ).isoformat()
                ),
            })

    finish()

    hist_rows, hist_episodes = db.execute(
        """
        SELECT
            COUNT(*),
            COUNT(DISTINCT eid)
        FROM history
        """
    ).fetchone()

    result = {
        "site": site,
        "positive_history_rows": hist_rows,
        "positive_history_episodes": hist_episodes,
        **{
            name: int(counts[name])
            for name in METRICS
        },
        "unmatched_near_rows": (
            hist_rows - counts["near_rows"]
        ),
        **{
            f"{name}_episodes": len(values)
            for name, values in episode_sets.items()
        },
        "near_only_episodes": len(
            episode_sets["near"]
            - episode_sets["exact"]
        ),
    }

    if (
        result["single_candidate_rows"]
        + result["multiple_candidate_rows"]
        != result["near_rows"]
    ):
        raise AssertionError(
            "Candidate multiplicity mismatch"
        )

    if expected:
        bad = {
            key: (
                wanted,
                result.get(key),
            )
            for key, wanted in expected.items()
            if result.get(key) != wanted
        }

        if bad:
            raise ValueError(
                f"Stage 4D reconciliation FAILED "
                f"at {site}: {bad}"
            )

    return result, examples


# ============================================================
# 8. UNIT AND SYNTHETIC INTEGRATION TESTS
# ============================================================

def self_test():
    source_time = pd.Timestamp(
        "2020-01-01 23:00Z"
    )

    target_time = pd.Timestamp(
        "2020-01-31 01:00Z"
    )

    assert conventions(
        target_time.value,
        source_time.value,
        29,
    )[:2] == (
        True,
        True,
    )

    assert conventions(
        target_time.value,
        source_time.value,
        30,
    )[:2] == (
        False,
        False,
    )

    # Critical mixed-resolution regression test.
    micro = pd.Series(
        pd.DatetimeIndex([
            "2020-01-01 23:00:00+00:00",
        ]).as_unit("us")
    )

    nano = pd.Series(
        pd.DatetimeIndex([
            "2020-01-01 23:00:00+00:00",
        ]).as_unit("ns")
    )

    assert micro.dtype != nano.dtype

    assert (
        nanoseconds(micro)[0]
        == nanoseconds(nano)[0]
        == source_time.value
    )

    with tempfile.TemporaryDirectory() as directory:
        db = sqlite3.connect(
            str(
                Path(directory)
                / "test.sqlite"
            )
        )

        init_db(db)

        db.executemany(
            """
            INSERT INTO history (
                eid,
                patient,
                org,
                drug,
                target_day,
                target_ns,
                offset_days
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    0,
                    "p1",
                    "e coli",
                    "ampicillin",
                    "2020-01-31",
                    int(target_time.value),
                    29,
                ),
                (
                    1,
                    "p1",
                    "e coli",
                    "ampicillin",
                    "2020-01-31",
                    int(target_time.value),
                    30,
                ),
                (
                    2,
                    "p2",
                    "e coli",
                    "ampicillin",
                    "2020-01-31",
                    int(target_time.value),
                    29,
                ),
            ],
        )

        db.execute(
            """
            INSERT INTO ast
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                "p1",
                "culture_a",
                "e coli",
                "ampicillin",
                "2020-01-01",
                int(source_time.value),
            ),
        )

        db.commit()

        result, diagnostics = audit(
            db,
            "synthetic",
            {
                "positive_history_rows": 3,
                "positive_history_episodes": 3,
                "near_rows": 2,
                "exact_rows": 1,
                "near_episodes": 2,
                "exact_episodes": 1,
                "single_candidate_rows": 2,
                "multiple_candidate_rows": 0,
            },
            diagnostic_limit=2,
        )

        assert result["floor_rows"] == 1
        assert result["nearest_rows"] == 1

        assert (
            result["unmatched_near_rows"]
            == 1
        )

        assert diagnostics

        db.close()

    print(
        "STAGE 4E UNIT AND SYNTHETIC "
        "INTEGRATION TESTS: PASSED"
    )


# ============================================================
# 9. MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--self-test",
        action="store_true",
    )

    parser.add_argument(
        "--opportunities",
        type=Path,
        default=Path(
            "reports/audit/step02/"
            "eligible_opportunities.csv"
        ),
    )

    for site in SITES:
        parser.add_argument(
            f"--{site}",
            type=Path,
        )

    parser.add_argument(
        "--out",
        type=Path,
        default=Path(
            "reports/audit/step04e_v3"
        ),
    )

    parser.add_argument(
        "--chunk-size",
        type=int,
        default=100000,
    )

    parser.add_argument(
        "--diagnostic-limit",
        type=int,
        default=3,
    )

    args = parser.parse_args()

    if args.self_test:
        self_test()
        return

    if (
        args.chunk_size <= 0
        or args.diagnostic_limit < 0
    ):
        parser.error(
            "--chunk-size must be positive and "
            "--diagnostic-limit nonnegative"
        )

    if any(
        getattr(args, site) is None
        for site in SITES
    ):
        parser.error(
            "All three source roots are required"
        )

    output = (
        args.out
        / "offset_convention_audit.csv"
    )

    manifest = (
        args.out
        / "manifest.json"
    )

    if output.exists() or manifest.exists():
        raise FileExistsError(
            "Output files exist: "
            "select a new --out directory"
        )

    populations = population(
        args.opportunities,
        args.chunk_size,
    )

    args.out.mkdir(
        parents=True,
        exist_ok=True,
    )

    reports = []
    diagnostics = {}

    for site in SITES:
        with tempfile.TemporaryDirectory(
            prefix=f"_stage4e_{site}_",
            dir=args.out,
        ) as directory:

            db = sqlite3.connect(
                str(
                    Path(directory)
                    / "working.sqlite"
                )
            )

            try:
                init_db(db)

                stats, patients = ingest_history(
                    db,
                    getattr(args, site),
                    populations[site],
                    args.chunk_size,
                )

                source_stats = ingest_ast(
                    db,
                    getattr(args, site),
                    patients,
                    args.chunk_size,
                )

                report, examples = audit(
                    db,
                    site,
                    STAGE4D[site],
                    args.diagnostic_limit,
                )

                report.update(stats)
                report.update(source_stats)

                reports.append(report)
                diagnostics[site] = examples

                print(
                    f"{site}: "
                    f"near={report['near_rows']:,}; "
                    f"exact={report['exact_rows']:,}; "
                    f"floor={report['floor_rows']:,}; "
                    f"nearest={report['nearest_rows']:,}; "
                    f"unique_floor="
                    f"{report['unique_floor_rows']:,}",
                    flush=True,
                )

                if examples:
                    print(
                        f"{site} timestamp diagnostic "
                        f"(no patient identifiers): "
                        f"{json.dumps(examples, indent=2)}",
                        flush=True,
                    )

            finally:
                db.close()

    pd.DataFrame(
        reports
    ).to_csv(
        output,
        index=False,
    )

    manifest.write_text(
        json.dumps(
            {
                "baseline": SITES,
                "stage4d_reconciled": True,
                "timestamp_storage": (
                    "UTC nanoseconds, explicit pandas "
                    "dt.as_unit(ns)"
                ),
                "candidate_window": (
                    "Stage 4D UTC calendar-day "
                    "residual [-1,+1]"
                ),
                "conventions": [
                    "UTC calendar day",
                    "floor elapsed days",
                    "nearest elapsed day half-up",
                ],
                "nonidentifying_diagnostics": diagnostics,
                "limitations": [
                    (
                        "Matching source culture does not "
                        "establish event identity or "
                        "result availability"
                    ),
                    (
                        "Source cohort may omit "
                        "earlier cultures"
                    ),
                    (
                        "Candidate search restricted to "
                        "calendar-day residual +/-1"
                    ),
                    (
                        "Source organism and antibiotic "
                        "names only whitespace/case "
                        "normalised"
                    ),
                ],
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    print(
        f"STAGE 4E COMPLETE: {args.out}"
    )


if __name__ == "__main__":
    main()
