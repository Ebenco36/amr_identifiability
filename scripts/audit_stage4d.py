
"""Stage 4D: row-level historical resistance provenance audit.

Objectives:
- Verify the original eligible culture denominator.
- Match strictly positive-offset resistance records to earlier cultures.
- Quantify exact-day and +/-1-day compatibility.
- Calculate offset residuals (-1, 0, +1 days).
- Distinguish unique from multiple candidate source cultures.
- Export aggregate statistics only.

A matching culture is a provenance candidate, NOT confirmed event identity.
Susceptibility-result availability at the index decision is not established.

Standalone script; no dependency on Stage 4A, 4B or 4C modules.
"""

from __future__ import annotations

import argparse
import csv
import json
import sqlite3
import tempfile

from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 1. VALIDATED DATA CONTRACT
# ============================================================

KEY = (
    "anon_id",
    "pat_enc_csn_id_coded",
    "order_proc_id_coded",
)

EXPECTED = {
    "stanford": 61364,
    "ecuh": 56136,
    "utsw": 39294,
}

EXPECTED_OPPORTUNITIES = 4_850_020
EXPECTED_AST = 2_475_967
EXPECTED_DRUGS = 42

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

TIMES = (
    "order_time_jittered_utc",
    "order_time_jittered",
)


# ============================================================
# 2. BASIC HELPERS
# ============================================================

def norm(value):
    return " ".join(
        str(value)
        .strip()
        .casefold()
        .split()
    )


def source(root: Path, suffix: str):
    matches = sorted(
        path
        for path in root.rglob(
            f"*microbiology_cultures_{suffix}.csv"
        )
        if path.is_file()
    )

    if len(matches) != 1:
        raise ValueError(
            f"Expected one {suffix} source under "
            f"{root}; found {matches}"
        )

    return matches[0]


def source_schema(path, fields):
    with path.open(
        encoding="utf-8-sig",
        newline="",
    ) as handle:
        cols = next(
            csv.reader(handle),
            [],
        )

    timestamp = next(
        (
            col
            for col in TIMES
            if col in cols
        ),
        None,
    )

    if (
        timestamp is None
        or not set(fields).issubset(cols)
    ):
        raise ValueError(
            f"Unexpected source schema: {path}"
        )

    return timestamp


def parse_time(series):
    return pd.to_datetime(
        series.str.strip(),
        utc=True,
        errors="coerce",
        format="mixed",
    )


def parse_offsets(series):
    raw = series.map(norm)

    values = pd.to_numeric(
        raw,
        errors="coerce",
    ).to_numpy(dtype=float)

    finite = np.isfinite(values)

    valid = (
        finite
        & (
            values
            == np.floor(
                np.where(finite, values, 0)
            )
        )
    )

    missing = raw.isin(
        NULL
    ).to_numpy()

    return values, valid, missing


# ============================================================
# 3. ELIGIBLE CULTURE POPULATION
# ============================================================

def load_population(
    path: Path,
    chunk_size: int,
):
    selected = [
        "source_site",
        *KEY,
        "order_time_jittered",
        "antibiotic",
        "is_eligible",
        "ast_observed",
    ]

    population = {
        site: {}
        for site in EXPECTED
    }

    row_count = 0
    observed_count = 0
    antibiotics = set()

    for chunk in pd.read_csv(
        path,
        usecols=selected,
        dtype=str,
        keep_default_na=False,
        na_filter=False,
        chunksize=chunk_size,
    ):

        row_count += len(chunk)

        if not chunk[
            "is_eligible"
        ].eq("1").all():
            raise ValueError(
                "Noneligible opportunity detected"
            )

        if not chunk[
            "ast_observed"
        ].isin(["0", "1"]).all():
            raise ValueError(
                "Invalid AST observation flag"
            )

        observed_count += int(
            chunk["ast_observed"]
            .eq("1")
            .sum()
        )

        antibiotics.update(
            chunk["antibiotic"].map(norm)
        )

        unique = chunk[
            [
                "source_site",
                *KEY,
                "order_time_jittered",
            ]
        ].drop_duplicates()

        for record in unique.itertuples(
            index=False,
            name=None,
        ):
            site = record[0]

            key = tuple(
                str(value).strip()
                for value in record[1:4]
            )

            stamp = str(
                record[4]
            ).strip()

            if site not in population:
                raise ValueError(
                    f"Unknown site: {site}"
                )

            if any(
                norm(value) in NULL
                for value in (*key, stamp)
            ):
                raise ValueError(
                    "Missing culture key or timestamp"
                )

            previous = population[
                site
            ].setdefault(
                key,
                stamp,
            )

            if previous != stamp:
                raise ValueError(
                    "Conflicting episode timestamp"
                )

    observed_contract = (
        row_count,
        observed_count,
        len(antibiotics),
    )

    expected_contract = (
        EXPECTED_OPPORTUNITIES,
        EXPECTED_AST,
        EXPECTED_DRUGS,
    )

    if observed_contract != expected_contract:
        raise ValueError(
            "Eligible opportunities contract changed: "
            f"{observed_contract}"
        )

    counts = {
        site: len(records)
        for site, records in population.items()
    }

    if counts != EXPECTED:
        raise ValueError(
            f"Episode denominator changed: {counts}"
        )

    return population


# ============================================================
# 4. SQLITE STORAGE
# ============================================================

def make_database(path):
    connection = sqlite3.connect(
        str(path)
    )

    connection.executescript(
        """
        PRAGMA journal_mode=DELETE;

        CREATE TABLE history (
            hid INTEGER PRIMARY KEY,
            eid INTEGER NOT NULL,
            patient TEXT NOT NULL,
            org TEXT NOT NULL,
            drug TEXT NOT NULL,
            target_day TEXT NOT NULL,
            days INTEGER NOT NULL
        );

        CREATE TABLE source_ast (
            patient TEXT NOT NULL,
            source_key TEXT NOT NULL,
            day TEXT NOT NULL,
            org TEXT NOT NULL,
            drug TEXT NOT NULL
        );
        """
    )

    return connection


# ============================================================
# 5. INGEST HISTORICAL RESISTANCE
# ============================================================

def ingest(
    site,
    root,
    episodes,
    connection,
    chunk_size,
):
    keys = list(episodes)

    lookup = pd.MultiIndex.from_tuples(
        keys,
        names=KEY,
    )

    target_times = parse_time(
        pd.Series(
            [
                episodes[key]
                for key in keys
            ]
        )
    )

    if target_times.isna().any():
        raise ValueError(
            "Invalid eligible culture timestamp"
        )

    target_days = target_times.dt.strftime(
        "%Y-%m-%d"
    ).to_numpy()

    # Preserve timezone-aware UTC timestamps.
    timestamps = target_times.to_numpy()

    path = source(
        root,
        "microbial_resistance",
    )

    time_col = source_schema(
        path,
        [
            *KEY,
            "organism",
            "antibiotic",
            "resistant_time_to_culturetime",
        ],
    )

    selected = [
        *KEY,
        time_col,
        "organism",
        "antibiotic",
        "resistant_time_to_culturetime",
    ]

    counts = {
        "positive_rows": 0,
        "positive_episodes": set(),
        "source_candidate_ast_rows": 0,
    }

    for chunk in pd.read_csv(
        path,
        usecols=selected,
        dtype=str,
        keep_default_na=False,
        na_filter=False,
        chunksize=chunk_size,
    ):

        for column in KEY:
            chunk[column] = (
                chunk[column].str.strip()
            )

        identifiers = lookup.get_indexer(
            pd.MultiIndex.from_frame(
                chunk[list(KEY)]
            )
        )

        linked = identifiers >= 0

        if not linked.any():
            continue

        matched = chunk.loc[
            linked
        ]

        episode_ids = identifiers[
            linked
        ]

        parsed = parse_time(
            matched[time_col]
        )

        expected = pd.DatetimeIndex(
            timestamps[episode_ids]
        )

        actual = pd.DatetimeIndex(
            parsed
        )

        valid_time = (
            actual.notna()
            & expected.notna()
            & (actual == expected)
        )

        if not valid_time.all():
            bad = np.flatnonzero(
                ~np.asarray(valid_time)
            )

            print(
                f"\n{site.upper()} TIMESTAMP DIAGNOSTIC"
            )
            print(
                f"Matched records: {len(actual):,}"
            )
            print(
                f"Mismatches: {len(bad):,}"
            )

            for position in bad[:5]:
                print({
                    "source_time": str(
                        actual[position]
                    ),
                    "eligible_time": str(
                        expected[position]
                    ),
                })

            raise ValueError(
                f"{site}: historical timestamp mismatch"
            )

        values, valid, _ = parse_offsets(
            matched[
                "resistant_time_to_culturetime"
            ]
        )

        organisms = (
            matched["organism"]
            .map(norm)
            .to_numpy()
        )

        drugs = (
            matched["antibiotic"]
            .map(norm)
            .to_numpy()
        )

        complete = np.array(
            [
                organism not in NULL
                and drug not in NULL
                for organism, drug in zip(
                    organisms,
                    drugs,
                )
            ]
        )

        selected_mask = (
            valid
            & (values > 0)
            & complete
        )

        if not selected_mask.any():
            continue

        rows = [
            (
                int(episode_id),
                keys[int(episode_id)][0],
                organism,
                drug,
                target_days[int(episode_id)],
                int(days),
            )
            for episode_id, organism, drug, days
            in zip(
                episode_ids[selected_mask],
                organisms[selected_mask],
                drugs[selected_mask],
                values[selected_mask],
            )
        ]

        connection.executemany(
            """
            INSERT INTO history (
                eid,
                patient,
                org,
                drug,
                target_day,
                days
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            rows,
        )

        counts["positive_rows"] += len(rows)

        counts["positive_episodes"].update(
            int(value)
            for value in episode_ids[
                selected_mask
            ]
        )

    connection.commit()

    # ========================================================
    # 6. INGEST EARLIER RESISTANT CULTURES
    # ========================================================

    path = source(
        root,
        "cohort",
    )

    time_col = source_schema(
        path,
        [
            *KEY,
            "organism",
            "antibiotic",
            "susceptibility",
        ],
    )

    selected = [
        *KEY,
        time_col,
        "organism",
        "antibiotic",
        "susceptibility",
    ]

    eligible_patients = {
        key[0]
        for key in keys
    }

    for chunk in pd.read_csv(
        path,
        usecols=selected,
        dtype=str,
        keep_default_na=False,
        na_filter=False,
        chunksize=chunk_size,
    ):

        for column in KEY:
            chunk[column] = (
                chunk[column].str.strip()
            )

        candidate_rows = chunk.loc[
            chunk["anon_id"].isin(
                eligible_patients
            )
        ]

        if candidate_rows.empty:
            continue

        times = parse_time(
            candidate_rows[time_col]
        )

        organisms = candidate_rows[
            "organism"
        ].map(norm)

        drugs = candidate_rows[
            "antibiotic"
        ].map(norm)

        susceptible_status = candidate_rows[
            "susceptibility"
        ].map(norm)

        valid = (
            times.notna()
            & susceptible_status.eq("resistant")
            & ~organisms.isin(NULL)
            & ~drugs.isin(NULL)
        )

        if not valid.any():
            continue

        source_rows = candidate_rows.loc[
            valid
        ]

        days = (
            times.loc[valid]
            .dt.strftime("%Y-%m-%d")
        )

        # Identify candidate source cultures by
        # their full source culture key.
        records = [
            (
                str(key[0]),
                "\x1f".join(
                    str(value)
                    for value in key
                ),
                day,
                organism,
                drug,
            )
            for key, day, organism, drug
            in zip(
                source_rows[list(KEY)].itertuples(
                    index=False,
                    name=None,
                ),
                days,
                organisms.loc[valid],
                drugs.loc[valid],
            )
        ]

        connection.executemany(
            """
            INSERT INTO source_ast
            VALUES (?, ?, ?, ?, ?)
            """,
            records,
        )

        counts[
            "source_candidate_ast_rows"
        ] += len(records)

    connection.commit()

    connection.execute(
        """
        CREATE INDEX history_join
        ON history (
            patient,
            org,
            drug
        )
        """
    )

    connection.execute(
        """
        CREATE INDEX source_join
        ON source_ast (
            patient,
            org,
            drug,
            day
        )
        """
    )

    return counts


# ============================================================
# 7. MATCH HISTORICAL ROWS TO SOURCE CULTURES
# ============================================================

def match(
    connection,
    site,
    counts,
):
    """Count candidates per history row.

    The residual is:

        recorded calendar-day difference
        minus reported historical offset.

    Residual 0  = exact calendar-day match.
    Residual -1 = source date one day closer.
    Residual +1 = source date one day further.

    Counts use distinct source-culture keys.
    """

    query = """
        SELECT
            h.hid,
            h.eid,

            CAST(
                julianday(h.target_day)
                - julianday(s.day)
                AS INTEGER
            ) - h.days AS residual,

            s.source_key

        FROM history AS h

        JOIN source_ast AS s
          ON h.patient = s.patient
         AND h.org = s.org
         AND h.drug = s.drug
         AND s.day < h.target_day

        WHERE ABS(
            (
                julianday(h.target_day)
                - julianday(s.day)
            ) - h.days
        ) <= 1.01

        ORDER BY h.hid
    """

    total_rows = connection.execute(
        "SELECT COUNT(*) FROM history"
    ).fetchone()[0]

    exact_rows = 0
    near_rows = 0

    unique_exact = 0
    multiple_exact = 0

    unique_near = 0
    multiple_near = 0

    exact_episodes = set()
    near_episodes = set()

    residual_counts = {
        -1: 0,
        0: 0,
        1: 0,
    }

    last_hid = None
    last_eid = None
    candidates = {}

    def finish_row(
        history_id,
        episode_id,
        by_residual,
    ):
        nonlocal exact_rows
        nonlocal near_rows
        nonlocal unique_exact
        nonlocal multiple_exact
        nonlocal unique_near
        nonlocal multiple_near

        if history_id is None:
            return

        exact = by_residual.get(
            0,
            set(),
        )

        near = (
            set().union(
                *by_residual.values()
            )
            if by_residual
            else set()
        )

        if exact:
            exact_rows += 1
            exact_episodes.add(
                episode_id
            )

            if len(exact) == 1:
                unique_exact += 1
            else:
                multiple_exact += 1

        if near:
            near_rows += 1
            near_episodes.add(
                episode_id
            )

            if len(near) == 1:
                unique_near += 1
            else:
                multiple_near += 1

            for residual in (-1, 0, 1):
                if by_residual.get(
                    residual
                ):
                    residual_counts[
                        residual
                    ] += 1

    for (
        history_id,
        episode_id,
        residual,
        source_key,
    ) in connection.execute(query):

        if history_id != last_hid:

            if last_hid is not None:
                finish_row(
                    last_hid,
                    last_eid,
                    candidates,
                )

            last_hid = history_id
            last_eid = episode_id

            candidates = {}

        candidates.setdefault(
            int(residual),
            set(),
        ).add(
            source_key
        )

    if last_hid is not None:
        finish_row(
            last_hid,
            last_eid,
            candidates,
        )

    if total_rows != counts["positive_rows"]:
        raise ValueError(
            "Historical row count changed "
            "during source matching"
        )

    positive_episodes = counts[
        "positive_episodes"
    ]

    return {
        "site": site,

        "eligible_episodes": EXPECTED[site],

        "positive_history_rows": total_rows,

        "positive_history_episodes": len(
            positive_episodes
        ),

        "rows_exact_day_match": exact_rows,

        "rows_within_one_day_match": near_rows,

        "rows_unique_exact_candidate":
            unique_exact,

        "rows_multiple_exact_candidates":
            multiple_exact,

        "rows_unique_near_candidate":
            unique_near,

        "rows_multiple_near_candidates":
            multiple_near,

        "rows_no_near_match":
            total_rows - near_rows,

        "episodes_exact_day_match": len(
            exact_episodes
        ),

        "episodes_within_one_day_match": len(
            near_episodes
        ),

        "episodes_near_only": len(
            near_episodes - exact_episodes
        ),

        "episodes_without_near_match": len(
            positive_episodes - near_episodes
        ),

        "rows_with_residual_minus1":
            residual_counts[-1],

        "rows_with_residual_0":
            residual_counts[0],

        "rows_with_residual_plus1":
            residual_counts[1],

        "source_candidate_ast_rows":
            counts["source_candidate_ast_rows"],
    }


# ============================================================
# 8. REGRESSION TESTS
# ============================================================

def self_test():

    values, valid, missing = parse_offsets(
        pd.Series([
            "NULL",
            "0",
            "1",
            "-1",
            "1.5",
            "3.0",
        ])
    )

    assert int(valid.sum()) == 4
    assert int(missing.sum()) == 1

    with tempfile.TemporaryDirectory() as folder:

        connection = make_database(
            Path(folder) / "test.sqlite"
        )

        connection.executemany(
            """
            INSERT INTO history (
                eid,
                patient,
                org,
                drug,
                target_day,
                days
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    0,
                    "patient_a",
                    "escherichia coli",
                    "ampicillin",
                    "2020-02-01",
                    30,
                ),
                (
                    1,
                    "patient_a",
                    "escherichia coli",
                    "ampicillin",
                    "2020-02-01",
                    31,
                ),
                (
                    2,
                    "patient_b",
                    "escherichia coli",
                    "ampicillin",
                    "2020-02-01",
                    30,
                ),
            ],
        )

        connection.execute(
            """
            INSERT INTO source_ast
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                "patient_a",
                "source_001",
                "2020-01-02",
                "escherichia coli",
                "ampicillin",
            ),
        )

        connection.commit()

        result = match(
            connection,
            "stanford",
            {
                "positive_rows": 3,
                "positive_episodes": {
                    0, 1, 2
                },
                "source_candidate_ast_rows": 1,
            },
        )

        assert (
            result["rows_exact_day_match"]
            == 1
        )

        assert (
            result["rows_within_one_day_match"]
            == 2
        )

        assert (
            result["episodes_near_only"]
            == 1
        )

        assert (
            result["rows_unique_near_candidate"]
            == 2
        )

        connection.close()

    print(
        "STAGE 4D TESTS: PASSED"
    )


# ============================================================
# 9. COMMAND LINE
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

    for site in EXPECTED:
        parser.add_argument(
            f"--{site}",
            type=Path,
        )

    parser.add_argument(
        "--out",
        type=Path,
        default=Path(
            "reports/audit/step04d"
        ),
    )

    parser.add_argument(
        "--chunk-size",
        type=int,
        default=100000,
    )

    args = parser.parse_args()

    if args.self_test:
        self_test()
        return

    if args.chunk_size < 1:
        parser.error(
            "--chunk-size must be positive"
        )

    if any(
        getattr(args, site) is None
        for site in EXPECTED
    ):
        parser.error(
            "All three source roots are required"
        )

    populations = load_population(
        args.opportunities,
        args.chunk_size,
    )

    args.out.mkdir(
        parents=True,
        exist_ok=True,
    )

    reports = []

    for site in EXPECTED:

        # Temporary database contains pseudonymised
        # patient IDs, but is not exported.
        with tempfile.TemporaryDirectory(
            prefix=f"_stage4d_{site}_",
            dir=args.out,
        ) as folder:

            connection = make_database(
                Path(folder) / "audit.sqlite"
            )

            try:
                counts = ingest(
                    site,
                    getattr(args, site),
                    populations[site],
                    connection,
                    args.chunk_size,
                )

                report = match(
                    connection,
                    site,
                    counts,
                )

                reports.append(
                    report
                )

            finally:
                connection.close()

        print(
            f"{site}: "
            f"historical rows="
            f"{report['positive_history_rows']:,}; "
            f"exact="
            f"{report['rows_exact_day_match']:,}; "
            f"within 1 day="
            f"{report['rows_within_one_day_match']:,}; "
            f"unique near candidates="
            f"{report['rows_unique_near_candidate']:,}",
            flush=True,
        )

    output = (
        args.out
        / "historical_row_provenance.csv"
    )

    if output.exists():
        raise FileExistsError(
            f"Refusing overwrite: {output}"
        )

    pd.DataFrame(
        reports
    ).to_csv(
        output,
        index=False,
    )

    manifest = (
        args.out / "manifest.json"
    )

    if manifest.exists():
        raise FileExistsError(
            f"Refusing overwrite: {manifest}"
        )

    manifest.write_text(
        json.dumps(
            {
                "baseline_episodes": EXPECTED,
                "opportunities": EXPECTED_OPPORTUNITIES,
                "observed_ast": EXPECTED_AST,

                "comparison": (
                    "UTC calendar-day difference "
                    "minus reported historical offset"
                ),

                "candidate_definition": (
                    "Same patient, organism, antibiotic, "
                    "resistant earlier source culture, "
                    "calendar-day residual within 1 day"
                ),

                "warning": (
                    "A match does not establish exact "
                    "event identity or result availability. "
                    "Names are matched literally after "
                    "casefolding and whitespace normalisation."
                ),
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    print(
        f"STAGE 4D COMPLETE: {args.out}"
    )


if __name__ == "__main__":
    main()
