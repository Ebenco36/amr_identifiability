
"""Stage 4C: historical resistance provenance screen.

Purpose
-------
Investigate whether strictly positive historical-resistance offsets
correspond to earlier observed resistant cultures from the same patient.

A match is a candidate provenance link, NOT proof of event identity.

The script:
- Preserves the verified eligible E. coli culture population.
- Validates episode keys and culture timestamps.
- Identifies positive-offset historical resistance records.
- Searches for earlier resistant organism-antibiotic culture records.
- Evaluates exact-day and +/-1-day compatibility.
- Reports aggregate results without exporting patient identifiers.
- Uses SQLite for scalable source matching.
- Does not modify original datasets.

Temporary SQLite databases contain pseudonymised identifiers and
should be stored in a restricted local directory.
"""

from __future__ import annotations

import argparse
import csv
import json
import sqlite3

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
EXPECTED_OBSERVED_AST = 2_475_967
EXPECTED_ANTIBIOTICS = 42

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
# 2. NORMALISATION AND SCHEMA VALIDATION
# ============================================================

def norm(value):
    """Normalise text without changing clinical meaning."""

    return " ".join(
        str(value)
        .strip()
        .casefold()
        .split()
    )


def source(root: Path, suffix: str) -> Path:
    """Locate exactly one ARMD source table."""

    hits = sorted(
        path
        for path in root.rglob(
            f"*microbiology_cultures_{suffix}.csv"
        )
        if path.is_file()
    )

    if len(hits) != 1:
        raise ValueError(
            f"Expected exactly one source for {suffix} "
            f"under {root}; found {hits}"
        )

    return hits[0]


def columns(
    path: Path,
    required: list[str],
):
    """Validate source columns and resolve timestamp field."""

    with path.open(
        encoding="utf-8-sig",
        newline="",
    ) as handle:
        names = next(csv.reader(handle))

    timestamp = next(
        (
            col
            for col in TIMES
            if col in names
        ),
        None,
    )

    if (
        timestamp is None
        or not set(required).issubset(names)
    ):
        raise ValueError(
            f"Invalid schema: {path}\n"
            f"Required: {required}\n"
            f"Available: {names}"
        )

    return timestamp


def utc_times(series: pd.Series):
    """Parse Stanford, ECUH and UTSW timestamps as UTC."""

    return pd.to_datetime(
        series.str.strip(),
        utc=True,
        errors="coerce",
        format="mixed",
    )


def ints(series: pd.Series):
    """Parse integer-valued day offsets.

    Returns
    -------
    values:
        Numeric values, NaN where unavailable.
    valid:
        Boolean mask for finite integer-valued offsets.
    missing:
        Boolean mask for recognised missing-value tokens.
    """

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
# 3. VERIFY ELIGIBLE CULTURE POPULATION
# ============================================================

def population(
    path: Path,
    chunksize: int,
    verify: bool = True,
):
    """Load unique validated culture episode keys and timestamps."""

    out = {
        site: {}
        for site in EXPECTED
    }

    rows = 0
    observed = 0
    drugs = set()

    selected = [
        "source_site",
        *KEY,
        "order_time_jittered",
        "antibiotic",
        "is_eligible",
        "ast_observed",
    ]

    for chunk in pd.read_csv(
        path,
        usecols=selected,
        dtype=str,
        keep_default_na=False,
        na_filter=False,
        chunksize=chunksize,
    ):

        rows += len(chunk)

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
                "Invalid AST observation indicator"
            )

        observed += int(
            chunk["ast_observed"]
            .eq("1")
            .sum()
        )

        drugs.update(
            chunk["antibiotic"].map(norm)
        )

        unique = chunk[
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

            key = tuple(
                str(value).strip()
                for value in row[1:4]
            )

            timestamp = str(
                row[4]
            ).strip()

            if site not in out:
                raise ValueError(
                    f"Unknown source site: {site}"
                )

            if any(
                norm(value) in NULL
                for value in (*key, timestamp)
            ):
                raise ValueError(
                    "Missing culture identifier or timestamp"
                )

            existing = out[site].setdefault(
                key,
                timestamp,
            )

            if existing != timestamp:
                raise ValueError(
                    f"Conflicting culture timestamp: {site}"
                )

    counts = {
        site: len(episodes)
        for site, episodes in out.items()
    }

    if verify:

        if (
            rows,
            observed,
            len(drugs),
        ) != (
            EXPECTED_OPPORTUNITIES,
            EXPECTED_OBSERVED_AST,
            EXPECTED_ANTIBIOTICS,
        ):
            raise ValueError(
                "Original eligible opportunity contract "
                "does not match"
            )

        if counts != EXPECTED:
            raise ValueError(
                f"Episode denominator mismatch: {counts}"
            )

    manifest = {
        "opportunities": rows,
        "observed_ast": observed,
        "antibiotics": len(drugs),
        "episodes": counts,
    }

    return out, manifest


# ============================================================
# 4. SQLITE WORKING DATABASE
# ============================================================

def make_db(path: Path):
    """Create temporary source-matching database."""

    connection = sqlite3.connect(path)

    connection.execute(
        "PRAGMA journal_mode=WAL"
    )

    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS history (
            target_id INTEGER NOT NULL,
            patient TEXT NOT NULL,
            org TEXT NOT NULL,
            drug TEXT NOT NULL,
            target_day TEXT NOT NULL,
            days INTEGER NOT NULL
        );

        CREATE TABLE IF NOT EXISTS source_ast (
            patient TEXT NOT NULL,
            source_key TEXT NOT NULL,
            source_day TEXT NOT NULL,
            org TEXT NOT NULL,
            drug TEXT NOT NULL,
            sir TEXT NOT NULL
        );
        """
    )

    return connection


# ============================================================
# 5. LOAD HISTORICAL RESISTANCE AND SOURCE CULTURES
# ============================================================

def prepare_site(
    site: str,
    root: Path,
    episodes: dict,
    connection,
    chunksize: int,
):
    """Prepare candidate history and earlier culture records."""

    keys = list(episodes)

    lookup = pd.MultiIndex.from_tuples(
        keys,
        names=KEY,
    )

    timestamps = pd.to_datetime(
        pd.Series(
            [
                episodes[key]
                for key in keys
            ]
        ),
        utc=True,
        errors="coerce",
        format="mixed",
    )

    if timestamps.isna().any():
        raise ValueError(
            "Invalid reference culture timestamp"
        )

    dates = timestamps.dt.strftime(
        "%Y-%m-%d"
    ).to_numpy()

    counts = {
        "source_rows": 0,
        "matched_rows": 0,
        "complete_positive_rows": 0,
        "complete_same_day_rows": 0,
        "incomplete_rows": 0,
        "invalid_offset_rows": 0,
        "positive_target_episodes": set(),
        "same_day_target_episodes": set(),
    }

    # --------------------------------------------------------
    # 5A. HISTORICAL RESISTANCE RECORDS
    # --------------------------------------------------------

    path = source(
        root,
        "microbial_resistance",
    )

    time_col = columns(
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

    for chunk in pd.read_csv(
        path,
        usecols=selected,
        dtype=str,
        keep_default_na=False,
        na_filter=False,
        chunksize=chunksize,
    ):

        counts["source_rows"] += len(chunk)

        for col in KEY:
            chunk[col] = chunk[col].str.strip()

        identifiers = lookup.get_indexer(
            pd.MultiIndex.from_frame(
                chunk[list(KEY)]
            )
        )

        linked = identifiers >= 0

        if not linked.any():
            continue

        part = chunk.loc[linked].copy()

        episode_ids = identifiers[linked]

        parsed = utc_times(
            part[time_col]
        )

        reference = timestamps.iloc[
            episode_ids
        ]

        matching_times = (
            parsed.notna().to_numpy()
            & (
                parsed.to_numpy()
                == reference.to_numpy()
            )
        )

        if not matching_times.all():
            raise ValueError(
                f"{site}: historical resistance "
                "culture timestamp mismatch"
            )

        counts["matched_rows"] += len(part)

        organisms = (
            part["organism"]
            .map(norm)
            .to_numpy()
        )

        antibiotics = (
            part["antibiotic"]
            .map(norm)
            .to_numpy()
        )

        valid_names = np.array(
            [
                organism not in NULL
                and antibiotic not in NULL
                for organism, antibiotic
                in zip(organisms, antibiotics)
            ]
        )

        offset, valid_offset, missing = ints(
            part["resistant_time_to_culturetime"]
        )

        counts["incomplete_rows"] += int(
            (~valid_names).sum()
        )

        counts["invalid_offset_rows"] += int(
            (
                valid_names
                & ~valid_offset
                & ~missing
            ).sum()
        )

        positive = (
            valid_names
            & valid_offset
            & (offset > 0)
        )

        same_day = (
            valid_names
            & valid_offset
            & (offset == 0)
        )

        counts["complete_positive_rows"] += int(
            positive.sum()
        )

        counts["complete_same_day_rows"] += int(
            same_day.sum()
        )

        counts[
            "positive_target_episodes"
        ].update(
            episode_ids[positive].tolist()
        )

        counts[
            "same_day_target_episodes"
        ].update(
            episode_ids[same_day].tolist()
        )

        if positive.any():

            rows = [
                (
                    int(episode_id),
                    keys[int(episode_id)][0],
                    organism,
                    antibiotic,
                    dates[int(episode_id)],
                    int(days),
                )
                for episode_id, organism, antibiotic, days
                in zip(
                    episode_ids[positive],
                    organisms[positive],
                    antibiotics[positive],
                    offset[positive],
                )
            ]

            connection.executemany(
                """
                INSERT INTO history
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                rows,
            )

    connection.commit()

    print(
        f"{site}: historical resistance loaded; "
        "scanning source cultures...",
        flush=True,
    )

    # --------------------------------------------------------
    # 5B. SOURCE AST RECORDS
    # --------------------------------------------------------

    patient_set = {
        key[0]
        for key in keys
    }

    path = source(
        root,
        "cohort",
    )

    time_col = columns(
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

    counts["cohort_rows"] = 0
    counts["candidate_source_rows"] = 0

    for chunk in pd.read_csv(
        path,
        usecols=selected,
        dtype=str,
        keep_default_na=False,
        na_filter=False,
        chunksize=chunksize,
    ):

        counts["cohort_rows"] += len(chunk)

        for col in KEY:
            chunk[col] = chunk[col].str.strip()

        chunk = chunk.loc[
            chunk["anon_id"].isin(
                patient_set
            )
        ]

        if chunk.empty:
            continue

        source_times = utc_times(
            chunk[time_col]
        )

        organisms = chunk[
            "organism"
        ].map(norm)

        antibiotics = chunk[
            "antibiotic"
        ].map(norm)

        susceptibility = chunk[
            "susceptibility"
        ].map(norm)

        valid = (
            source_times.notna()
            & ~organisms.isin(NULL)
            & ~antibiotics.isin(NULL)
            & susceptibility.eq("resistant")
        )

        if not valid.any():
            continue

        kept = chunk.loc[valid]

        source_days = (
            source_times.loc[valid]
            .dt.strftime("%Y-%m-%d")
        )

        counts["candidate_source_rows"] += len(
            kept
        )

        source_keys = [
            "\x1f".join(row)
            for row in kept[
                list(KEY)
            ].itertuples(
                index=False,
                name=None,
            )
        ]

        rows = zip(
            kept["anon_id"],
            source_keys,
            source_days,
            organisms.loc[valid],
            antibiotics.loc[valid],
            susceptibility.loc[valid],
        )

        connection.executemany(
            """
            INSERT INTO source_ast
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            rows,
        )

    connection.commit()

    return counts, keys


# ============================================================
# 6. HISTORICAL SOURCE MATCHING
# ============================================================

def match_site(
    connection,
    keys,
    counts,
):
    """Match historical records to candidate earlier cultures."""

    connection.executescript(
        """
        CREATE INDEX IF NOT EXISTS h_idx
        ON history (
            patient,
            org,
            drug,
            target_day,
            days
        );

        CREATE INDEX IF NOT EXISTS s_idx
        ON source_ast (
            patient,
            org,
            drug,
            source_day
        );
        """
    )

    sql = """
        SELECT
            h.target_id,
            h.patient,
            h.org,
            h.drug,
            h.target_day,
            h.days,

            EXISTS (
                SELECT 1
                FROM source_ast AS s

                WHERE
                    s.patient = h.patient
                    AND s.org = h.org
                    AND s.drug = h.drug

                    AND s.source_day < h.target_day

                    AND ABS(
                        (
                            julianday(h.target_day)
                            - julianday(s.source_day)
                        ) - h.days
                    ) < 0.01

            ) AS exact_source_day,

            EXISTS (
                SELECT 1
                FROM source_ast AS s

                WHERE
                    s.patient = h.patient
                    AND s.org = h.org
                    AND s.drug = h.drug

                    AND s.source_day < h.target_day

                    AND ABS(
                        (
                            julianday(h.target_day)
                            - julianday(s.source_day)
                        ) - h.days
                    ) <= 1.01

            ) AS near_source_day

        FROM history AS h
    """

    matched_exact = set()
    matched_near = set()

    matched_exact_rows = 0
    matched_near_rows = 0

    total = 0

    for (
        target_id,
        patient,
        organism,
        antibiotic,
        target_day,
        days,
        exact,
        near,
    ) in connection.execute(sql):

        total += 1

        if exact:
            matched_exact.add(
                target_id
            )

            matched_exact_rows += 1

        if near:
            matched_near.add(
                target_id
            )

            matched_near_rows += 1

    if total != counts[
        "complete_positive_rows"
    ]:
        raise ValueError(
            "Positive history row count changed "
            "during provenance matching"
        )

    positive_episodes = counts[
        "positive_target_episodes"
    ]

    result = {
        "positive_history_episodes": len(
            positive_episodes
        ),

        "same_day_history_episodes": len(
            counts["same_day_target_episodes"]
        ),

        "positive_history_rows": total,

        "exact_day_matching_rows":
            matched_exact_rows,

        "within_one_day_matching_rows":
            matched_near_rows,

        "episodes_exact_day_match": len(
            matched_exact
        ),

        "episodes_within_one_day_match": len(
            matched_near
        ),

        "positive_history_episodes_without_exact_day_match":
            len(
                positive_episodes
                - matched_exact
            ),

        **{
            key: value
            for key, value in counts.items()
            if not isinstance(value, set)
        },
    }

    return result


# ============================================================
# 7. SELF-TESTS
# ============================================================

def self_test():

    values, valid, missing = ints(
        pd.Series(
            [
                "NULL",
                "0",
                "31",
                "365",
                "-1",
                "1.5",
                "3.0",
            ]
        )
    )

    assert missing.sum() == 1

    assert valid.sum() == 5

    assert int(
        (
            (values > 0)
            & valid
        ).sum()
    ) == 3

    assert norm(
        "  ESCHERICHIA  COLI "
    ) == "escherichia coli"

    connection = sqlite3.connect(
        ":memory:"
    )

    connection.execute(
        """
        CREATE TABLE sample (
            day TEXT
        )
        """
    )

    connection.execute(
        """
        INSERT INTO sample
        VALUES ('2020-01-01')
        """
    )

    difference = connection.execute(
        """
        SELECT
            julianday('2020-01-31')
            - julianday(day)
        FROM sample
        """
    ).fetchone()[0]

    assert difference == 30

    connection.close()

    print(
        "STAGE 4C PARSER TESTS: PASSED"
    )


# ============================================================
# 8. COMMAND-LINE INTERFACE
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
            "reports/audit/step04c"
        ),
    )

    parser.add_argument(
        "--chunk-size",
        type=int,
        default=100000,
    )

    parser.add_argument(
        "--keep-work-db",
        action="store_true",
        help=(
            "Retain SQLite work databases containing "
            "pseudonymised identifiers"
        ),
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

    # --------------------------------------------------------
    # 8A. VERIFY POPULATION
    # --------------------------------------------------------

    populations, baseline = population(
        args.opportunities,
        args.chunk_size,
    )

    args.out.mkdir(
        parents=True,
        exist_ok=True,
    )

    results = []

    # --------------------------------------------------------
    # 8B. AUDIT EACH SITE
    # --------------------------------------------------------

    for site in EXPECTED:

        working_db = (
            args.out
            / f"working_{site}.sqlite"
        )

        if working_db.exists():
            raise FileExistsError(
                "Refusing to overwrite an existing "
                f"working database: {working_db}"
            )

        connection = make_db(
            working_db
        )

        try:

            counts, keys = prepare_site(
                site,
                getattr(args, site),
                populations[site],
                connection,
                args.chunk_size,
            )

            report = match_site(
                connection,
                keys,
                counts,
            )

            report["site"] = site

            report["eligible_episodes"] = len(
                keys
            )

            results.append(
                report
            )

            print(
                f"{site}: "
                f"positive-offset episodes="
                f"{report['positive_history_episodes']:,}; "
                f"matching earlier culture day="
                f"{report['episodes_exact_day_match']:,}; "
                f"within 1 day="
                f"{report['episodes_within_one_day_match']:,}",
                flush=True,
            )

        finally:
            connection.close()

        if not args.keep_work_db:

            working_db.unlink(
                missing_ok=True
            )

            for suffix in (
                "-wal",
                "-shm",
            ):
                Path(
                    str(working_db) + suffix
                ).unlink(
                    missing_ok=True
                )

    # --------------------------------------------------------
    # 8C. WRITE AGGREGATE REPORT
    # --------------------------------------------------------

    pd.DataFrame(
        results
    ).to_csv(
        args.out
        / "positive_history_source_match.csv",
        index=False,
    )

    manifest = {
        "baseline": baseline,

        "purpose": (
            "Positive-offset historical resistance "
            "provenance candidate screen"
        ),

        "limitations": [
            (
                "Matching requires the same patient, "
                "literal organism name, literal "
                "antibiotic name, an earlier culture day "
                "and a resistant source AST."
            ),

            (
                "Exact-day and within-one-day matches "
                "are candidate provenance links, "
                "not verified event identities."
            ),

            (
                "Susceptibility-result availability "
                "timestamps are not established."
            ),

            (
                "Unmatched histories may represent "
                "outside-system cultures, omitted "
                "records or differently coded organisms "
                "and antibiotics."
            ),

            (
                "Only source culture orders before the "
                "index culture day are considered."
            ),

            (
                "Same-day records are excluded from "
                "historical source matching."
            ),

            (
                "Organism and antibiotic synonyms are "
                "not harmonised."
            ),

            (
                "Date comparisons use UTC calendar "
                "dates, which may differ from the "
                "source's offset calculation."
            ),

            (
                "No patient-level or episode-level "
                "matching results are exported."
            ),
        ],
    }

    (
        args.out / "manifest.json"
    ).write_text(
        json.dumps(
            manifest,
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    print(
        "STAGE 4C COMPLETE:",
        args.out,
    )


if __name__ == "__main__":
    main()
