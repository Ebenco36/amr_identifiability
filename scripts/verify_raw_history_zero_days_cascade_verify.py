
#!/usr/bin/env python3
"""Verify zero-day historical resistance records in raw ARMD files.

Reproduces the reported calculation:

    Numerator:
        Raw rows with organism containing "ESCHERICHIA COLI"
        and resistant_time_to_culturetime = 0.

    Denominator:
        All raw rows with organism containing "ESCHERICHIA COLI".

Important:
- No eligible-cohort restriction.
- No deduplication.
- No exclusion of missing day offsets from the denominator.
- No rows silently skipped.
- All CSV columns read as VARCHAR.
- CSV quoting explicitly configured.
- Source files are not modified.

Run:
    uv run --with duckdb \
        python scripts/verify_raw_history_zero_days_cascade_verify.py
"""

from __future__ import annotations

import csv
from pathlib import Path

import duckdb


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_ROOT = (
    PROJECT_ROOT.parent
    / "amr_cascade_platform"
    / "data"
    / "raw"
)

FILES = {
    "Stanford": (
        RAW_ROOT
        / "armd"
        / "microbiology_cultures_microbial_resistance.csv"
    ),
    "ECU Health": (
        RAW_ROOT
        / "armd_ecuh"
        / "07_microbiology_cultures_microbial_resistance.csv"
    ),
    "UT Southwestern": (
        RAW_ROOT
        / "armd_utsw"
        / "microbiology_cultures_microbial_resistance.csv"
    ),
}

# Previously reported results.
# These are verification targets, not assumed truths.
REPORTED = {
    "Stanford": {
        "total": 565_820,
        "percentage": 0.0,
        "median": 637,
    },
    "ECU Health": {
        "total": 712_600,
        "percentage": 13.7,
        "median": 734,
    },
    "UT Southwestern": {
        "total": 647_615,
        "percentage": 12.7,
        "median": 562,
    },
}

REQUIRED_COLUMNS = {
    "organism",
    "resistant_time_to_culturetime",
}


# ============================================================
# 2. READ ACTUAL CSV HEADER
# ============================================================

def inspect_header(path: Path) -> list[str]:
    """Read source header using Python's standard CSV parser."""

    if not path.is_file():
        raise FileNotFoundError(
            f"Source file not found:\n{path}"
        )

    with path.open(
        mode="r",
        encoding="utf-8-sig",
        newline="",
    ) as handle:
        reader = csv.reader(
            handle,
            delimiter=",",
            quotechar='"',
        )

        header = next(reader, None)

    if not header:
        raise ValueError(
            f"Empty CSV header: {path}"
        )

    header = [
        column.strip().lstrip("\ufeff")
        for column in header
    ]

    if len(header) != len(set(header)):
        raise ValueError(
            f"Duplicate CSV columns in {path}: {header}"
        )

    missing = REQUIRED_COLUMNS - set(header)

    if missing:
        raise ValueError(
            f"Missing required columns in {path}: "
            f"{sorted(missing)}\n"
            f"Available: {header}"
        )

    return header


# ============================================================
# 3. BUILD STRICT DUCKDB CSV READER
# ============================================================

def build_query(header: list[str]) -> str:
    """Build a strict CSV query using the actual header.

    Defining all columns as VARCHAR prevents automatic type
    inference and keeps source values unchanged.
    """

    column_definitions = ",\n".join(
        f"'{column}': 'VARCHAR'"
        for column in header
    )

    query = f"""
    WITH raw AS (
        SELECT
            organism,
            resistant_time_to_culturetime,
            TRY_CAST(
                resistant_time_to_culturetime AS DOUBLE
            ) AS day_value

        FROM read_csv(
            ?,
            auto_detect = false,
            header = true,
            delim = ',',
            quote = '"',
            escape = '"',
            columns = {{
                {column_definitions}
            }},
            nullstr = ['Null', 'NULL', ''],
            strict_mode = true,
            ignore_errors = false
        )
    ),

    ecoli AS (
        SELECT
            resistant_time_to_culturetime,
            day_value
        FROM raw
        WHERE
            UPPER(organism)
            LIKE '%ESCHERICHIA COLI%'
    )

    SELECT
        COUNT(*) AS total_ecoli_rows,

        COUNT(day_value) AS numeric_day_rows,

        COUNT(*)
            - COUNT(day_value)
            AS missing_or_invalid_day_rows,

        COUNT(*) FILTER (
            WHERE day_value = 0
        ) AS zero_day_rows,

        COUNT(*) FILTER (
            WHERE day_value > 0
        ) AS positive_day_rows,

        COUNT(*) FILTER (
            WHERE day_value < 0
        ) AS negative_day_rows,

        COUNT(*) FILTER (
            WHERE day_value IS NOT NULL
              AND day_value != FLOOR(day_value)
        ) AS noninteger_day_rows,

        100.0 * COUNT(*) FILTER (
            WHERE day_value = 0
        ) / NULLIF(COUNT(*), 0)
            AS zero_day_pct_all_rows,

        100.0 * COUNT(*) FILTER (
            WHERE day_value = 0
        ) / NULLIF(COUNT(day_value), 0)
            AS zero_day_pct_numeric_only,

        MEDIAN(day_value)
            AS median_numeric_days,

        MIN(day_value)
            AS minimum_numeric_days,

        MAX(day_value)
            AS maximum_numeric_days

    FROM ecoli
    """

    return query


# ============================================================
# 4. VALIDATE REPORTED RESULTS
# ============================================================

def check_reported(
    site: str,
    total: int,
    percentage: float,
    median: float | None,
) -> dict[str, bool]:

    expected = REPORTED[site]

    return {
        "total_rows": (
            total == expected["total"]
        ),
        "percentage_1dp": (
            round(percentage, 1)
            == expected["percentage"]
        ),
        "median_days": (
            median == expected["median"]
        ),
    }


# ============================================================
# 5. MAIN VERIFICATION
# ============================================================

def main() -> None:

    print(
        "\nRAW ARMD HISTORICAL RESISTANCE VERIFICATION"
    )
    print("=" * 72)

    connection = duckdb.connect(
        database=":memory:"
    )

    try:

        for site, path in FILES.items():

            print(f"\nSITE: {site}")
            print("-" * 72)
            print(f"Source: {path}")

            # Read the actual site-specific header.
            header = inspect_header(path)

            print(
                f"Detected CSV columns: {len(header)}"
            )

            print(
                "CSV parsing: strict, explicitly quoted, "
                "all VARCHAR"
            )

            # Build the correct reader for this schema.
            query = build_query(header)

            # DuckDB processes the source file directly.
            result = connection.execute(
                query,
                [str(path)],
            ).fetchone()

            if result is None:
                raise RuntimeError(
                    f"No aggregate result for {site}"
                )

            (
                total,
                numeric,
                missing_invalid,
                zero,
                positive,
                negative,
                noninteger,
                zero_pct_all,
                zero_pct_numeric,
                median,
                minimum,
                maximum,
            ) = result

            if total == 0:
                raise ValueError(
                    f"No raw E. coli rows found for {site}"
                )

            # ------------------------------------------------
            # INTERNAL COUNT RECONCILIATION
            # ------------------------------------------------

            assert (
                numeric + missing_invalid
                == total
            ), (
                f"{site}: numeric/missing counts "
                "do not reconcile"
            )

            assert (
                zero
                + positive
                + negative
                == numeric
            ), (
                f"{site}: positive/zero/negative "
                "counts do not reconcile"
            )

            # ------------------------------------------------
            # REPORT RAW COUNTS
            # ------------------------------------------------

            print("\nRAW E. COLI RESISTANCE ROWS")

            print(
                f"Total rows:                {total:,}"
            )

            print(
                f"Numeric day offsets:       {numeric:,}"
            )

            print(
                f"Missing/invalid offsets:   "
                f"{missing_invalid:,}"
            )

            print(
                f"Zero-day rows:             {zero:,}"
            )

            print(
                f"Positive-day rows:         {positive:,}"
            )

            print(
                f"Negative-day rows:         {negative:,}"
            )

            print(
                f"Noninteger numeric days:   "
                f"{noninteger:,}"
            )

            # ------------------------------------------------
            # PERCENTAGE CALCULATION
            # ------------------------------------------------

            print("\nZERO-DAY PERCENTAGES")

            print(
                "All E. coli rows:          "
                f"{zero_pct_all:.4f}%"
            )

            if zero_pct_numeric is not None:
                print(
                    "Numeric-offset rows only:  "
                    f"{zero_pct_numeric:.4f}%"
                )
            else:
                print(
                    "Numeric-offset rows only:  N/A"
                )

            print("\nDAY OFFSET DISTRIBUTION")

            print(
                f"Median days:               {median}"
            )

            print(
                f"Minimum days:              {minimum}"
            )

            print(
                f"Maximum days:              {maximum}"
            )

            # ------------------------------------------------
            # INDEPENDENT REPORT VERIFICATION
            # ------------------------------------------------

            checks = check_reported(
                site=site,
                total=total,
                percentage=zero_pct_all,
                median=median,
            )

            print("\nREPORTED CLAIM VERIFICATION")

            print(
                f"Expected total rows:       "
                f"{REPORTED[site]['total']:,}"
            )

            print(
                f"Expected zero percentage:  "
                f"{REPORTED[site]['percentage']:.1f}%"
            )

            print(
                f"Expected median days:      "
                f"{REPORTED[site]['median']}"
            )

            print(
                "\nTotal count reproduced:    "
                f"{'YES' if checks['total_rows'] else 'NO'}"
            )

            print(
                "Zero percentage reproduced: "
                f"{'YES' if checks['percentage_1dp'] else 'NO'}"
            )

            print(
                "Median reproduced:         "
                f"{'YES' if checks['median_days'] else 'NO'}"
            )

            print(
                "Every offset numeric:      "
                f"{'YES' if missing_invalid == 0 else 'NO'}"
            )

            if all(checks.values()):
                print(
                    "\nRESULT: Reported raw-file "
                    "statistics reproduced."
                )
            else:
                print(
                    "\nRESULT: One or more reported "
                    "statistics were NOT reproduced."
                )

    finally:
        connection.close()

    print("\n" + "=" * 72)
    print("VERIFICATION FINISHED")
    print(
        "Unit: raw historical-resistance rows, "
        "not eligible index culture episodes."
    )


if __name__ == "__main__":
    main()
