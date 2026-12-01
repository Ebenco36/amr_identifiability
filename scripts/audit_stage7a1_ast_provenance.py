
#!/usr/bin/env python3
"""
Stage 7A.1: Independent AST source-to-gold provenance reconciliation.

Purpose
-------
Independently reconstruct recorded S/I/R outcomes from raw microbiology
records and compare them with the eligible-opportunity gold dataset.

The audit checks:
    - Episode matching
    - Antibiotic name normalisation
    - S/I/R interpretation
    - Conflicting interpretations
    - Raw AST row counts
    - Non-interpretable row counts
    - Missing source matches
    - Site-antibiotic discrepancies

Important
---------
The actual ARMD source schemas and the original gold builder are not
bundled with this script.

Run --inspect first to review the source headers.

If column inference is ambiguous, provide --source-config.

The audit does not establish:
    - Laboratory AST testing chronology
    - Completeness of laboratory-held results
    - Missing-at-random assumptions
    - Causal identification
    - Correctness of the original raw data

Only exact, explicitly specified transformations are accepted.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys

from collections import Counter, defaultdict
from pathlib import Path


# ============================================================
# 1. STUDY CONTRACT
# ============================================================

SITES = (
    "stanford",
    "ecuh",
    "utsw",
)

DEFAULT_FILES = {
    "stanford": "microbiology_cultures_cohort.csv",
    "ecuh": "00_microbiology_cultures_cohort.csv",
    "utsw": "microbiology_cultures_cohort.csv",
}

SOURCE_CANDIDATES = {
    "patient": ["anon_id"],
    "encounter": ["pat_enc_csn_id_coded"],
    "order": ["order_proc_id_coded"],
    "time": [
        "order_time_jittered_utc",
        "order_time_jittered",
    ],
    "organism": [
        "organism",
        "organism_name",
        "organism_clean",
        "organism_standardized",
    ],
    "antibiotic": [
        "antibiotic",
        "antibiotic_name",
        "drug",
        "antibiotic_clean",
    ],
    "result": [
        "ast_interpretation",
        "susceptibility",
        "interpretation",
        "sir",
        "result",
        "susceptibility_result",
    ],
}

GOLD_CANDIDATES = {
    "site": [
        "source_site",
        "analysis_site",
    ],
    "patient": ["anon_id"],
    "encounter": ["pat_enc_csn_id_coded"],
    "order": ["order_proc_id_coded"],
    "time": [
        "order_time_jittered",
        "order_time_jittered_utc",
    ],
    "antibiotic": ["antibiotic"],
    "eligible": ["is_eligible"],
    "observed": ["ast_observed"],
    "interpretation": ["ast_interpretation"],
    "conflict": ["ast_conflict"],
    "raw_rows": ["raw_ast_rows"],
    "noninterpretable": ["noninterpretable_rows"],
}

REQUIRED_SOURCE = (
    "patient",
    "encounter",
    "order",
    "time",
    "organism",
    "antibiotic",
    "result",
)

REQUIRED_GOLD = (
    "site",
    "patient",
    "encounter",
    "order",
    "time",
    "antibiotic",
    "eligible",
    "observed",
    "interpretation",
    "conflict",
    "raw_rows",
    "noninterpretable",
)


# ============================================================
# 2. FILE PROVENANCE
# ============================================================

def sha256_file(path: Path) -> str:
    """Compute SHA-256 for an input file."""

    hasher = hashlib.sha256()

    with path.open("rb") as handle:
        for block in iter(
            lambda: handle.read(1 << 20),
            b"",
        ):
            hasher.update(block)

    return hasher.hexdigest()


def read_header(path: Path) -> list[str]:
    """Read and validate a CSV header."""

    if not path.is_file():
        raise FileNotFoundError(
            f"Input file does not exist: {path}"
        )

    with path.open(
        newline="",
        encoding="utf-8-sig",
    ) as handle:
        reader = csv.reader(handle)
        columns = next(reader, None)

    if not columns:
        raise ValueError(
            f"Empty CSV header: {path}"
        )

    if len(columns) != len(set(columns)):
        raise ValueError(
            f"Duplicate columns: {path}"
        )

    return columns


# ============================================================
# 3. SCHEMA RESOLUTION
# ============================================================

def resolve_columns(
    available,
    candidates,
    explicit,
    required,
):
    """
    Resolve column roles.

    An explicitly configured column takes precedence.

    Otherwise, exactly one candidate must be present.
    """

    result = {}

    for role in required:

        if role in explicit:
            selected = explicit[role]

            if selected not in available:
                raise ValueError(
                    f"Configured column for {role} "
                    f"does not exist: {selected}"
                )

        else:
            matches = [
                column
                for column in candidates[role]
                if column in available
            ]

            if len(matches) != 1:
                raise ValueError(
                    f"Cannot uniquely resolve {role}. "
                    f"Available candidates: {matches}. "
                    "Use --source-config."
                )

            selected = matches[0]

        result[role] = selected

    return result


# ============================================================
# 4. NORMALISATION FUNCTIONS
# ============================================================

def normalise_text(value):
    """Strip surrounding whitespace."""

    return (value or "").strip()


def normalise_time(value):
    """
    Preserve timestamps exactly apart from whitespace.

    No timezone conversion, truncation or date coercion
    is performed.
    """

    return normalise_text(value)


def normalise_antibiotic(
    value,
    mapping,
):
    """Normalise whitespace and casing, then apply mapping."""

    name = re.sub(
        r"\s+",
        " ",
        normalise_text(value),
    ).casefold()

    return mapping.get(name, name)



def is_ecoli(value):
    """
    Recognise verified E. coli source organism labels.

    This is an explicit allowlist, not a substring
    or regular-expression guess.

    Additional labels require source-level validation.
    """
    import re

    name = re.sub(
        r"\s+",
        " ",
        (value or "").strip().casefold(),
    )

    name_without_periods = name.replace(".", "")

    allowed = {
        "escherichia coli",
        "e coli",
        "escherichia coli (carbapenem resistant)",
        "esbl escherichia coli",
        # UTSW biotype annotations (17 orders); the gold builder's
        # is_ecoli accepts them, so the audit must as well.
        "escherichia coli biotype 1",
        "escherichia coli biotype 2",
        "escherichia coli bio type 1",
        "escherichia coli bio type 2",
    }

    return name_without_periods in allowed



def normalise_result(value):
    """
    Convert recognised susceptibility interpretations
    to S, I or R.

    Return None for non-interpretable values.
    """

    name = normalise_text(value).upper()

    mapping = {
        "S": "S",
        "SUSCEPTIBLE": "S",
        "I": "I",
        "INTERMEDIATE": "I",
        "R": "R",
        "RESISTANT": "R",
    }

    return mapping.get(name)


# ============================================================
# 5. NUMERIC CONTRACTS
# ============================================================

def parse_integer(
    value,
    role,
    line,
):
    try:
        number = int(value)

    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Line {line}: invalid integer "
            f"{role}={value!r}"
        ) from exc

    if number < 0:
        raise ValueError(
            f"Line {line}: negative {role}"
        )

    return number


def parse_bit(
    value,
    role,
    line,
):
    if value not in ("0", "1"):
        raise ValueError(
            f"Line {line}: invalid binary indicator "
            f"{role}={value!r}"
        )

    return int(value)


# ============================================================
# 6. ANTIBIOTIC MAPPING AND EXCLUSIONS
# ============================================================

def load_antibiotic_map(path):
    """
    Optional explicit mapping file.

    Required columns:
        raw_antibiotic
        canonical_antibiotic
    """

    if path is None:
        return {}

    columns = read_header(path)

    required = {
        "raw_antibiotic",
        "canonical_antibiotic",
    }

    if not required.issubset(columns):
        raise ValueError(
            "Antibiotic mapping file requires: "
            "raw_antibiotic, canonical_antibiotic"
        )

    mapping = {}

    with path.open(
        newline="",
        encoding="utf-8-sig",
    ) as handle:

        for line, row in enumerate(
            csv.DictReader(handle),
            2,
        ):
            source = normalise_antibiotic(
                row["raw_antibiotic"],
                {},
            )

            target = normalise_antibiotic(
                row["canonical_antibiotic"],
                {},
            )

            if not source or not target:
                raise ValueError(
                    f"Mapping line {line}: empty antibiotic"
                )

            if (
                source in mapping
                and mapping[source] != target
            ):
                raise ValueError(
                    f"Mapping line {line}: conflicting "
                    f"mapping for {source}"
                )

            mapping[source] = target

    return mapping


def load_assay_exclusions(path):
    """
    Optional exclusions file.

    Required column:
        antibiotic
    """

    if path is None:
        return set()

    columns = read_header(path)

    if "antibiotic" not in columns:
        raise ValueError(
            "Exclusions file requires antibiotic column"
        )

    exclusions = set()

    with path.open(
        newline="",
        encoding="utf-8-sig",
    ) as handle:

        reader = csv.DictReader(handle)

        for row in reader:
            name = normalise_antibiotic(
                row["antibiotic"],
                {},
            )

            if name:
                exclusions.add(name)

    return exclusions


# ============================================================
# 7. SOURCE FILE RESOLUTION
# ============================================================

def resolve_source_path(
    folder,
    site,
    site_config,
):
    filename = site_config.get(
        "source_file",
        DEFAULT_FILES[site],
    )

    path = Path(filename)

    if path.is_absolute():
        return path

    return folder / path


# ============================================================
# 8. EPISODE KEY
# ============================================================

def episode_key(
    patient,
    encounter,
    order,
    timestamp,
):
    """
    Construct a strict four-component episode key.

    Matching includes the original timestamp string.
    """

    values = (
        normalise_text(patient),
        normalise_text(encounter),
        normalise_text(order),
        normalise_time(timestamp),
    )

    if not all(values):
        raise ValueError(
            f"Incomplete episode key: {values}"
        )

    return values


# ============================================================
# 9. SOURCE AST AGGREGATION
# ============================================================

def aggregate_interpretations(
    valid_row_count,
    distinct_interpretations,
):
    """
    Reconstruct the recorded gold outcome contract.

    No valid S/I/R:
        observed=0, interpretation=''

    Multiple distinct S/I/R:
        observed=1, interpretation='CONFLICT'

    Exactly one distinct S/I/R:
        observed=1, corresponding category
    """

    if valid_row_count == 0:
        return (
            0,
            "",
            0,
        )

    if len(distinct_interpretations) > 1:
        return (
            1,
            "CONFLICT",
            1,
        )

    return (
        1,
        next(iter(distinct_interpretations)),
        0,
    )


# ============================================================
# 10. INDEPENDENT RECONCILIATION
# ============================================================

def reconcile(
    gold_path,
    raw_files,
    source_columns,
    gold_columns,
    antibiotic_mapping,
    assay_exclusions,
    sample_limit=1000,
):
    """
    Reconstruct observed outcomes from raw source rows.

    Every raw AST record is keyed using:
        site, patient, encounter, order, timestamp, antibiotic

    Only eligible gold opportunities are compared.

    The raw reconstruction stores:
        raw_rows
        noninterpretable_rows
        distinct_valid_interpretations
    """

    raw_records = defaultdict(
        lambda: [0, 0, set()]
    )

    raw_counters = Counter()

    # --------------------------------------------------------
    # 10.1 Read raw source records
    # --------------------------------------------------------

    for site, path in raw_files.items():

        columns = source_columns[site]

        with path.open(
            newline="",
            encoding="utf-8-sig",
        ) as handle:

            reader = csv.DictReader(handle)

            for line, row in enumerate(reader, 2):

                if (
                    None in row
                    or any(
                        value is None
                        for value in row.values()
                    )
                ):
                    raise ValueError(
                        f"{path}:{line}: malformed CSV"
                    )

                if not is_ecoli(
                    row[columns["organism"]]
                ):
                    raw_counters[
                        (site, "non_ecoli")
                    ] += 1

                    continue

                antibiotic = normalise_antibiotic(
                    row[columns["antibiotic"]],
                    antibiotic_mapping,
                )

                if not antibiotic:
                    raw_counters[
                        (site, "empty_antibiotic")
                    ] += 1

                    continue

                if antibiotic in assay_exclusions:
                    raw_counters[
                        (site, "excluded_antibiotic")
                    ] += 1

                    continue

                key = (
                    site,
                    *episode_key(
                        row[columns["patient"]],
                        row[columns["encounter"]],
                        row[columns["order"]],
                        row[columns["time"]],
                    ),
                    antibiotic,
                )

                record = raw_records[key]

                record[0] += 1

                interpretation = normalise_result(
                    row[columns["result"]]
                )

                if interpretation is None:
                    record[1] += 1

                else:
                    record[2].add(
                        interpretation
                    )

                raw_counters[
                    (site, "used")
                ] += 1

    # --------------------------------------------------------
    # 10.2 Compare raw reconstruction to gold
    # --------------------------------------------------------

    mismatches = Counter()

    mismatch_samples = []

    eligible_counts = Counter()

    gold_seen = set()

    matched_raw = set()

    unmatched_gold = 0

    with gold_path.open(
        newline="",
        encoding="utf-8-sig",
    ) as handle:

        reader = csv.DictReader(handle)

        for line, row in enumerate(reader, 2):

            if (
                None in row
                or any(
                    value is None
                    for value in row.values()
                )
            ):
                raise ValueError(
                    f"{gold_path}:{line}: malformed CSV"
                )

            columns = gold_columns

            site = normalise_text(
                row[columns["site"]]
            ).casefold()

            if site not in SITES:
                raise ValueError(
                    f"Gold line {line}: "
                    f"unknown site {site}"
                )

            eligible = parse_bit(
                row[columns["eligible"]],
                "eligible",
                line,
            )

            if eligible == 0:
                continue

            key = (
                site,
                *episode_key(
                    row[columns["patient"]],
                    row[columns["encounter"]],
                    row[columns["order"]],
                    row[columns["time"]],
                ),
                normalise_antibiotic(
                    row[columns["antibiotic"]],
                    antibiotic_mapping,
                ),
            )

            if key in gold_seen:
                raise ValueError(
                    f"Gold line {line}: "
                    "duplicate eligible opportunity"
                )

            gold_seen.add(key)

            eligible_counts[site] += 1

            gold_values = (
                parse_bit(
                    row[columns["observed"]],
                    "observed",
                    line,
                ),
                normalise_text(
                    row[columns["interpretation"]]
                ).upper(),
                parse_bit(
                    row[columns["conflict"]],
                    "conflict",
                    line,
                ),
                parse_integer(
                    row[columns["raw_rows"]],
                    "raw_rows",
                    line,
                ),
                parse_integer(
                    row[columns["noninterpretable"]],
                    "noninterpretable",
                    line,
                ),
            )

            # -----------------------------------------------
            # Validate gold internal consistency
            # -----------------------------------------------

            if (
                gold_values[0] == 0
                and gold_values[1] != ""
            ):
                raise ValueError(
                    f"Gold line {line}: outcome present "
                    "but ast_observed=0"
                )

            if (
                gold_values[2] == 1
                and gold_values[1] != "CONFLICT"
            ):
                raise ValueError(
                    f"Gold line {line}: "
                    "conflict flag inconsistent"
                )

            if (
                gold_values[0] == 1
                and gold_values[1] not in {
                    "S",
                    "I",
                    "R",
                    "CONFLICT",
                }
            ):
                raise ValueError(
                    f"Gold line {line}: "
                    "invalid observed interpretation"
                )

            # -----------------------------------------------
            # Reconstruct from raw records
            # -----------------------------------------------

            source = raw_records.get(key)

            if source is None:

                unmatched_gold += 1

                expected = (
                    0,
                    "",
                    0,
                    0,
                    0,
                )

                raw_match = False

            else:

                matched_raw.add(key)

                valid_rows = (
                    source[0] - source[1]
                )

                observed, interpretation, conflict = (
                    aggregate_interpretations(
                        valid_rows,
                        source[2],
                    )
                )

                expected = (
                    observed,
                    interpretation,
                    conflict,
                    source[0],
                    source[1],
                )

                raw_match = True

            # -----------------------------------------------
            # Classify discrepancies
            # -----------------------------------------------

            if gold_values != expected:

                reasons = []

                if not raw_match:
                    reasons.append(
                        "no_matching_raw_key"
                    )

                fields = (
                    "observed",
                    "interpretation",
                    "conflict",
                    "raw_rows",
                    "noninterpretable",
                )

                for role, actual, reconstructed in zip(
                    fields,
                    gold_values,
                    expected,
                ):
                    if actual != reconstructed:
                        reasons.append(
                            f"{role}_mismatch"
                        )

                for reason in reasons:
                    mismatches[
                        (
                            site,
                            key[-1],
                            reason,
                        )
                    ] += 1

                if (
                    len(mismatch_samples)
                    < sample_limit
                ):
                    mismatch_samples.append({
                        "site": site,
                        "antibiotic": key[-1],
                        "episode_key": list(
                            key[1:-1]
                        ),
                        "reasons": reasons,
                        "gold": list(
                            gold_values
                        ),
                        "raw_reconstructed": list(
                            expected
                        ),
                    })

    # --------------------------------------------------------
    # 10.3 Identify unmatched raw keys
    # --------------------------------------------------------

    orphan_keys = [
        key
        for key in raw_records
        if key not in matched_raw
    ]

    orphan_counts = Counter(
        (
            key[0],
            key[-1],
        )
        for key in orphan_keys
    )

    discrepancy_rows = [
        {
            "site": site,
            "antibiotic": antibiotic,
            "reason": reason,
            "count": count,
        }
        for (
            site,
            antibiotic,
            reason,
        ), count in sorted(
            mismatches.items()
        )
    ]

    return {
        "eligible_gold": dict(
            eligible_counts
        ),
        "raw_counters": [
            {
                "site": site,
                "reason": reason,
                "count": count,
            }
            for (
                site,
                reason,
            ), count in sorted(
                raw_counters.items()
            )
        ],
        "unmatched_gold_eligible_keys": (
            unmatched_gold
        ),
        "raw_keys_without_eligible_gold_match": (
            len(orphan_keys)
        ),
        "raw_unmatched_by_site_antibiotic": [
            {
                "site": site,
                "antibiotic": antibiotic,
                "count": count,
            }
            for (
                site,
                antibiotic,
            ), count in sorted(
                orphan_counts.items()
            )
        ],
        "mismatch_count_by_reason": (
            discrepancy_rows
        ),
        "mismatch_samples": (
            mismatch_samples
        ),
        "gold_eligible_reconciliation_pass": (
            not mismatches
        ),
        "completeness_note": (
            "Unmatched raw keys may represent "
            "ineligible opportunities, non-gold "
            "records or source transformation "
            "differences. They are not automatically "
            "gold dataset errors."
        ),
    }


# ============================================================
# 11. SCHEMA INSPECTION
# ============================================================

def inspect_sources(args, config):

    raw_files = {
        site: resolve_source_path(
            getattr(args, site),
            site,
            config.get(
                "sites",
                {},
            ).get(
                site,
                {},
            ),
        )
        for site in SITES
    }

    paths = {
        "gold": args.gold,
        **raw_files,
    }

    for name, path in paths.items():

        print()
        print(f"[{name}]")
        print(path)

        try:
            columns = read_header(path)

            print(
                "COLUMNS:",
                ", ".join(columns),
            )

        except (
            FileNotFoundError,
            ValueError,
        ) as exc:

            print(
                "ERROR:",
                exc,
            )

    print()
    print(
        "Review the source columns and supply "
        "--source-config where required."
    )


# ============================================================
# 12. SYNTHETIC SELF-TESTS
# ============================================================

def self_test():

    assert is_ecoli(
        "Escherichia coli"
    )

    assert is_ecoli(
        "E. coli"
    )

    assert not is_ecoli(
        "Klebsiella pneumoniae"
    )

    assert normalise_result(
        "Susceptible"
    ) == "S"

    assert aggregate_interpretations(
        2,
        {"S", "R"},
    ) == (
        1,
        "CONFLICT",
        1,
    )

    assert aggregate_interpretations(
        1,
        {"I"},
    ) == (
        1,
        "I",
        0,
    )

    assert aggregate_interpretations(
        0,
        set(),
    ) == (
        0,
        "",
        0,
    )

    assert normalise_antibiotic(
        " Ceftriaxone ",
        {},
    ) == "ceftriaxone"

    # --------------------------------------------------------
    # End-to-end synthetic reconciliation
    # --------------------------------------------------------

    import tempfile

    with tempfile.TemporaryDirectory() as folder:

        root = Path(folder)

        source_path = root / "source.csv"

        gold_path = root / "gold.csv"

        source_fields = [
            "anon_id",
            "pat_enc_csn_id_coded",
            "order_proc_id_coded",
            "order_time_jittered",
            "organism",
            "antibiotic",
            "result",
        ]

        def make_raw(
            patient,
            antibiotic,
            result,
        ):
            return {
                "anon_id": patient,
                "pat_enc_csn_id_coded": "e",
                "order_proc_id_coded": "o",
                "order_time_jittered": (
                    "2020-01-01"
                ),
                "organism": (
                    "Escherichia coli"
                ),
                "antibiotic": antibiotic,
                "result": result,
            }

        source_rows = [
            make_raw(
                "p1",
                "ceftriaxone",
                "S",
            ),
            make_raw(
                "p2",
                "meropenem",
                "S",
            ),
            make_raw(
                "p2",
                "meropenem",
                "R",
            ),
        ]

        with source_path.open(
            "w",
            newline="",
        ) as handle:

            writer = csv.DictWriter(
                handle,
                fieldnames=source_fields,
            )

            writer.writeheader()

            writer.writerows(
                source_rows
            )

        gold_fields = [
            "source_site",
            *source_fields[:4],
            "antibiotic",
            "is_eligible",
            "ast_observed",
            "ast_interpretation",
            "ast_conflict",
            "raw_ast_rows",
            "noninterpretable_rows",
        ]

        def make_gold(
            patient,
            antibiotic,
            interpretation,
            conflict,
            raw_rows,
        ):
            source = make_raw(
                patient,
                antibiotic,
                "",
            )

            return {
                "source_site": "stanford",
                **{
                    key: source[key]
                    for key in source_fields[:4]
                },
                "antibiotic": antibiotic,
                "is_eligible": "1",
                "ast_observed": "1",
                "ast_interpretation": (
                    interpretation
                ),
                "ast_conflict": str(
                    conflict
                ),
                "raw_ast_rows": str(
                    raw_rows
                ),
                "noninterpretable_rows": "0",
            }

        gold_rows = [
            make_gold(
                "p1",
                "ceftriaxone",
                "S",
                0,
                1,
            ),
            make_gold(
                "p2",
                "meropenem",
                "CONFLICT",
                1,
                2,
            ),
        ]

        def write_gold():
            with gold_path.open(
                "w",
                newline="",
            ) as handle:

                writer = csv.DictWriter(
                    handle,
                    fieldnames=gold_fields,
                )

                writer.writeheader()

                writer.writerows(
                    gold_rows
                )

        write_gold()

        source_cols = resolve_columns(
            read_header(source_path),
            SOURCE_CANDIDATES,
            {},
            REQUIRED_SOURCE,
        )

        gold_cols = resolve_columns(
            read_header(gold_path),
            GOLD_CANDIDATES,
            {},
            REQUIRED_GOLD,
        )

        result = reconcile(
            gold_path,
            {"stanford": source_path},
            {"stanford": source_cols},
            gold_cols,
            {},
            set(),
        )

        assert result[
            "gold_eligible_reconciliation_pass"
        ]

        assert result[
            "unmatched_gold_eligible_keys"
        ] == 0

        # Introduce a deliberate interpretation error.

        gold_rows[0][
            "ast_interpretation"
        ] = "R"

        write_gold()

        result = reconcile(
            gold_path,
            {"stanford": source_path},
            {"stanford": source_cols},
            gold_cols,
            {},
            set(),
        )

        assert not result[
            "gold_eligible_reconciliation_pass"
        ]

        assert any(
            row["reason"]
            == "interpretation_mismatch"
            for row in result[
                "mismatch_count_by_reason"
            ]
        )

    print(
        "STAGE 7A.1 SELF-TESTS: PASSED"
    )


# ============================================================
# 13. MAIN EXECUTION
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=(
            argparse.RawDescriptionHelpFormatter
        ),
    )

    parser.add_argument(
        "--self-test",
        action="store_true",
    )

    parser.add_argument(
        "--inspect",
        action="store_true",
        help="Inspect CSV schemas before auditing",
    )

    parser.add_argument(
        "--gold",
        type=Path,
        default=Path(
            "reports/audit/step02/"
            "eligible_opportunities.csv"
        ),
    )

    parser.add_argument(
        "--stanford",
        type=Path,
        default=Path(
            "../amr_cascade_platform/"
            "data/raw/armd"
        ),
    )

    parser.add_argument(
        "--ecuh",
        type=Path,
        default=Path(
            "../amr_cascade_platform/"
            "data/raw/armd_ecuh"
        ),
    )

    parser.add_argument(
        "--utsw",
        type=Path,
        default=Path(
            "../amr_cascade_platform/"
            "data/raw/armd_utsw"
        ),
    )

    parser.add_argument(
        "--source-config",
        type=Path,
        help="JSON file with explicit source schemas",
    )

    parser.add_argument(
        "--antibiotic-map",
        type=Path,
        help=(
            "CSV containing raw_antibiotic "
            "and canonical_antibiotic"
        ),
    )

    parser.add_argument(
        "--assay-exclusions",
        type=Path,
        help=(
            "CSV containing antibiotic exclusions"
        ),
    )

    parser.add_argument(
        "--out",
        type=Path,
        default=Path(
            "reports/audit/step07a1_v1"
        ),
    )

    parser.add_argument(
        "--max-samples",
        type=int,
        default=1000,
    )

    args = parser.parse_args()

    if args.self_test:
        return self_test()

    # --------------------------------------------------------
    # Read optional source configuration
    # --------------------------------------------------------

    if args.source_config:

        config = json.loads(
            args.source_config.read_text(
                encoding="utf-8"
            )
        )

    else:
        config = {}

    if args.inspect:
        return inspect_sources(
            args,
            config,
        )

    if args.max_samples < 0:
        parser.error(
            "--max-samples must be non-negative"
        )

    # --------------------------------------------------------
    # Resolve input files
    # --------------------------------------------------------

    raw_files = {
        site: resolve_source_path(
            getattr(args, site),
            site,
            config.get(
                "sites",
                {},
            ).get(
                site,
                {},
            ),
        )
        for site in SITES
    }

    for path in (
        args.gold,
        *raw_files.values(),
    ):
        read_header(path)

    # --------------------------------------------------------
    # Resolve source columns
    # --------------------------------------------------------

    source_columns = {}

    for site, path in raw_files.items():

        explicit = config.get(
            "sites",
            {},
        ).get(
            site,
            {},
        ).get(
            "columns",
            {},
        )

        source_columns[site] = (
            resolve_columns(
                read_header(path),
                SOURCE_CANDIDATES,
                explicit,
                REQUIRED_SOURCE,
            )
        )

    gold_columns = resolve_columns(
        read_header(args.gold),
        GOLD_CANDIDATES,
        config.get(
            "gold_columns",
            {},
        ),
        REQUIRED_GOLD,
    )

    antibiotic_mapping = load_antibiotic_map(
        args.antibiotic_map
    )

    exclusions = load_assay_exclusions(
        args.assay_exclusions
    )

    if antibiotic_mapping and exclusions:

        exclusions = {
            normalise_antibiotic(
                drug,
                antibiotic_mapping,
            )
            for drug in exclusions
        }

    # --------------------------------------------------------
    # Reconcile raw and gold
    # --------------------------------------------------------

    report = reconcile(
        args.gold,
        raw_files,
        source_columns,
        gold_columns,
        antibiotic_mapping,
        exclusions,
        args.max_samples,
    )

    passed = report[
        "gold_eligible_reconciliation_pass"
    ]

    report.update({
        "stage": "7A.1",
        "status": (
            "PASS" if passed else "FAIL"
        ),
        "interpretation": (
            "Recorded-result consistency only. "
            "Does not establish MAR or "
            "laboratory-result completeness."
        ),
        "inputs": {
            "gold": {
                "path": str(
                    args.gold
                ),
                "sha256": sha256_file(
                    args.gold
                ),
            },
            "raw": {
                site: {
                    "path": str(
                        path
                    ),
                    "sha256": sha256_file(
                        path
                    ),
                    "columns": (
                        source_columns[site]
                    ),
                }
                for site, path
                in raw_files.items()
            },
            "gold_columns": (
                gold_columns
            ),
            "antibiotic_map": (
                None
                if args.antibiotic_map is None
                else {
                    "path": str(
                        args.antibiotic_map
                    ),
                    "sha256": sha256_file(
                        args.antibiotic_map
                    ),
                }
            ),
            "assay_exclusions": (
                None
                if args.assay_exclusions is None
                else {
                    "path": str(
                        args.assay_exclusions
                    ),
                    "sha256": sha256_file(
                        args.assay_exclusions
                    ),
                }
            ),
        },
        "limitations": [
            (
                "Builder-specific mappings and "
                "exclusions require independently "
                "verified configuration."
            ),
            (
                "Timestamp strings are matched "
                "exactly; no silent conversion."
            ),
            (
                "The E. coli source filter may differ "
                "from site-specific builder rules."
            ),
            (
                "Unmatched raw records are not "
                "automatically gold-data errors."
            ),
        ],
    })

    # --------------------------------------------------------
    # Write immutable audit outputs
    # --------------------------------------------------------

    args.out.mkdir(
        parents=True,
        exist_ok=True,
    )

    report_path = (
        args.out
        / "ast_provenance_audit.json"
    )

    mismatch_path = (
        args.out
        / "mismatches_by_site_antibiotic.csv"
    )

    if (
        report_path.exists()
        or mismatch_path.exists()
    ):
        raise FileExistsError(
            "Audit outputs already exist. "
            "Choose a new --out directory."
        )

    with report_path.open(
        "x",
        encoding="utf-8",
    ) as handle:

        json.dump(
            report,
            handle,
            indent=2,
            allow_nan=False,
        )

        handle.write("\n")

    with mismatch_path.open(
        "x",
        newline="",
        encoding="utf-8",
    ) as handle:

        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "site",
                "antibiotic",
                "reason",
                "count",
            ],
        )

        writer.writeheader()

        writer.writerows(
            report[
                "mismatch_count_by_reason"
            ]
        )

    # --------------------------------------------------------
    # Console summary
    # --------------------------------------------------------

    print(
        "STAGE 7A.1 SOURCE-TO-GOLD AUDIT:",
        report["status"],
    )

    print(
        "Eligible gold records by site:",
        report["eligible_gold"],
    )

    print(
        "Gold keys without matching raw:",
        report[
            "unmatched_gold_eligible_keys"
        ],
    )

    print(
        "Raw keys without eligible gold match:",
        report[
            "raw_keys_without_eligible_gold_match"
        ],
    )

    mismatch_total = sum(
        row["count"]
        for row in report[
            "mismatch_count_by_reason"
        ]
    )

    print(
        "Mismatch classifications:",
        mismatch_total,
    )

    print(
        "REPORT:",
        report_path,
    )

    if not passed:
        sys.exit(2)


if __name__ == "__main__":
    main()
