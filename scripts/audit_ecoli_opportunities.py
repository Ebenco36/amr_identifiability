
"""ARMD E. coli episode and field-integrity audit.

The episode denominator is the eligible E. coli culture population.
The AST denominator is the eligible episode-antibiotic population.

General clinical fields are classified as recorded but
semantically unreviewed until field-specific rules are established.

This implementation never treats absent source records as
confirmed absence of clinical history.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re

from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


# ==========================================================
# 1. DATASET CONTRACT
# ==========================================================

SITES = ("stanford", "ecuh", "utsw")

KEY = (
    "anon_id",
    "pat_enc_csn_id_coded",
    "order_proc_id_coded",
)

BASELINE_EPISODES = {
    "stanford": 61_364,
    "ecuh": 56_136,
    "utsw": 39_294,
}

BASELINE_OPPORTUNITIES = 4_850_020
BASELINE_OBSERVED = 2_475_967

BASELINE_INITIAL_DRUGS = 46
BASELINE_ELIGIBLE_DRUGS = 42

TIME_COLS = (
    "order_time_jittered",
    "order_time_jittered_utc",
)

NULL = frozenset({
    "",
    "null",
    "none",
    "nan",
    "na",
    "n/a",
    "<na>",
    "<null>",
    "nil",
})

AMBIGUOUS = frozenset({
    "unknown",
    "not known",
    "not recorded",
    "not available",
    "unspecified",
    "not specified",
    "missing",
    "?",
})

TRUE = frozenset({
    "1", "true", "t", "yes",
})

FALSE = frozenset({
    "0", "false", "f", "no",
})

SITE_ALIASES = {
    "armd": "stanford",
    "armd_ecuh": "ecuh",
    "armd_utsw": "utsw",
    "ecu health": "ecuh",
}

ECOLI = re.compile(
    r"^(?:esbl\s+)?"
    r"(?:escherichia\s+coli|e\.\s*coli)"
    r"(?:\b|$)",
    re.IGNORECASE,
)

AGE_BINS = frozenset({
    "18-24",
    "25-34",
    "35-44",
    "45-54",
    "55-64",
    "65-74",
    "75-84",
    "85-89",
    "above 90",
    "90+",
    "90 +",
    ">=90",
    "≥90",
})

REFERENCE_ONLY = frozenset({
    "implied_susceptibility_rules",
})

EXPECTED_TABLES = (
    "cohort",
    "demographics",
    "adi_scores",
    "ward_info",
    "comorbidity",
    "prior_med",
    "prior_procedures",
    "antibiotic_class_exposure",
    "antibiotic_subtype_exposure",
    "prior_infecting_organism",
    "microbial_resistance",
    "nursing_home_visits",
    "labs",
    "vitals",
    "implied_susceptibility",
    "implied_susceptibility_rules",
)

SEMANTIC_NOTES = {
    (
        "comorbidity",
        "comorbidity_component_end_days_culture",
    ): (
        "NULL may indicate ongoing comorbidity. "
        "Do not interpret it as absence of diagnosis."
    ),

    ("demographics", "gender"): (
        "0/1 are anonymised gender codes. "
        "Male/female mapping and cross-site equivalence "
        "are not established."
    ),

    (
        "implied_susceptibility",
        "implied_susceptibility",
    ): (
        "An inferred susceptibility is not a directly "
        "observed AST result."
    ),
}


# ==========================================================
# 2. NORMALISATION
# ==========================================================

def clean(value: object) -> str:
    """Normalise a raw string without converting zero to missing."""

    return " ".join(
        str(value).strip().split()
    ).casefold()


def canonical_table(
    value: str,
) -> str:

    value = re.sub(
        r"^\d+_",
        "",
        str(value).strip().casefold(),
    )

    value = re.sub(
        r"^microbiology_cultures?_",
        "",
        value,
    )

    return {
        "priorprocedures": "prior_procedures",
    }.get(value, value)


def canonical_site(
    value: str,
) -> str:

    name = clean(value)
    name = SITE_ALIASES.get(name, name)

    if name not in SITES:
        raise ValueError(
            f"Unknown source site: {value!r}"
        )

    return name


def cols(
    path: Path,
) -> list[str]:

    with path.open(
        encoding="utf-8-sig",
        newline="",
    ) as handle:
        names = next(
            csv.reader(handle),
            [],
        )

    if (
        not names
        or len(names) != len(set(names))
        or any(not name for name in names)
    ):
        raise ValueError(
            f"Invalid CSV header: {path}"
        )

    return names


def digest(
    path: Path,
) -> str:

    d = hashlib.sha256()

    with path.open("rb") as handle:
        for block in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            d.update(block)

    return d.hexdigest()


def bool_value(
    value: str,
    field: str,
) -> bool:

    token = clean(value)

    if token in TRUE:
        return True

    if token in FALSE:
        return False

    raise ValueError(
        f"Invalid {field} Boolean: {value!r}"
    )


# ==========================================================
# 3. FIELD-SPECIFIC SEMANTICS
# ==========================================================

def classify(
    field: str,
    table: str,
) -> str:
    """Only classify domains with explicit rules."""

    if table == "demographics":
        if field in {"age", "gender"}:
            return field

    return "unreviewed"


def valid_age(
    value: str,
) -> bool:

    value = (
        value.replace("–", "-")
        .replace("—", "-")
        .replace("years", "")
        .strip()
    )

    return value in AGE_BINS


def describe_semantics(
    table: str,
    field: str,
    domain: str,
) -> str:

    note = SEMANTIC_NOTES.get(
        (table, field)
    )

    if note:
        return note

    if domain == "age":
        return (
            "Recognised age-bin syntax only. "
            "Cross-site age-bin harmonisation "
            "remains necessary."
        )

    return (
        "Recorded-value presence only. "
        "Field-specific validity, ascertainment "
        "and temporal admissibility are unverified."
    )


# ==========================================================
# 4. AUDITOR
# ==========================================================

class Auditor:

    def __init__(
        self,
        *,
        opportunities: Path,
        inventory: Path,
        roots: dict[str, Path],
        intrinsic: Path | None,
        out: Path,
        interpretability_exclusions: Path | None = None,
        chunk_size: int = 100_000,
        strict: bool = True,
        only_tables: set[str] | None = None,
    ) -> None:

        self.opportunities = opportunities.resolve()
        self.inventory = inventory.resolve()

        self.roots = {
            site: path.resolve()
            for site, path in roots.items()
        }

        if set(self.roots) != set(SITES):
            raise ValueError(
                "All three source-site directories are required"
            )

        self.intrinsic = (
            intrinsic.resolve()
            if intrinsic
            else None
        )

        self.interpretability = (
            interpretability_exclusions.resolve()
            if interpretability_exclusions
            else None
        )

        self.out = out.resolve()

        if chunk_size < 1:
            raise ValueError(
                "chunk_size must be positive"
            )

        self.chunk_size = chunk_size
        self.strict = strict
        self.only_tables = only_tables

        self.episodes = {
            site: {}
            for site in SITES
        }

        self.drugs = {}

        self.opportunity_counts = Counter()
        self.observed_counts = Counter()

        self.drug_summary = defaultdict(
            lambda: [0, 0, 0]
        )

        self.tables = []
        self.fields = []
        self.profiles = []
        self.flags = []

    # ======================================================
    # 5. CSV READER
    # ======================================================

    def chunks(
        self,
        path: Path,
        usecols=None,
    ):

        return pd.read_csv(
            path,
            usecols=usecols,
            dtype=str,
            encoding="utf-8-sig",
            keep_default_na=False,
            na_filter=False,
            on_bad_lines="error",
            chunksize=self.chunk_size,
        )

    # ======================================================
    # 6. VALIDATE ELIGIBLE OPPORTUNITY POPULATION
    # ======================================================

    def load_population(
        self,
    ) -> dict:

        names = cols(
            self.opportunities
        )

        sitecol = next(
            (
                name
                for name in (
                    "source_site",
                    "site",
                    "analysis_site",
                )
                if name in names
            ),
            None,
        )

        timecol = next(
            (
                name
                for name in TIME_COLS
                if name in names
            ),
            None,
        )

        needed = set(KEY) | {
            "organism",
            "antibiotic",
            "ast_observed",
            "is_eligible",
        }

        if (
            not sitecol
            or not timecol
            or not needed.issubset(names)
        ):
            raise ValueError(
                "Eligible CSV is missing required fields: "
                f"{needed - set(names)}"
            )

        usecols = list(KEY) + [
            sitecol,
            timecol,
            "organism",
            "antibiotic",
            "ast_observed",
            "is_eligible",
        ]

        has_interp = (
            "ast_interpretation" in names
        )

        has_conflict = (
            "ast_conflict" in names
        )

        if has_interp:
            usecols.append(
                "ast_interpretation"
            )

        if has_conflict:
            usecols.append(
                "ast_conflict"
            )

        for chunk in self.chunks(
            self.opportunities,
            usecols,
        ):

            for row in chunk.to_dict("records"):

                site = canonical_site(
                    row[sitecol]
                )

                if not bool_value(
                    row["is_eligible"],
                    "is_eligible",
                ):
                    raise ValueError(
                        "Ineligible row in eligible-only population"
                    )

                if not ECOLI.match(
                    row["organism"].strip()
                ):
                    raise ValueError(
                        "Non-E. coli organism: "
                        f"{row['organism']!r}"
                    )

                key = tuple(
                    row[column].strip()
                    for column in KEY
                )

                if any(
                    clean(part) in NULL
                    for part in key
                ):
                    raise ValueError(
                        f"Missing episode identifier: {site}, {key}"
                    )

                time = row[timecol].strip()
                drug = clean(
                    row["antibiotic"]
                )

                if (
                    clean(time) in NULL
                    or drug in NULL
                ):
                    raise ValueError(
                        "Missing culture time or antibiotic"
                    )

                if drug not in self.drugs:
                    self.drugs[drug] = len(
                        self.drugs
                    )

                bit = (
                    1 << self.drugs[drug]
                )

                existing = (
                    self.episodes[site].get(key)
                )

                if existing is None:
                    mask = 0

                else:
                    previous_time, mask = existing

                    if previous_time != time:
                        raise ValueError(
                            "Three-key episode collision "
                            f"with different timestamps: {site}, {key}"
                        )

                if mask & bit:
                    raise ValueError(
                        "Duplicate eligible opportunity: "
                        f"{site}, {key}, {drug}"
                    )

                self.episodes[site][key] = (
                    time,
                    mask | bit,
                )

                observed = bool_value(
                    row["ast_observed"],
                    "ast_observed",
                )

                interpretation = (
                    row["ast_interpretation"]
                    .strip()
                    .upper()
                    if has_interp
                    else ""
                )

                if has_interp:

                    if (
                        observed
                        and interpretation not in {
                            "S", "I", "R", "CONFLICT",
                        }
                    ) or (
                        not observed
                        and interpretation
                    ):
                        raise ValueError(
                            "Inconsistent AST interpretation: "
                            f"{site}, {key}, {drug}"
                        )

                if has_conflict and has_interp:

                    conflict = bool_value(
                        row["ast_conflict"],
                        "ast_conflict",
                    )

                    if conflict != (
                        interpretation == "CONFLICT"
                    ):
                        raise ValueError(
                            "AST conflict indicator disagrees "
                            "with interpretation"
                        )

                self.opportunity_counts[
                    site
                ] += 1

                self.observed_counts[
                    site
                ] += int(observed)

                stats = self.drug_summary[
                    (site, drug)
                ]

                stats[0] += 1
                stats[1] += int(observed)
                stats[2] += int(
                    interpretation == "CONFLICT"
                )

        episode_counts = {
            site: len(self.episodes[site])
            for site in SITES
        }

        actual = {
            "episodes_by_site": episode_counts,
            "opportunities": sum(
                self.opportunity_counts.values()
            ),
            "observed_ast": sum(
                self.observed_counts.values()
            ),
            "eligible_antibiotics": len(
                self.drugs
            ),
        }

        passed = (
            episode_counts == BASELINE_EPISODES
            and actual["opportunities"]
            == BASELINE_OPPORTUNITIES
            and actual["observed_ast"]
            == BASELINE_OBSERVED
            and actual["eligible_antibiotics"]
            == BASELINE_ELIGIBLE_DRUGS
        )

        actual[
            "matches_cascade_aggregate"
        ] = passed

        actual[
            "initial_antibiotic_universe"
        ] = BASELINE_INITIAL_DRUGS

        if self.strict and not passed:
            raise ValueError(
                "Eligibility baseline discrepancy: "
                + json.dumps(actual)
            )

        return actual

    # ======================================================
    # 7. LOAD SOURCE INVENTORY
    # ======================================================

    def load_inventory(self):

        frame = pd.read_csv(
            self.inventory,
            dtype=str,
            keep_default_na=False,
        )

        required = {
            "site",
            "table",
            "source_file",
        }

        if not required.issubset(
            frame.columns
        ):
            raise ValueError(
                "Inventory requires site, table, source_file"
            )

        seen = set()
        entries = []

        for record in frame.to_dict("records"):

            site = canonical_site(
                record["site"]
            )

            table = canonical_table(
                record["table"]
            )

            if (site, table) in seen:
                raise ValueError(
                    f"Duplicate inventory entry: {site}/{table}"
                )

            seen.add(
                (site, table)
            )

            root = self.roots[site]

            relative = Path(
                record["source_file"]
            )

            if relative.is_absolute():
                candidates = [relative]

            else:
                candidates = [
                    root / relative,
                    root / relative.name,
                ]

            good = [
                path.resolve()
                for path in candidates
                if (
                    path.resolve().is_file()
                    and path.resolve().is_relative_to(root)
                )
            ]

            if not good:
                raise FileNotFoundError(
                    f"{site}/{table}: {relative}"
                )

            entries.append(
                (site, table, good[0])
            )

        if any(
            (site, "cohort") not in seen
            for site in SITES
        ):
            raise ValueError(
                "A cohort file is required for every site"
            )

        return entries

    # ======================================================
    # 8. TIMESTAMP VALIDATION
    # ======================================================

    @staticmethod
    def _time_mask(
        values: np.ndarray,
        expected: np.ndarray,
    ) -> np.ndarray:

        same = (
            values == expected
        ).copy()

        if not np.all(same):

            bad = np.flatnonzero(
                ~same
            )

            actual_time = pd.to_datetime(
                values[bad],
                errors="coerce",
                utc=True,
                format="mixed",
            )

            expected_time = pd.to_datetime(
                expected[bad],
                errors="coerce",
                utc=True,
                format="mixed",
            )

            same[bad] = np.asarray(
                (
                    (actual_time == expected_time)
                    & actual_time.notna()
                    & expected_time.notna()
                ),
                dtype=bool,
            )

        return same

    # ======================================================
    # 9. SCAN ONE SOURCE TABLE
    # ======================================================

    def scan_table(
        self,
        site: str,
        table: str,
        path: Path,
        lookup: pd.MultiIndex,
        times: np.ndarray,
    ):

        header = cols(path)

        if not set(KEY).issubset(header):
            raise ValueError(
                f"{site}/{table}: incomplete episode identifiers"
            )

        timecol = next(
            (
                name
                for name in TIME_COLS
                if name in header
            ),
            None,
        )

        if table == "cohort":

            if (
                timecol is None
                or not {
                    "organism",
                    "was_positive",
                }.issubset(header)
            ):
                raise ValueError(
                    f"{site}/cohort: missing time, organism "
                    "or positivity indicator"
                )

        if (
            table == "implied_susceptibility"
            and "organism" not in header
        ):
            raise ValueError(
                "Implied susceptibility must include organism"
            )

        fields = [
            name
            for name in header
            if name not in (
                set(KEY) | set(TIME_COLS)
            )
        ]

        n = len(lookup)
        m = len(fields)

        # These arrays scale with E. coli episodes,
        # not with millions of source rows.
        seen_row = np.zeros(
            n,
            dtype=bool,
        )

        present = np.zeros(
            (m, n),
            dtype=bool,
        )

        null_seen = np.zeros(
            (m, n),
            dtype=bool,
        )

        ambiguous_seen = np.zeros(
            (m, n),
            dtype=bool,
        )

        accepted = np.zeros(
            (m, n),
            dtype=bool,
        )

        unmapped = np.zeros(
            (m, n),
            dtype=bool,
        )

        # Only validated single-valued fields receive
        # episode-level category conflict checks.
        category_masks = {
            j: np.zeros(
                n,
                dtype=np.uint32,
            )
            for j, field in enumerate(fields)
            if classify(field, table) != "unreviewed"
        }

        category_dicts = {
            j: {}
            for j in category_masks
        }

        # Bounded raw-value profiles.
        profile = [
            Counter()
            for _ in fields
        ]

        raw = 0
        key_matched = 0
        time_mismatch = 0
        final_rows = 0
        foreign_org = 0

        # --------------------------------------------------
        # 9A. STREAM SOURCE TABLE
        # --------------------------------------------------

        for chunk in self.chunks(path):

            raw += len(chunk)

            for column in KEY:
                chunk[column] = (
                    chunk[column].str.strip()
                )

            source_keys = (
                pd.MultiIndex.from_frame(
                    chunk[list(KEY)]
                )
            )

            ids = lookup.get_indexer(
                source_keys
            )

            keep = ids >= 0

            key_matched += int(
                keep.sum()
            )

            if not keep.any():
                continue

            matched = chunk.loc[
                keep
            ]

            ix = ids[keep]

            # ------------------------------------------------
            # 9B. TIMESTAMP VALIDATION
            # ------------------------------------------------

            if timecol:

                times_input = (
                    matched[timecol]
                    .str.strip()
                    .to_numpy()
                )

                good = self._time_mask(
                    times_input,
                    times[ix],
                )

                time_mismatch += int(
                    (~good).sum()
                )

                matched = matched.iloc[
                    np.flatnonzero(
                        good
                    )
                ]

                ix = ix[good]

            if len(ix) == 0:
                continue

            # ------------------------------------------------
            # 9C. ORGANISM VALIDATION
            # ------------------------------------------------

            if table in {
                "cohort",
                "implied_susceptibility",
            }:

                # Explicit writable copy fixes the previous
                # read-only NumPy array error.
                ecoli = (
                    matched["organism"]
                    .str.strip()
                    .str.match(
                        ECOLI,
                        na=False,
                    )
                    .to_numpy(
                        dtype=bool,
                        copy=True,
                    )
                )

                if table == "cohort":

                    positive_mask = (
                        matched["was_positive"]
                        .map(clean)
                        .isin(TRUE)
                        .to_numpy(
                            dtype=bool,
                            copy=True,
                        )
                    )

                    ecoli = np.logical_and(
                        ecoli,
                        positive_mask,
                    )

                foreign_org += int(
                    (~ecoli).sum()
                )

                matched = matched.iloc[
                    np.flatnonzero(
                        ecoli
                    )
                ]

                ix = ix[ecoli]

            if len(ix) == 0:
                continue

            final_rows += len(ix)

            seen_row[ix] = True

            # ------------------------------------------------
            # 9D. FIELD VALUE CLASSIFICATION
            # ------------------------------------------------

            for j, field in enumerate(
                fields
            ):

                values = matched[
                    field
                ].map(clean)

                a = values.to_numpy()

                is_null = values.isin(
                    NULL
                ).to_numpy(
                    dtype=bool,
                    copy=True,
                )

                is_ambiguous = values.isin(
                    AMBIGUOUS
                ).to_numpy(
                    dtype=bool,
                    copy=True,
                )

                is_present = ~(
                    is_null | is_ambiguous
                )

                if is_null.any():
                    null_seen[
                        j,
                        ix[is_null],
                    ] = True

                if is_ambiguous.any():
                    ambiguous_seen[
                        j,
                        ix[is_ambiguous],
                    ] = True

                if is_present.any():
                    present[
                        j,
                        ix[is_present],
                    ] = True

                domain = classify(
                    field,
                    table,
                )

                # ------------------------------------------------
                # 9E. DEMOGRAPHICS DOMAIN VALIDATION
                # ------------------------------------------------

                if domain == "gender":

                    valid = np.isin(
                        a,
                        ["0", "1"],
                    )

                elif domain == "age":

                    valid = np.array(
                        [
                            valid_age(value)
                            for value in a
                        ],
                        dtype=bool,
                    )

                else:

                    valid = np.zeros(
                        len(a),
                        dtype=bool,
                    )

                if domain != "unreviewed":

                    invalid = (
                        is_present & ~valid
                    )

                    if invalid.any():
                        unmapped[
                            j,
                            ix[invalid],
                        ] = True

                    if valid.any():

                        accepted[
                            j,
                            ix[valid],
                        ] = True

                        dictionary = category_dicts[j]

                        # Assign a bit to each recognised
                        # category and flag episodes with
                        # multiple distinct values.
                        for value in np.unique(
                            a[valid]
                        ):

                            label = (
                                value.replace("–", "-")
                                .replace("—", "-")
                                .replace("years", "")
                                .strip()
                            )

                            if label not in dictionary:

                                if len(dictionary) >= 31:
                                    raise ValueError(
                                        "Too many categories "
                                        f"for {site}/{table}/{field}"
                                    )

                                dictionary[label] = (
                                    1 << len(dictionary)
                                )

                            selected_ids = ix[
                                valid & (a == value)
                            ]

                            np.bitwise_or.at(
                                category_masks[j],
                                selected_ids,
                                dictionary[label],
                            )

                # ------------------------------------------------
                # 9F. BOUNDED RAW VALUE PROFILE
                # ------------------------------------------------

                # Retains at most 35 named categories plus
                # an overflow category for high-cardinality
                # fields. It is a diagnostic profile, not
                # an exhaustive frequency dictionary.
                for value, count in (
                    values.value_counts(
                        dropna=False
                    ).items()
                ):

                    if (
                        value in profile[j]
                        or len(profile[j]) < 35
                    ):
                        profile[j][value] += int(count)

                    else:
                        profile[j][
                            "<OTHER_DISTINCT_VALUES>"
                        ] += int(count)

        # ====================================================
        # 10. COHORT RECONCILIATION
        # ====================================================

        if table == "cohort":

            if (
                not seen_row.all()
                or time_mismatch
            ):
                raise ValueError(
                    f"{site}/cohort reconciliation failed: "
                    f"unmatched episodes="
                    f"{int((~seen_row).sum())}; "
                    f"timestamp mismatches={time_mismatch}"
                )

        self.tables.append({
            "site": site,
            "table": table,

            "status": (
                "audited"
                if time_mismatch == 0
                else "timestamp_discrepancies"
            ),

            "join_key": (
                "order_key+time"
                if timecol
                else "order_key_only_time_unverifiable"
            ),

            "raw_source_rows": raw,

            "rows_matching_episode_order_key": (
                key_matched
            ),

            "matched_ecoli_rows_after_filters": (
                final_rows
            ),

            "same_order_other_organism_rows_excluded": (
                foreign_org
            ),

            "rows_with_mismatched_order_time": (
                time_mismatch
            ),

            "eligible_ecoli_episodes": n,

            "episodes_with_row": int(
                seen_row.sum()
            ),

            "episodes_without_row": int(
                (~seen_row).sum()
            ),

            "episode_row_coverage": round(
                float(seen_row.mean()),
                6,
            ),
        })

        # ====================================================
        # 11. FIELD-LEVEL EPISODE INTEGRITY
        # ====================================================

        for j, field in enumerate(
            fields
        ):

            domain = classify(
                field,
                table,
            )

            accepted_episode = accepted[j]
            any_present = present[j]

            no_row = int(
                (~seen_row).sum()
            )

            placeholder_only = int(
                (
                    seen_row & ~any_present
                ).sum()
            )

            nonplaceholder = int(
                any_present.sum()
            )

            # These three groups are mutually exclusive.
            assert (
                no_row
                + placeholder_only
                + nonplaceholder
                == n
            )

            conflicts = 0

            if j in category_masks:

                masks = category_masks[j]

                # More than one bit is set when an episode
                # has multiple distinct accepted categories.
                conflicts = int(
                    (
                        (masks != 0)
                        & (
                            (
                                masks
                                & (masks - 1)
                            ) != 0
                        )
                    ).sum()
                )

            record = {
                "site": site,
                "table": table,
                "column": field,

                "validation_domain": domain,

                "eligible_ecoli_episodes": n,

                "episodes_with_row": int(
                    seen_row.sum()
                ),

                "episodes_without_row": no_row,

                "episodes_with_any_nonplaceholder": (
                    nonplaceholder
                ),

                "episodes_with_row_but_no_nonplaceholder": (
                    placeholder_only
                ),

                "episodes_with_literal_null_or_blank": int(
                    null_seen[j].sum()
                ),

                "episodes_with_ambiguous_code": int(
                    ambiguous_seen[j].sum()
                ),

                "episodes_with_accepted_domain_value": (
                    int(accepted_episode.sum())
                    if domain != "unreviewed"
                    else None
                ),

                "episodes_with_unrecognised_nonplaceholder": (
                    int(unmapped[j].sum())
                    if domain != "unreviewed"
                    else None
                ),

                "episodes_with_conflicting_accepted_codes": (
                    conflicts
                    if domain != "unreviewed"
                    else None
                ),

                "episodes_with_accepted_and_placeholder": (
                    int(
                        (
                            accepted_episode
                            & (
                                null_seen[j]
                                | ambiguous_seen[j]
                            )
                        ).sum()
                    )
                    if domain != "unreviewed"
                    else None
                ),

                "episode_nonplaceholder_fraction": round(
                    nonplaceholder / n,
                    6,
                ),

                "semantic_review_status": (
                    "provisional_domain_validated"
                    if domain != "unreviewed"
                    else "not_validated"
                ),

                "interpretation": describe_semantics(
                    table,
                    field,
                    domain,
                ),
            }

            self.fields.append(
                record
            )

            if domain != "unreviewed":

                if (
                    record[
                        "episodes_with_unrecognised_nonplaceholder"
                    ]
                    or conflicts
                ):
                    self.flags.append(
                        record.copy()
                    )

            # Raw values are reported in addition
            # to episode-level availability.
            for value, rows in (
                profile[j].most_common()
            ):

                self.profiles.append({
                    "site": site,
                    "table": table,
                    "column": field,
                    "raw_normalised_value": value,
                    "matched_source_rows": rows,
                    "profile_capped": (
                        value == "<OTHER_DISTINCT_VALUES>"
                    ),
                })

        print(
            f"{site:9} "
            f"{table:33} "
            f"{int(seen_row.sum()):>7,}/{n:,} episodes; "
            f"{raw:,} source rows",
            flush=True,
        )

    # ======================================================
    # 12. PROVENANCE VALIDATION
    # ======================================================

    def check_reference_provenance(
        self,
    ):

        manifest_path = (
            self.opportunities.with_suffix(
                ".audit.json"
            )
        )

        if not manifest_path.is_file():

            return {
                "status": (
                    "original_builder_manifest_missing"
                )
            }

        source = json.loads(
            manifest_path.read_text(
                encoding="utf-8"
            )
        )

        hashes = source.get(
            "reference_sha256",
            {},
        )

        checks = {}

        references = (
            ("intrinsic", self.intrinsic),
            (
                "interpretability_exclusions",
                self.interpretability,
            ),
        )

        for label, path in references:

            if path is None:
                checks[label] = (
                    "not_supplied"
                )
                continue

            actual = digest(path)
            expected = hashes.get(label)

            if (
                expected
                and expected != actual
            ):
                raise ValueError(
                    "Builder reference hash changed: "
                    f"{label}"
                )

            checks[label] = (
                "hash_verified"
                if expected
                else "hash_not_in_builder_manifest"
            )

        return checks

    # ======================================================
    # 13. EXECUTION
    # ======================================================

    def run(self):

        baseline = self.load_population()

        provenance = (
            self.check_reference_provenance()
        )

        entries = self.load_inventory()

        selected = [
            entry
            for entry in entries
            if (
                self.only_tables is None
                or entry[1] in self.only_tables
            )
        ]

        if self.only_tables is not None:

            unknown = (
                self.only_tables
                - {entry[1] for entry in entries}
            )

            if unknown:
                raise ValueError(
                    "Selected tables absent from inventory: "
                    f"{sorted(unknown)}"
                )

        for site in SITES:

            keys = list(
                self.episodes[site]
            )

            lookup = (
                pd.MultiIndex.from_tuples(
                    keys,
                    names=KEY,
                )
            )

            if not lookup.is_unique:
                raise ValueError(
                    f"Nonunique episode keys at {site}"
                )

            times = np.asarray(
                [
                    self.episodes[site][key][0]
                    for key in keys
                ],
                dtype=object,
            )

            for (
                row_site,
                table,
                path,
            ) in selected:

                if row_site != site:
                    continue

                if table in REFERENCE_ONLY:

                    self.tables.append({
                        "site": site,
                        "table": table,
                        "status": (
                            "reference_only_no_episode_join"
                        ),
                        "eligible_ecoli_episodes": len(keys),
                    })

                    continue

                self.scan_table(
                    site,
                    table,
                    path,
                    lookup,
                    times,
                )

            available = {
                table
                for row_site, table, _
                in entries
                if row_site == site
            }

            expected_here = (
                self.only_tables
                if self.only_tables is not None
                else set(EXPECTED_TABLES)
            )

            for missing_table in sorted(
                expected_here - available
            ):

                self.tables.append({
                    "site": site,
                    "table": missing_table,
                    "status": (
                        "not_supplied_by_site"
                    ),
                    "eligible_ecoli_episodes": (
                        len(keys)
                    ),
                })

        # ====================================================
        # 14. WRITE DIAGNOSTIC REPORTS
        # ====================================================

        self.out.mkdir(
            parents=True,
            exist_ok=True,
        )

        pd.DataFrame(
            self.tables
        ).to_csv(
            self.out / "table_episode_coverage.csv",
            index=False,
        )

        pd.DataFrame(
            self.fields
        ).to_csv(
            self.out / "field_episode_coverage.csv",
            index=False,
        )

        pd.DataFrame(
            self.profiles
        ).to_csv(
            self.out / "field_value_profiles.csv",
            index=False,
        )

        pd.DataFrame(
            self.flags
        ).to_csv(
            self.out / "semantic_flags.csv",
            index=False,
        )

        observations = [
            {
                "site": site,
                "antibiotic": drug,
                "eligible_opportunities": stats[0],
                "observed_ast": stats[1],
                "unobserved_ast": (
                    stats[0] - stats[1]
                ),
                "conflicting_ast": stats[2],
            }
            for (site, drug), stats
            in sorted(
                self.drug_summary.items()
            )
        ]

        pd.DataFrame(
            observations
        ).to_csv(
            self.out / "eligible_ast_observation.csv",
            index=False,
        )

        manifest = {
            "baseline": baseline,

            "scope": (
                "full"
                if self.only_tables is None
                else "selected_tables_only"
            ),

            "selected_tables": (
                sorted(self.only_tables)
                if self.only_tables
                else None
            ),

            "source_table_count_in_inventory": (
                len(entries)
            ),

            "source_tables_audited": len([
                row
                for row in self.tables
                if row["status"] not in {
                    "reference_only_no_episode_join",
                    "not_supplied_by_site",
                }
            ]),

            "reference_provenance": provenance,

            "opportunities_sha256": digest(
                self.opportunities
            ),

            "inventory_sha256": digest(
                self.inventory
            ),

            "warnings": [
                "Source-row presence does not establish "
                "complete clinical history.",

                "Generic fields remain semantically "
                "unreviewed.",

                "NULL in comorbidity end date may mean "
                "ongoing disease rather than missing history.",

                "Absent direct S/I/R does not prove that "
                "no laboratory test was performed.",

                "Temporal and causal admissibility require "
                "field-specific review.",
            ],
        }

        (
            self.out / "manifest.json"
        ).write_text(
            json.dumps(
                manifest,
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )

        print(
            f"Integrity audit complete: {self.out} "
            f"(scope={manifest['scope']})",
            flush=True,
        )

        return manifest


# ==========================================================
# 15. COMMAND LINE
# ==========================================================

def main():

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--opportunities",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--inventory",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--intrinsic",
        type=Path,
    )

    parser.add_argument(
        "--interpretability-exclusions",
        type=Path,
    )

    for site in SITES:
        parser.add_argument(
            f"--{site}",
            type=Path,
            required=True,
        )

    parser.add_argument(
        "--out",
        type=Path,
        default=Path(
            "reports/audit/step02/table_audit_v2"
        ),
    )

    parser.add_argument(
        "--chunk-size",
        type=int,
        default=100_000,
    )

    parser.add_argument(
        "--tables",
        type=str,
        default=None,
        help=(
            "Comma-separated canonical table names, "
            "e.g. demographics,ward_info,adi_scores"
        ),
    )

    parser.add_argument(
        "--allow-baseline-mismatch",
        action="store_true",
    )

    args = parser.parse_args()

    selected = (
        {
            canonical_table(name)
            for name in args.tables.split(",")
            if name.strip()
        }
        if args.tables
        else None
    )

    auditor = Auditor(
        opportunities=args.opportunities,
        inventory=args.inventory,

        roots={
            site: getattr(args, site)
            for site in SITES
        },

        intrinsic=args.intrinsic,

        interpretability_exclusions=(
            args.interpretability_exclusions
        ),

        out=args.out,

        chunk_size=args.chunk_size,

        strict=(
            not args.allow_baseline_mismatch
        ),

        only_tables=selected,
    )

    auditor.run()


if __name__ == "__main__":
    main()
