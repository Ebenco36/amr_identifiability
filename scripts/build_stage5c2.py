
"""
Stage 5C.2: Observation-status and temporal-provenance ledger.

This is an evidence ledger, NOT a DAG or an identification proof.

It never silently promotes a source-derived clinical proxy
to a true clinical state.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import tempfile

from collections import Counter, defaultdict
from pathlib import Path


# ============================================================
# 1. STUDY CONTRACT
# ============================================================

SITES = {
    "stanford": 61364,
    "ecuh": 56136,
    "utsw": 39294,
}

KEY = (
    "source_site",
    "anon_id",
    "pat_enc_csn_id_coded",
    "order_proc_id_coded",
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


# ============================================================
# 2. OBSERVATION GROUPS
# ============================================================

GROUPS = {
    "baseline": {
        "age_category": (
            "age_category_status",
            "recorded_baseline",
            "candidate_with_temporal_caveat",
        ),
        "gender_source_code": (
            "gender_source_code_status",
            "partially_recorded_attribute",
            "candidate_with_missingness",
        ),
        "care_setting": (
            "care_setting_status",
            "recorded_category_with_unknown",
            "candidate_with_unknown_category",
        ),
        "adi_raw": (
            "adi_raw_status",
            "partially_recorded_context",
            "site_stratified_sensitivity",
        ),
    },
    "history": {
        "med": (
            "med_status",
            "documented_history_proxy",
            "candidate_with_ascertainment_caveat",
        ),
        "organism": (
            "organism_status",
            "documented_history_proxy",
            "candidate_with_ascertainment_caveat",
        ),
        "procedure": (
            "procedure_status",
            "documented_history_proxy",
            "candidate_with_ascertainment_caveat",
        ),
    },
    "comorbidity": {
        "comorbidity": (
            None,
            "partially_temporally_ascertained_diagnoses",
            "candidate_only_after_temporal_review",
        ),
    },
    "restricted": {
        "nursing": (
            "nursing_status",
            "severely_incomplete_history_timing",
            "exploratory_only",
        ),
        "historical_resistance": (
            "historical_resistance_status",
            "provenance_sensitive_history",
            "quarantined_audit_only",
        ),
    },
}


# ============================================================
# 3. UTILITY FUNCTIONS
# ============================================================

def missing(value):
    return str(value).strip().casefold() in NULL


def sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def int01(value, name, line):
    if value not in ("0", "1"):
        raise ValueError(
            f"line {line}: {name} expected 0/1; "
            f"got {value!r}"
        )

    return int(value)


# ============================================================
# 4. CONSTRUCT OBSERVATION-STATUS LEDGER
# ============================================================

def make_ledger():

    entries = [
        {
            "variable": "source_site",
            "observed_field": "source_site",
            "construct": "institution",
            "status": "fully_recorded_design_variable",
            "temporal": "baseline_context",
            "role": "primary_context",
            "limitation": (
                "Site does not encode laboratory policy itself."
            ),
        },
        {
            "variable": "index_culture_time",
            "observed_field": "order_time_jittered",
            "construct": "index culture order-time anchor",
            "status": "fully_recorded_jittered_timestamp",
            "temporal": "index_anchor_not_ast_decision_time",
            "role": "period_context_only",
            "limitation": (
                "Timestamp jitter and source-specific timezone "
                "conventions; cannot establish result availability."
            ),
        },
    ]

    descriptions = {
        "age_category": (
            "recorded age category",
            "index_anchor_provenance_not_independently_established",
        ),
        "gender_source_code": (
            "source gender code, not decoded sex or gender",
            "index_anchor_provenance_not_independently_established",
        ),
        "care_setting": (
            "recorded culture ordering setting",
            "index_order_context",
        ),
        "adi_raw": (
            "raw ADI score",
            "source_measurement_reference_uncertain",
        ),
        "med": (
            "documented prior medication record",
            "positive_day_offset_only",
        ),
        "organism": (
            "documented prior organism record",
            "positive_day_offset_only",
        ),
        "procedure": (
            "named documented prior procedure",
            "positive_day_offset_only",
        ),
        "comorbidity": (
            "documented diagnosis start interval",
            (
                "positive_start_offset_only; "
                "active_at_culture_not_inferred"
            ),
        ),
        "nursing": (
            "documented nursing-home visit offset",
            (
                "positive_day_offset_only; "
                "unknown_offsets_common"
            ),
        ),
        "historical_resistance": (
            "historical resistant organism-drug record",
            (
                "positive_day_offset_only; "
                "pre_decision_availability_unproven"
            ),
        ),
    }

    for family, variables in GROUPS.items():

        for name, (
            status_column,
            state,
            role,
        ) in variables.items():

            construct, temporal = descriptions[name]

            if family == "baseline":
                observed_field = name

            elif family == "history":
                observed_field = f"{name}_prior_365"

            elif family == "comorbidity":
                observed_field = "comorbidity_prior_365"

            elif family == "restricted":
                observed_field = (
                    f"{name}_prior_365"
                )

            else:
                raise ValueError(
                    f"Unknown variable family: {family}"
                )

            entries.append({
                "variable": name,
                "observed_field": observed_field,
                "status_field": status_column,
                "construct": construct,
                "status": state,
                "temporal": temporal,
                "role": role,
                "limitation": (
                    "Recorded status may not be equivalent "
                    "to the true underlying clinical state."
                ),
            })

    # --------------------------------------------------------
    # Variables belonging to the antibiotic-specific
    # missing-data model.
    #
    # They have not yet been joined into the integrated
    # clinical cohort at Stage 5C.2.
    # --------------------------------------------------------

    entries.extend([
        {
            "variable": "E_k",
            "observed_field": "is_eligible",
            "construct": (
                "biologically/site-period eligible "
                "AST opportunity"
            ),
            "status": (
                "fully_recorded_in_opportunity_table_not_in_cohort"
            ),
            "temporal": "opportunity_definition",
            "role": "estimand_denominator",
            "limitation": (
                "Eligibility rules must be versioned "
                "and independently validated."
            ),
        },
        {
            "variable": "R_k",
            "observed_field": "ast_observed",
            "construct": "AST result availability",
            "status": (
                "fully_recorded_in_opportunity_table_not_in_cohort"
            ),
            "temporal": (
                "record_availability_not_lab_testing_indicator"
            ),
            "role": "selection_indicator",
            "limitation": (
                "Does not establish whether a test was "
                "actually performed or suppressed."
            ),
        },
        {
            "variable": "Y_k",
            "observed_field": None,
            "construct": "underlying binary resistance",
            "status": "latent_when_R_k_zero",
            "temporal": "episode_antibiotic_state",
            "role": "target_outcome",
            "limitation": (
                "Observed resistance requires validated "
                "susceptibility coding; not generated in 5C.2."
            ),
        },
        {
            "variable": "Y_k_star",
            "observed_field": None,
            "construct": (
                "recorded binary resistance when R_k=1"
            ),
            "status": "not_yet_joined_to_cohort",
            "temporal": "reported_ast_result",
            "role": "observed_outcome",
            "limitation": (
                "Must be derived from validated observed "
                "culture-drug results."
            ),
        },
        {
            "variable": "R_A",
            "observed_field": (
                "ast_observed_for_upstream_A"
            ),
            "construct": (
                "upstream antibiotic result availability"
            ),
            "status": (
                "fully_recorded_only_in_pair_opportunities"
            ),
            "temporal": "no_testing_order_implied",
            "role": "distinct_upstream_selection",
            "limitation": "Never collapse with R_K.",
        },
        {
            "variable": "R_K",
            "observed_field": (
                "ast_observed_for_downstream_K"
            ),
            "construct": (
                "target antibiotic result availability"
            ),
            "status": (
                "fully_recorded_only_in_pair_opportunities"
            ),
            "temporal": "no_testing_order_implied",
            "role": "distinct_target_selection",
            "limitation": "Never collapse with R_A.",
        },
        {
            "variable": "U",
            "observed_field": None,
            "construct": (
                "unmeasured determinants of resistance "
                "and observation"
            ),
            "status": "latent_hypothesised",
            "temporal": "unknown",
            "role": "candidate_latent_common_cause",
            "limitation": (
                "Unmeasured effects are hypotheses, "
                "not evidence of a particular DAG edge."
            ),
        },
        {
            "variable": "lab_policy",
            "observed_field": None,
            "construct": (
                "laboratory testing/reporting policy"
            ),
            "status": "unobserved_direct_policy_variable",
            "temporal": "site_period_specific",
            "role": "candidate_latent_selection_cause",
            "limitation": (
                "Do not equate observed site/year "
                "with actual laboratory policy."
            ),
        },
    ])

    return entries


# ============================================================
# 5. AUDIT INTEGRATED CLINICAL COHORT
# ============================================================

def audit(path, strict=True):

    totals = Counter()
    per_site = defaultdict(Counter)

    values = defaultdict(
        lambda: defaultdict(Counter)
    )

    seen = set()

    required = set(KEY) | {
        "order_time_jittered"
    }

    # --------------------------------------------------------
    # Collect required status columns.
    # --------------------------------------------------------

    for family, group in GROUPS.items():

        for name, (
            status_column,
            _,
            _,
        ) in group.items():

            if status_column:
                required.add(status_column)

            if family == "baseline":
                required.add(name)

    # --------------------------------------------------------
    # Require explicit clinical-history fields.
    # --------------------------------------------------------

    required.update({
        "comorbidity_unknown_start_present",
        "comorbidity_prior_ever",
        "comorbidity_prior_90",
        "comorbidity_prior_365",
        "nursing_missing_offset",
        "nursing_prior",
        "nursing_prior_90",
        "nursing_prior_365",
        "historical_resistance_same_day",
        "historical_resistance_prior",
        "historical_resistance_prior_90",
        "historical_resistance_prior_365",
    })

    for group in (
        "med",
        "organism",
        "procedure",
    ):

        required.update({
            f"{group}_prior",
            f"{group}_prior_90",
            f"{group}_prior_365",
        })

    # --------------------------------------------------------
    # Stream the integrated clinical CSV.
    # --------------------------------------------------------

    with path.open(
        encoding="utf-8-sig",
        newline="",
    ) as handle:

        reader = csv.DictReader(handle)

        fields = reader.fieldnames or []

        if len(fields) != len(set(fields)):
            raise ValueError(
                "Duplicate CSV headers"
            )

        absent = required - set(fields)

        if absent:
            raise ValueError(
                "Missing integrated columns: "
                f"{sorted(absent)}"
            )

        for line, row in enumerate(reader, 2):

            if (
                None in row
                or any(
                    value is None
                    for value in row.values()
                )
            ):
                raise ValueError(
                    f"Malformed CSV row {line}"
                )

            key = tuple(
                row[column].strip()
                for column in KEY
            )

            site = key[0]

            if (
                site not in SITES
                or any(missing(x) for x in key)
            ):
                raise ValueError(
                    f"Invalid episode key at line {line}"
                )

            if key in seen:
                raise ValueError(
                    f"Duplicate episode at line {line}"
                )

            seen.add(key)

            totals["episodes"] += 1
            per_site[site]["episodes"] += 1

            if missing(
                row["order_time_jittered"]
            ):
                raise ValueError(
                    f"Missing index time at line {line}"
                )

            # -----------------------------------------------
            # Recorded status distributions.
            # -----------------------------------------------

            status_groups = {
                **GROUPS["baseline"],
                **GROUPS["history"],
                **GROUPS["restricted"],
            }

            for name, (
                status_column,
                _,
                _,
            ) in status_groups.items():

                state = row[
                    status_column
                ].strip()

                if missing(state):
                    raise ValueError(
                        f"line {line}: "
                        f"blank status for {name}"
                    )

                values[site][
                    f"{name}_status"
                ][state] += 1

                if name in GROUPS["baseline"]:

                    raw_missing = missing(
                        row[name]
                    )

                    if (
                        state == "observed"
                        and raw_missing
                    ):
                        raise ValueError(
                            f"line {line}: {name} "
                            "observed but blank"
                        )

                    if (
                        state != "observed"
                        and not raw_missing
                    ):
                        raise ValueError(
                            f"line {line}: {name} "
                            "non-observed but nonblank"
                        )

            # -----------------------------------------------
            # Verify nested historical windows.
            # -----------------------------------------------

            for family in (
                "med",
                "organism",
                "procedure",
                "nursing",
                "historical_resistance",
            ):

                p = int01(
                    row[f"{family}_prior"],
                    f"{family}_prior",
                    line,
                )

                p90 = int01(
                    row[f"{family}_prior_90"],
                    f"{family}_prior_90",
                    line,
                )

                p365 = int01(
                    row[f"{family}_prior_365"],
                    f"{family}_prior_365",
                    line,
                )

                if not (
                    p90 <= p365 <= p
                ):
                    raise ValueError(
                        f"line {line}: {family} "
                        "lookback nesting violated"
                    )

                for name, value in (
                    ("prior", p),
                    ("prior_90", p90),
                    ("prior_365", p365),
                ):

                    per_site[site][
                        f"{family}_{name}"
                    ] += value

            # -----------------------------------------------
            # Comorbidity and restricted-history indicators.
            # -----------------------------------------------

            extra_fields = (
                "comorbidity_prior_ever",
                "comorbidity_prior_90",
                "comorbidity_prior_365",
                "comorbidity_unknown_start_present",
                "nursing_missing_offset",
                "historical_resistance_same_day",
            )

            extra = {}

            for name in extra_fields:

                value = int01(
                    row[name],
                    name,
                    line,
                )

                extra[name] = value
                per_site[site][name] += value

            cp = extra[
                "comorbidity_prior_ever"
            ]

            c90 = extra[
                "comorbidity_prior_90"
            ]

            c365 = extra[
                "comorbidity_prior_365"
            ]

            if not (
                c90 <= c365 <= cp
            ):
                raise ValueError(
                    f"line {line}: "
                    "comorbidity nesting violated"
                )

            # -----------------------------------------------
            # UTSW unknown-start decomposition.
            # -----------------------------------------------

            if (
                site == "utsw"
                and extra[
                    "comorbidity_unknown_start_present"
                ] == 1
            ):

                if cp == 1:
                    per_site[site][
                        "unknown_and_prior"
                    ] += 1

                else:
                    per_site[site][
                        "unknown_without_prior"
                    ] += 1

    # ========================================================
    # 6. POPULATION AND MISSINGNESS RECONCILIATION
    # ========================================================

    if strict:

        actual_sites = {
            site: per_site[site]["episodes"]
            for site in SITES
        }

        if actual_sites != SITES:
            raise ValueError(
                "Population gate mismatch: "
                f"{actual_sites} != {SITES}"
            )

        expected_missingness = {
            "stanford": {
                "gender_source_code_status": 33,
                "care_setting_status": 1434,
                "adi_raw_status": 12796,
            },
            "ecuh": {
                "gender_source_code_status": 0,
                "care_setting_status": 630,
                "adi_raw_status": 2363,
            },
            "utsw": {
                "gender_source_code_status": 5,
                "care_setting_status": 12,
                "adi_raw_status": 1349,
            },
        }

        for site, feature_counts in (
            expected_missingness.items()
        ):

            for field, expected in (
                feature_counts.items()
            ):

                missing_count = sum(
                    count
                    for state, count
                    in values[site][field].items()
                    if state != "observed"
                )

                if missing_count != expected:
                    raise ValueError(
                        f"{site}/{field}: "
                        "missingness reconciliation failed: "
                        f"{missing_count} != {expected}"
                    )

        utsw = per_site["utsw"]

        decomposition = (
            utsw["comorbidity_unknown_start_present"],
            utsw["unknown_and_prior"],
            utsw["unknown_without_prior"],
        )

        if decomposition != (
            14891,
            13973,
            918,
        ):
            raise ValueError(
                "UTSW comorbidity decomposition failed: "
                f"{decomposition}"
            )

    # ========================================================
    # 7. ASSEMBLE AUDIT RESULT
    # ========================================================

    return {
        "stage": "5C.2",
        "status": (
            "descriptive_observation_ledger_"
            "not_identification_result"
        ),
        "input_sha256": sha256(path),
        "episodes": totals["episodes"],
        "site_episode_counts": {
            site: per_site[site]["episodes"]
            for site in SITES
        },
        "site_feature_counts": {
            site: dict(per_site[site])
            for site in SITES
        },
        "recorded_status_distributions": {
            site: {
                name: dict(counter)
                for name, counter
                in values[site].items()
            }
            for site in SITES
        },
        "ledger": make_ledger(),
        "interpretation_rules": [
            (
                "Fully recorded fields are not necessarily "
                "error-free measurements of clinical constructs."
            ),
            (
                "No documented history is not confirmed "
                "absence of prior exposure."
            ),
            (
                "Same-day results are not validated "
                "pre-decision predictors."
            ),
            (
                "Observed AST result availability is not "
                "necessarily actual test performance."
            ),
            (
                "m-DAG identification requires explicit "
                "causal and observation assumptions, "
                "positivity, and an estimator-specific proof."
            ),
        ],
    }


# ============================================================
# 8. PUBLISH LEDGER
# ============================================================

def publish(result, out):

    out.mkdir(
        parents=True,
        exist_ok=True,
    )

    target = (
        out / "observation_status_ledger.json"
    )

    table = (
        out / "observation_status_ledger.csv"
    )

    if target.exists() or table.exists():
        raise FileExistsError(
            "Output exists; select a new --out directory"
        )

    with target.open(
        "x",
        encoding="utf-8",
    ) as handle:

        json.dump(
            result,
            handle,
            indent=2,
        )

        handle.write("\n")

    with table.open(
        "x",
        encoding="utf-8",
        newline="",
    ) as handle:

        columns = [
            "variable",
            "observed_field",
            "status_field",
            "construct",
            "status",
            "temporal",
            "role",
            "limitation",
        ]

        writer = csv.DictWriter(
            handle,
            fieldnames=columns,
        )

        writer.writeheader()

        for item in result["ledger"]:
            writer.writerow(item)

    print(
        "STAGE 5C.2 LEDGER PRODUCED:",
        result["episodes"],
        "episodes",
    )

    print("JSON:", target)
    print("CSV:", table)


# ============================================================
# 9. SYNTHETIC SELF-TESTS
# ============================================================

def self_test():

    ledger = make_ledger()

    assert len(ledger) >= 20

    assert not any(
        entry["variable"] == "T"
        for entry in ledger
    )

    required_variables = {
        "R_A",
        "R_K",
        "Y_k",
        "Y_k_star",
        "E_k",
    }

    observed_variables = {
        entry["variable"]
        for entry in ledger
    }

    assert required_variables.issubset(
        observed_variables
    )

    with tempfile.TemporaryDirectory() as directory:

        file = (
            Path(directory) / "sample.csv"
        )

        base = {
            column: ""
            for column in KEY
        }

        base.update({
            "source_site": "stanford",
            "anon_id": "x",
            "pat_enc_csn_id_coded": "e",
            "order_proc_id_coded": "c",
            "order_time_jittered": (
                "2020-01-01 10:00:00"
            ),
            "age_category": "65-74",
            "age_category_status": "observed",
            "gender_source_code": "0",
            "gender_source_code_status": "observed",
            "care_setting": "inpatient",
            "care_setting_status": "observed",
            "adi_raw": "50",
            "adi_raw_status": "observed",
            "comorbidity_unknown_start_present": "0",
            "comorbidity_prior_ever": "0",
            "comorbidity_prior_90": "0",
            "comorbidity_prior_365": "0",
            "nursing_status": (
                "no_linked_source_record"
            ),
            "nursing_missing_offset": "0",
            "historical_resistance_status": (
                "no_qualifying_complete_prior_record"
            ),
            "historical_resistance_same_day": "0",
        })

        for prefix in (
            "med",
            "organism",
            "procedure",
            "nursing",
            "historical_resistance",
        ):

            for suffix in (
                "prior",
                "prior_90",
                "prior_365",
            ):

                base[
                    f"{prefix}_{suffix}"
                ] = "0"

        for prefix in (
            "med",
            "organism",
            "procedure",
        ):

            base[
                f"{prefix}_status"
            ] = "no_qualifying_record"

        with file.open(
            "w",
            encoding="utf-8",
            newline="",
        ) as handle:

            writer = csv.DictWriter(
                handle,
                fieldnames=list(base),
            )

            writer.writeheader()
            writer.writerow(base)

        result = audit(
            file,
            strict=False,
        )

        assert result["episodes"] == 1

        # -----------------------------------------------
        # Invalid nested history test.
        # -----------------------------------------------

        base["med_prior_90"] = "1"

        with file.open(
            "w",
            encoding="utf-8",
            newline="",
        ) as handle:

            writer = csv.DictWriter(
                handle,
                fieldnames=list(base),
            )

            writer.writeheader()
            writer.writerow(base)

        try:

            audit(
                file,
                strict=False,
            )

        except ValueError as exc:

            assert (
                "lookback"
                in str(exc)
            )

        else:

            raise AssertionError(
                "Failed to reject impossible "
                "history-window ordering"
            )

    print(
        "STAGE 5C.2 SELF-TESTS: PASSED"
    )


# ============================================================
# 10. COMMAND-LINE INTERFACE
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
        "--integrated",
        type=Path,
        default=Path(
            "reports/audit/step05c1_v1/"
            "integrated_clinical_cohort.csv"
        ),
    )

    parser.add_argument(
        "--out",
        type=Path,
        default=Path(
            "reports/audit/step05c2_v1"
        ),
    )

    args = parser.parse_args()

    if args.self_test:

        self_test()

    else:

        result = audit(
            args.integrated
        )

        publish(
            result,
            args.out,
        )

        print(
            "SITE EPISODES:",
            result["site_episode_counts"],
        )


if __name__ == "__main__":
    main()
