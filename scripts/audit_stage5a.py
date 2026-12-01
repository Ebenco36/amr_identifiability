
"""Stage 5A: freeze a clinical-feature specification and verify the eligible cohort.

Only standard-library dependencies. No patient-level export or source mutation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

SITES = {"stanford": 61364, "ecuh": 56136, "utsw": 39294}
EXPECTED = {"opportunities": 4850020, "observed_ast": 2475967, "antibiotics": 42}
KEY = ("source_site", "anon_id", "pat_enc_csn_id_coded", "order_proc_id_coded")
NULL = {"", "null", "none", "nan", "na", "n/a", "<na>", "<null>"}


def feature(name, source, role, availability, definition, rule, missing, caveat=""):
    return dict(
        name=name,
        source=source,
        role=role,
        availability=availability,
        definition=definition,
        temporal_rule=rule,
        missingness=missing,
        limitations=caveat,
    )


def build_contract():
    return {
        "schema_version": "1.0.0",
        "stage": "5A",
        "status": "provisional_contract_not_constructed",
        "unit": "one eligible E. coli index culture episode",
        "population": {
            "sites": SITES,
            **EXPECTED,
            "key": list(KEY),
            "time_field": "order_time_jittered",
        },
        "index_anchor": {
            "definition": (
                "Recorded index-culture order timestamp "
                "(jittered in public data)"
            ),
            "warning": (
                "The order timestamp is not automatically the "
                "AST panel-selection, reporting, or clinician decision time."
            ),
            "historical_rule": (
                "For candidate pre-index features, require strictly positive "
                "documented days-before-index offsets; zero, negative, invalid, "
                "and unknown offsets are not affirmative prior history."
            ),
            "same_day_policy": (
                "Quarantine; do not silently classify as prior or absent."
            ),
            "post_index_policy": (
                "Exclude from pre-index feature values."
            ),
        },
        "availability_states": {
            "documented_prior": (
                "At least one qualifying strictly pre-index source record."
            ),
            "no_qualifying_record": (
                "No qualifying event documented in observed source; "
                "not proof of no event."
            ),
            "temporally_ambiguous": (
                "Same-day or otherwise non-orderable record exists "
                "without a qualifying earlier record."
            ),
            "source_unavailable": (
                "Relevant table or site-specific field cannot "
                "support the feature."
            ),
            "invalid_or_conflicting": (
                "Row-level source validity fails or conflicting "
                "episode-level source values prevent interpretation."
            ),
        },
        "feature_rules": [
            feature(
                "age_category",
                "demographics",
                "baseline",
                "approved_with_missing_state",
                "Source-reported index age category, including above-90 representation",
                "Index-recorded baseline attribute",
                "Preserve unknown separately",
                "Do not treat categories as exact ages",
            ),
            feature(
                "gender_source_code",
                "demographics",
                "baseline",
                "approved_with_missing_state",
                "Raw 0/1 categories only",
                "Index-recorded baseline attribute",
                "Preserve unknown separately",
                "Do not infer sex labels from numeric codes",
            ),
            feature(
                "care_setting",
                "ward + ordering_mode",
                "baseline",
                "approved_with_missing_state",
                "Reconciled inpatient/outpatient/unknown",
                "Index ordering setting",
                "Unknown is a valid category",
                "Ward flags are nonexclusive; do not add redundant flags "
                "alongside resolved setting",
            ),
            feature(
                "adi_raw",
                "ADI profile",
                "baseline",
                "site_stratified_only",
                "Source numeric ADI, 1..100",
                "Available index-linked profile",
                "Missing ADI remains missing",
                "Site equivalence and geographic construction unverified",
            ),
            feature(
                "prior_antibiotic_90d",
                "prior medications + antibiotic class",
                "history",
                "candidate",
                "At least one medication event with 0 < days before index <= 90",
                "Strictly positive offset, <=90",
                "Use documented_prior/no_qualifying_record/"
                "temporally_ambiguous/source_unavailable",
                "Medication record does not prove administration; "
                "same-day records excluded",
            ),
            feature(
                "prior_antibiotic_365d",
                "prior medications + antibiotic class",
                "history",
                "candidate",
                "At least one medication event with 0 < days before index <= 365",
                "Strictly positive offset, <=365",
                "Explicit documentation state",
                "Medication record does not prove administration",
            ),
            feature(
                "prior_organism_90d",
                "prior infecting organisms",
                "history",
                "candidate",
                "Documented prior organism within 90 days",
                "Strictly positive source offset, <=90",
                "Explicit documentation state",
                "Avoid equating organism history with confirmed infection",
            ),
            feature(
                "prior_organism_365d",
                "prior infecting organisms",
                "history",
                "candidate",
                "Documented prior organism within 365 days",
                "Strictly positive source offset, <=365",
                "Explicit documentation state",
                "Do not infer a negative history from absence",
            ),
            feature(
                "prior_comorbidity",
                "comorbidity intervals",
                "history",
                "quarantined_pending_interval_contract",
                "Named comorbidity with valid earlier onset "
                "and interval consistency",
                "Start before index; quarantine inverted intervals; "
                "missing start not negative",
                "Unknown-onset distinct from no documented qualifying onset",
                "418 Stanford and 5 ECUH inverted source intervals; "
                "UTSW has substantial missing start offsets",
            ),
            feature(
                "prior_procedure_365d",
                "prior procedures",
                "history",
                "candidate_site_specific",
                "Named procedure documented within 365 days",
                "Strictly positive time-to-index offset, <=365",
                "Unlabelled and absent source entries not negative",
                "ECUH has many blank procedure labels",
            ),
            feature(
                "prior_nursing_home_365d",
                "nursing home visits",
                "history",
                "exploratory_only",
                "Documented nursing facility visit within 365 days",
                "Field is day offset, not count; require 0 < offset <= 365",
                "Missing offset is unavailable, not no visit",
                "Very sparse prior records and large site-specific incompleteness",
            ),
            feature(
                "prior_resistance_365d",
                "microbial_resistance",
                "history",
                "quarantined_provenance_sensitivity",
                "Candidate earlier resistant organism–drug record within 365 days",
                "Strictly positive offset, <=365; all zero-day entries excluded",
                "Unmatched source provenance remains unresolved",
                "Source culture match does not prove unique event identity "
                "or result availability",
            ),
            feature(
                "same_day_resistance_flag",
                "microbial_resistance",
                "quality_only",
                "audit_only_not_predictor",
                "Indicates zero-day historical-resistance record",
                "Same-day, timing unresolved",
                "Explicit detection status",
                "Potential index-culture contamination; "
                "never use as baseline predictor",
            ),
            feature(
                "index_ast_observed",
                "eligible opportunities",
                "outcome_process",
                "separate_outcome_table",
                "Observed AST indicator for antibiotic k",
                "Index episode",
                "Eligible vs unobserved distinct",
                "Never an input to pre-index clinical feature matrix",
            ),
            feature(
                "index_resistance",
                "observed AST",
                "outcome",
                "separate_outcome_table",
                "Current susceptibility result where observed",
                "Index episode",
                "Unobserved is missing, not susceptible",
                "Never an input to pre-index clinical feature matrix",
            ),
        ],
        "invariants": [
            "One row per eligible index episode when Stage 5B is constructed.",
            "Never alter eligibility or opportunity denominators during feature derivation.",
            "Keep the upstream and downstream AST observation indicators distinct (R_A, R_K).",
            "Separate data-derived documentation from biological absence.",
            "Do not use index AST outcomes or AST result observation as pre-index clinical features.",
            "Historical offsets are site-specific and may use different timestamp conventions; "
            "do not infer event availability from collection dates.",
            "Do not condition eligibility on presence of historical source rows.",
            "Quarantine invalid history rows rather than excluding otherwise eligible episodes.",
        ],
    }


def parse_utc(s):
    """Parse an episode timestamp without assuming a missing timezone.

    Timezone-aware timestamps are normalised to UTC.

    Timezone-naive timestamps remain naive and are compared
    only against other naive timestamps.

    This function does not infer an undocumented timezone.
    """

    raw = str(s).strip()

    if not raw or raw.lower() in NULL:
        raise ValueError("Missing episode timestamp")

    try:
        dt = datetime.fromisoformat(
            raw.replace("Z", "+00:00")
        )
    except ValueError as exc:
        raise ValueError(
            f"Unparseable episode timestamp: {raw!r}"
        ) from exc

    if dt.tzinfo is None:
        return dt

    return dt.astimezone(timezone.utc)


def audit_opportunities(path, strict=True):
    required = {
        "source_site",
        *KEY,
        "order_time_jittered",
        "antibiotic",
        "is_eligible",
        "ast_observed",
    }

    episodes = {}
    per_site = Counter()

    n_rows = 0
    n_observed = 0
    antibiotics = set()

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as handle:

        reader = csv.DictReader(handle)
        missing = required - set(reader.fieldnames or [])

        if missing:
            raise ValueError(
                f"Missing opportunity columns: {sorted(missing)}"
            )

        for line, row in enumerate(reader, start=2):
            site = row["source_site"].strip()

            if site not in SITES:
                raise ValueError(
                    f"Line {line}: unknown site {site!r}"
                )

            if (
                row["is_eligible"].strip() != "1"
                or row["ast_observed"].strip() not in ("0", "1")
            ):
                raise ValueError(
                    f"Line {line}: invalid eligibility/observation flags"
                )

            k = tuple(
                row[f].strip()
                for f in KEY
            )

            if any(
                not x or x.lower() in NULL
                for x in k
            ):
                raise ValueError(
                    f"Line {line}: missing episode key"
                )

            antibiotic = " ".join(
                row["antibiotic"]
                .strip()
                .casefold()
                .split()
            )

            if not antibiotic or antibiotic in NULL:
                raise ValueError(
                    f"Line {line}: blank antibiotic"
                )

            stamp = row["order_time_jittered"].strip()
            prior = episodes.get(k)

            if prior is None:
                episodes[k] = (
                    stamp,
                    parse_utc(stamp),
                )
                per_site[site] += 1

            elif prior[0] != stamp:
                current_time = parse_utc(stamp)
                previous_time = prior[1]

                previous_aware = (
                    previous_time.tzinfo is not None
                )

                current_aware = (
                    current_time.tzinfo is not None
                )

                if previous_aware != current_aware:
                    raise ValueError(
                        f"Line {line}: inconsistent timezone "
                        "representation for the same episode"
                    )

                if previous_time != current_time:
                    raise ValueError(
                        f"Line {line}: conflicting episode timestamps"
                    )

            n_rows += 1

            n_observed += (
                row["ast_observed"].strip() == "1"
            )

            antibiotics.add(antibiotic)

    actual = {
        "opportunities": n_rows,
        "observed_ast": n_observed,
        "antibiotics": len(antibiotics),
        "site_episodes": {
            site: per_site[site]
            for site in SITES
        },
        "episodes": len(episodes),
    }

    if strict and (
        any(
            actual[k] != EXPECTED[k]
            for k in EXPECTED
        )
        or actual["site_episodes"] != SITES
    ):
        raise ValueError(
            f"Stage 2 baseline contract failed: {actual}"
        )

    return actual


def validate_contract(contract):
    features = contract["feature_rules"]

    names = [
        f["name"]
        for f in features
    ]

    if len(names) != len(set(names)):
        raise ValueError(
            "Duplicate feature names"
        )

    required_fields = (
        "name",
        "source",
        "role",
        "availability",
        "definition",
        "temporal_rule",
        "missingness",
    )

    for f in features:
        if not all(
            f.get(k)
            for k in required_fields
        ):
            raise ValueError(
                f"Incomplete feature definition: {f['name']}"
            )

    quality = {
        f["name"]: f
        for f in features
    }

    forbidden = (
        "same_day_resistance_flag",
        "index_ast_observed",
        "index_resistance",
    )

    for name in forbidden:
        if quality[name]["availability"] in (
            "approved_with_missing_state",
            "candidate",
        ):
            raise ValueError(
                f"Forbidden pre-index predictor: {name}"
            )

    return True


def test():
    contract = build_contract()

    assert validate_contract(contract)

    assert len({
        f["name"]
        for f in contract["feature_rules"]
    }) == len(contract["feature_rules"])

    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as d:
        p = Path(d) / "opps.csv"

        fields = [
            "source_site",
            "anon_id",
            "pat_enc_csn_id_coded",
            "order_proc_id_coded",
            "order_time_jittered",
            "antibiotic",
            "is_eligible",
            "ast_observed",
        ]

        with p.open(
            "w",
            newline="",
            encoding="utf-8",
        ) as h:

            writer = csv.DictWriter(
                h,
                fieldnames=fields,
            )

            writer.writeheader()

            writer.writerow({
                "source_site": "stanford",
                "anon_id": "a",
                "pat_enc_csn_id_coded": "b",
                "order_proc_id_coded": "c",
                "order_time_jittered": "2020-01-01 12:30:00+00:00",
                "antibiotic": "ampicillin",
                "is_eligible": "1",
                "ast_observed": "1",
            })

            writer.writerow({
                "source_site": "stanford",
                "anon_id": "a",
                "pat_enc_csn_id_coded": "b",
                "order_proc_id_coded": "c",
                "order_time_jittered": "2020-01-01T12:30:00Z",
                "antibiotic": "ceftriaxone",
                "is_eligible": "1",
                "ast_observed": "0",
            })

        output = audit_opportunities(
            p,
            strict=False,
        )

        assert output["episodes"] == 1
        assert output["opportunities"] == 2
        assert output["observed_ast"] == 1

        with p.open(
            "a",
            encoding="utf-8",
            newline="",
        ) as h:

            writer = csv.DictWriter(
                h,
                fieldnames=fields,
            )

            writer.writerow({
                "source_site": "stanford",
                "anon_id": "a",
                "pat_enc_csn_id_coded": "b",
                "order_proc_id_coded": "c",
                "order_time_jittered": "2020-01-02T12:30:00Z",
                "antibiotic": "fosfomycin",
                "is_eligible": "1",
                "ast_observed": "0",
            })

        try:
            audit_opportunities(
                p,
                strict=False,
            )

        except ValueError as exc:
            assert (
                "conflicting episode timestamps"
                in str(exc)
            )

        else:
            raise AssertionError(
                "Timestamp conflict was not detected"
            )

    print(
        "STAGE 5A SELF-TESTS: PASSED"
    )


def main():
    ap = argparse.ArgumentParser(
        description=__doc__
    )

    ap.add_argument(
        "--self-test",
        action="store_true",
    )

    ap.add_argument(
        "--opportunities",
        type=Path,
        default=Path(
            "reports/audit/step02/eligible_opportunities.csv"
        ),
    )

    ap.add_argument(
        "--out",
        type=Path,
        default=Path(
            "reports/audit/step05a"
        ),
    )

    args = ap.parse_args()

    if args.self_test:
        test()
        return

    contract = build_contract()
    validate_contract(contract)

    audit = audit_opportunities(
        args.opportunities,
        strict=True,
    )

    args.out.mkdir(
        parents=True,
        exist_ok=True,
    )

    contract_file = (
        args.out / "clinical_feature_contract.json"
    )

    audit_file = (
        args.out / "population_gate.json"
    )

    for p in (
        contract_file,
        audit_file,
    ):
        if p.exists():
            raise FileExistsError(
                f"Refusing to overwrite existing output: {p}"
            )

    payload = (
        json.dumps(
            contract,
            indent=2,
            ensure_ascii=False,
        ) + "\n"
    )

    contract_file.write_text(
        payload,
        encoding="utf-8",
    )

    audit_file.write_text(
        json.dumps(
            {
                "stage": "5A",
                "status": "population_gate_passed",
                "counts": audit,
                "contract_sha256": hashlib.sha256(
                    payload.encode("utf-8")
                ).hexdigest(),
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    print(
        "STAGE 5A POPULATION GATE: PASSED"
    )

    print(
        json.dumps(
            audit,
            indent=2,
        )
    )

    print(
        f"CONTRACT: {contract_file}"
    )

    print(
        f"GATE: {audit_file}"
    )


if __name__ == "__main__":
    main()
