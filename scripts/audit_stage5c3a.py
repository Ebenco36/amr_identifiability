
"""Stage 5C.3A: discover AST outcome sources and audit raw coding.

No binary resistance outcome is constructed at this stage.

Outputs:
    ast_outcome_schema_audit.json

The audit reports raw susceptibility labels and candidate source
tables, while retaining the validated eligible-opportunity counts.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import tempfile

from collections import Counter
from pathlib import Path


SITES = (
    "stanford",
    "ecuh",
    "utsw",
)

KEY = (
    "anon_id",
    "pat_enc_csn_id_coded",
    "order_proc_id_coded",
)

TIMES = (
    "order_time_jittered_utc",
    "order_time_jittered",
)

FIELDS = (
    "organism",
    "antibiotic",
    "susceptibility",
)

EXPECTED = {
    "stanford": 61364,
    "ecuh": 56136,
    "utsw": 39294,
}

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
# 1. UTILITIES
# ============================================================

def clean(value):
    return " ".join(
        str(value or "")
        .strip()
        .casefold()
        .split()
    )


def header(path):

    with path.open(
        encoding="utf-8-sig",
        newline="",
    ) as handle:

        fields = next(
            csv.reader(handle),
            [],
        )

    if (
        not fields
        or len(fields) != len(set(fields))
    ):
        raise ValueError(
            f"Empty or duplicate CSV header: {path}"
        )

    return fields


def hashfile(path):

    result = hashlib.sha256()

    with path.open("rb") as handle:

        for chunk in iter(
            lambda: handle.read(
                1024 * 1024
            ),
            b"",
        ):
            result.update(chunk)

    return result.hexdigest()


# ============================================================
# 2. DISCOVER CANDIDATE AST SOURCE TABLES
# ============================================================

def candidates(root):

    items = []

    for path in sorted(
        root.rglob("*.csv")
    ):

        fields = header(path)

        if (
            set(KEY).issubset(fields)
            and set(FIELDS).issubset(fields)
        ):

            items.append({
                "file": str(
                    path.relative_to(root)
                ),
                "columns": fields,
                "time_columns": [
                    column
                    for column in TIMES
                    if column in fields
                ],
                "has_result_flag": (
                    "ast_observed" in fields
                ),
                "has_result_interpretation": (
                    "susceptibility" in fields
                ),
            })

    return items


# ============================================================
# 3. VALIDATE ELIGIBLE OPPORTUNITY POPULATION
# ============================================================

def index_audit(path):

    required = {
        "source_site",
        *KEY,
        "antibiotic",
        "is_eligible",
        "ast_observed",
        "order_time_jittered",
    }

    counts = Counter()

    episodes = {
        site: set()
        for site in SITES
    }

    drugs = set()

    with path.open(
        encoding="utf-8-sig",
        newline="",
    ) as handle:

        reader = csv.DictReader(handle)

        missing = required - set(
            reader.fieldnames or []
        )

        if missing:
            raise ValueError(
                "Missing opportunity columns: "
                f"{sorted(missing)}"
            )

        for line, row in enumerate(
            reader,
            2,
        ):

            site = row[
                "source_site"
            ].strip()

            if site not in SITES:
                raise ValueError(
                    f"Unexpected site at line {line}: "
                    f"{site!r}"
                )

            key = tuple(
                (row[column] or "").strip()
                for column in KEY
            )

            if any(
                clean(value) in NULL
                for value in key
            ):
                raise ValueError(
                    f"Missing episode key at line {line}"
                )

            eligible = row[
                "is_eligible"
            ].strip()

            observed = row[
                "ast_observed"
            ].strip()

            if (
                eligible != "1"
                or observed not in ("0", "1")
            ):
                raise ValueError(
                    f"Invalid eligibility/observation "
                    f"flag at line {line}"
                )

            drug = clean(
                row["antibiotic"]
            )

            if drug in NULL:
                raise ValueError(
                    f"Blank antibiotic at line {line}"
                )

            counts[
                "opportunities"
            ] += 1

            counts[
                "observed_ast"
            ] += observed == "1"

            drugs.add(drug)

            episodes[site].add(key)

    return {
        "opportunities": counts[
            "opportunities"
        ],
        "observed_ast": counts[
            "observed_ast"
        ],
        "antibiotics": len(drugs),
        "site_episodes": {
            site: len(episodes[site])
            for site in SITES
        },
    }


# ============================================================
# 4. AUDIT RAW SUSCEPTIBILITY CODING
# ============================================================

def audit_source(
    path,
    limit=0,
):
    """
    Descriptive audit of source ROWS.

    Not an episode-level susceptibility analysis.

    No resistance endpoint is inferred.
    """

    fields = header(path)

    if not set(
        KEY + FIELDS
    ).issubset(fields):

        raise ValueError(
            f"AST source schema incomplete: {path}"
        )

    labels = Counter()
    drug_labels = Counter()
    organism_labels = Counter()
    blanks = Counter()

    unusual_examples = []
    scanned = 0

    with path.open(
        encoding="utf-8-sig",
        newline="",
    ) as handle:

        reader = csv.DictReader(handle)

        for line, row in enumerate(
            reader,
            2,
        ):

            if (
                None in row
                or any(
                    value is None
                    for value in row.values()
                )
            ):
                raise ValueError(
                    f"Malformed CSV row: "
                    f"{path}:{line}"
                )

            scanned += 1

            drug = clean(
                row["antibiotic"]
            )

            organism = clean(
                row["organism"]
            )

            susceptibility = clean(
                row["susceptibility"]
            )

            label = (
                susceptibility
                or "<blank>"
            )

            labels[label] += 1

            drug_labels[
                (
                    drug or "<blank>",
                    label,
                )
            ] += 1

            organism_labels[
                organism or "<blank>"
            ] += 1

            for name, value in (
                ("organism", organism),
                ("antibiotic", drug),
                ("susceptibility", susceptibility),
            ):

                if value in NULL:
                    blanks[name] += 1

            recognised = {
                "s",
                "i",
                "r",
                "susceptible",
                "intermediate",
                "resistant",
                "",
            }

            if (
                susceptibility not in recognised
                and len(unusual_examples) < 5
            ):

                unusual_examples.append({
                    "line": line,
                    "organism": organism,
                    "antibiotic": drug,
                    "susceptibility": susceptibility,
                })

            if limit and scanned >= limit:
                break

    return {
        "source_file": str(path),
        "source_sha256": hashfile(path),
        "rows_scanned": scanned,
        "partial_scan": bool(
            limit and scanned >= limit
        ),
        "susceptibility_labels": dict(labels),
        "blank_field_rows": dict(blanks),
        "organism_top_15": (
            organism_labels.most_common(15)
        ),
        "drug_label_top_40": [
            {
                "antibiotic": key[0],
                "label": key[1],
                "rows": count,
            }
            for key, count in (
                drug_labels.most_common(40)
            )
        ],
        "unusual_label_examples": unusual_examples,
        "note": (
            "These are source-row labels. "
            "They have not been joined to unique "
            "eligible episode-antibiotic opportunities."
        ),
    }


# ============================================================
# 5. COMPLETE SCHEMA AND CODING AUDIT
# ============================================================

def run(
    roots,
    opportunities,
    out,
    sample_limit,
    strict,
):

    population = index_audit(
        opportunities
    )

    if strict:

        expected = {
            "opportunities": 4850020,
            "observed_ast": 2475967,
            "antibiotics": 42,
            "site_episodes": EXPECTED,
        }

        if population != expected:
            raise ValueError(
                "Eligible population contract mismatch: "
                f"{population} != {expected}"
            )

    site_reports = {}

    for site, root in roots.items():

        matches = candidates(
            root
        )

        source_reports = []

        # Never select arbitrarily between competing sources.
        if len(matches) == 1:

            source = (
                root / matches[0]["file"]
            )

            source_reports.append(
                audit_source(
                    source,
                    sample_limit,
                )
            )

        site_reports[site] = {
            "candidate_sources": matches,
            "audited_sources": source_reports,
            "requires_review": (
                len(matches) != 1
            ),
        }

        print(
            f"{site}: "
            f"{len(matches)} eligible AST-source candidate(s)"
        )

        for item in matches:

            print(
                " ",
                item["file"],
                "[time=",
                item["time_columns"],
                "]",
            )

        for report in source_reports:

            print(
                f"  SOURCE ROWS: "
                f"{report['rows_scanned']:,}; "
                f"labels="
                f"{report['susceptibility_labels']}"
            )

    report = {
        "stage": "5C.3A",
        "status": (
            "schema_and_raw_coding_audit_only"
        ),
        "opportunity_population": population,
        "opportunity_source_sha256": (
            hashfile(opportunities)
        ),
        "site_reports": site_reports,
        "critical_unresolved": [
            (
                "Confirm the source of truth for "
                "observed AST result rows."
            ),
            (
                "Validate the episode-antibiotic "
                "join and timestamp conventions."
            ),
            (
                "Inspect all susceptibility labels, "
                "including non-interpretable values."
            ),
            (
                "Select the binary resistance endpoint: "
                "R versus non-R, or R+I versus S."
            ),
            (
                "Define how duplicate and conflicting "
                "culture-drug results will be handled."
            ),
            (
                "Verify that every R_k=1 corresponds "
                "to a valid observed result."
            ),
            (
                "Never infer Y_k from R_k or classify "
                "missing AST results as susceptible."
            ),
        ],
    }

    out.mkdir(
        parents=True,
        exist_ok=True,
    )

    target = (
        out / "ast_outcome_schema_audit.json"
    )

    if target.exists():
        raise FileExistsError(
            f"Refusing to overwrite {target}"
        )

    with target.open(
        "x",
        encoding="utf-8",
    ) as handle:

        json.dump(
            report,
            handle,
            indent=2,
            ensure_ascii=False,
        )

        handle.write("\n")

    print(
        "\nSTAGE 5C.3A SCHEMA AUDIT WRITTEN:",
        target,
    )

    print(
        "NOT an observed-outcome construction "
        "or causal identification gate."
    )


# ============================================================
# 6. SYNTHETIC SELF-TESTS
# ============================================================

def self_test():

    with tempfile.TemporaryDirectory() as directory:

        root = Path(
            directory
        )

        source = (
            root / "microbiology_cultures_cohort.csv"
        )

        source.write_text(
            (
                "anon_id,pat_enc_csn_id_coded,"
                "order_proc_id_coded,"
                "order_time_jittered,"
                "organism,antibiotic,susceptibility\n"
                "p,e,c,2001-01-01 10:00:00,"
                "Escherichia coli,ceftriaxone,R\n"
                "p,e,c,2001-01-01 10:00:00,"
                "Escherichia coli,ampicillin,S\n"
                "p,e,d,2001-02-01 10:00:00,"
                "Escherichia coli,ciprofloxacin,Null\n"
            ),
            encoding="utf-8",
        )

        assert len(
            candidates(root)
        ) == 1

        source_audit = audit_source(
            source
        )

        assert source_audit[
            "susceptibility_labels"
        ] == {
            "r": 1,
            "s": 1,
            "null": 1,
        }

        assert source_audit[
            "blank_field_rows"
        ]["susceptibility"] == 1

        opportunity = (
            root / "opportunities.csv"
        )

        opportunity.write_text(
            (
                "source_site,anon_id,"
                "pat_enc_csn_id_coded,"
                "order_proc_id_coded,"
                "order_time_jittered,"
                "antibiotic,is_eligible,ast_observed\n"
                "stanford,p,e,c,2001-01-01 10:00:00,"
                "ceftriaxone,1,1\n"
                "stanford,p,e,c,2001-01-01 10:00:00,"
                "ampicillin,1,1\n"
                "stanford,p,e,d,2001-02-01 10:00:00,"
                "ciprofloxacin,1,0\n"
            ),
            encoding="utf-8",
        )

        population = index_audit(
            opportunity
        )

        assert population[
            "opportunities"
        ] == 3

        assert population[
            "observed_ast"
        ] == 2

        assert population[
            "site_episodes"
        ]["stanford"] == 2

        assert clean(
            " Escherichia   coli "
        ) == "escherichia coli"

    print(
        "STAGE 5C.3A SELF-TESTS: PASSED"
    )


# ============================================================
# 7. COMMAND-LINE INTERFACE
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--self-test",
        action="store_true",
    )

    for site in SITES:

        parser.add_argument(
            f"--{site}",
            type=Path,
        )

    parser.add_argument(
        "--opportunities",
        type=Path,
        default=Path(
            "reports/audit/step02/"
            "eligible_opportunities.csv"
        ),
    )

    parser.add_argument(
        "--out",
        type=Path,
        default=Path(
            "reports/audit/step05c3a_v1"
        ),
    )

    parser.add_argument(
        "--sample-rows",
        type=int,
        default=0,
        help=(
            "0 scans every row; positive values "
            "produce partial source audits"
        ),
    )

    parser.add_argument(
        "--no-population-gate",
        action="store_true",
        help=(
            "Synthetic troubleshooting only; "
            "never use for production acceptance"
        ),
    )

    args = parser.parse_args()

    if args.self_test:
        self_test()
        return

    roots = {
        site: getattr(
            args,
            site,
        )
        for site in SITES
    }

    if any(
        root is None
        or not root.is_dir()
        for root in roots.values()
    ):
        parser.error(
            "Existing --stanford, --ecuh "
            "and --utsw roots required"
        )

    if args.sample_rows < 0:
        parser.error(
            "--sample-rows must be >= 0"
        )

    run(
        roots=roots,
        opportunities=args.opportunities,
        out=args.out,
        sample_limit=args.sample_rows,
        strict=not args.no_population_gate,
    )


if __name__ == "__main__":
    main()
