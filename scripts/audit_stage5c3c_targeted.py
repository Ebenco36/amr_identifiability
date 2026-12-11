
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import tempfile

from collections import Counter, defaultdict
from pathlib import Path


# ============================================================
# 1. REFERENCE CONTRACT
# ============================================================

EXPECTED = {
    "stanford": (871638, 319, 1625),
    "ecuh": (997690, 117241, 354),
    "utsw": (606639, 62590, 190),
}

KEY = (
    "source_site",
    "anon_id",
    "pat_enc_csn_id_coded",
    "order_proc_id_coded",
    "antibiotic",
)

REQUIRED = set(KEY) | {
    "is_eligible",
    "ast_observed",
    "ast_interpretation",
    "ast_conflict",
    "raw_ast_rows",
    "noninterpretable_rows",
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
# 2. UTILITIES
# ============================================================

def norm(value):
    return " ".join(
        str(value).strip().casefold().split()
    )


def digest(path):
    result = hashlib.sha256()

    with path.open("rb") as handle:
        for block in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            result.update(block)

    return result.hexdigest()


# ============================================================
# 3. READ EXISTING JOIN DIAGNOSTIC
# ============================================================

def diagnostic_rows(document):
    """
    Support the actual Stage 5C.3B report structure.

    The primary field is by_site_and_observation.
    Earlier generic scripts incorrectly searched
    only for summary and summaries.
    """

    data = document.get(
        "by_site_and_observation",
        document.get(
            "summary",
            document.get("summaries"),
        ),
    )

    if isinstance(data, list):
        return data

    if isinstance(data, dict):
        rows = []

        for key, value in data.items():

            if isinstance(value, list):
                rows.extend(value)

            elif isinstance(value, dict):

                if "site" in value:
                    rows.append(value)

                else:
                    for observation, details in value.items():

                        if isinstance(details, dict):
                            rows.append({
                                "site": key,
                                "observed": observation,
                                **details,
                            })

        return rows

    return []


def recover_diagnostic(path):

    document = json.loads(
        path.read_text(encoding="utf-8")
    )

    rows = diagnostic_rows(document)

    results = {}

    for site, expected in EXPECTED.items():

        matches = [
            row
            for row in rows
            if (
                isinstance(row, dict)
                and row.get("site") == site
                and str(row.get("observed")) == "1"
            )
        ]

        if len(matches) != 1:
            raise ValueError(
                f"{site}: cannot uniquely parse observed=1 "
                "from the existing diagnostic. "
                f"Top-level keys: {list(document)}"
            )

        row = matches[0]

        actual = (
            int(row["opportunities"]),
            int(row["no_source_rows"]),
            int(row["conflicting_s_r"]),
        )

        if actual != expected:
            raise ValueError(
                f"{site}: existing diagnostic differs "
                f"from the previously reviewed counts: "
                f"{actual} != {expected}"
            )

        results[site] = {
            "observed_opportunities": actual[0],
            "unmatched_observed": actual[1],
            "conflicting_s_r": actual[2],
        }

    return results


# ============================================================
# 4. AUDIT EXISTING ELIGIBLE OPPORTUNITY METADATA
# ============================================================

def audit_opportunities(path, strict=True):

    groups = defaultdict(Counter)
    overall = Counter()
    anomalies = []

    with path.open(
        encoding="utf-8-sig",
        newline="",
    ) as handle:

        reader = csv.DictReader(handle)

        fields = reader.fieldnames or []

        if len(fields) != len(set(fields)):
            raise ValueError(
                "Duplicate CSV column names"
            )

        absent = REQUIRED - set(fields)

        if absent:
            raise ValueError(
                "Missing required opportunity fields: "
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
                    f"Malformed CSV row at line {line}"
                )

            site = row["source_site"].strip()
            observed = row["ast_observed"].strip()
            eligible = row["is_eligible"].strip()

            if (
                site not in EXPECTED
                or observed not in {"0", "1"}
                or eligible != "1"
            ):
                raise ValueError(
                    f"Invalid site or observation flags "
                    f"at line {line}"
                )

            if any(
                norm(row[column]) in NULL
                for column in KEY
            ):
                raise ValueError(
                    f"Missing key at line {line}"
                )

            try:
                raw_rows = int(
                    row["raw_ast_rows"]
                )

                noninterpretable = int(
                    row["noninterpretable_rows"]
                )

            except ValueError as exc:
                raise ValueError(
                    f"Non-integer AST row count "
                    f"at line {line}"
                ) from exc

            if (
                raw_rows < 0
                or noninterpretable < 0
                or noninterpretable > raw_rows
            ):
                raise ValueError(
                    f"Inconsistent AST row counts "
                    f"at line {line}"
                )

            interpretation = (
                norm(row["ast_interpretation"])
                or "<blank>"
            )

            conflict = (
                norm(row["ast_conflict"])
                or "<blank>"
            )

            counts = groups[
                (site, observed)
            ]

            counts["opportunities"] += 1

            counts[
                f"interpretation::{interpretation}"
            ] += 1

            counts[
                f"conflict::{conflict}"
            ] += 1

            counts["raw_rows_sum"] += raw_rows
            counts[
                "noninterpretable_rows_sum"
            ] += noninterpretable

            if raw_rows == 0:
                counts["zero_raw_rows"] += 1
            else:
                counts["positive_raw_rows"] += 1

            if noninterpretable > 0:
                counts[
                    "noninterpretable_present"
                ] += 1

            if conflict not in {
                "0",
                "false",
                "<blank>",
            }:
                counts["conflict_flagged"] += 1

            if observed == "1" and raw_rows == 0:
                counts[
                    "observed_zero_raw_rows"
                ] += 1

            if observed == "0" and raw_rows > 0:
                counts[
                    "unobserved_positive_raw_rows"
                ] += 1

            overall["opportunities"] += 1
            overall["observed"] += observed == "1"

            # Do not export pseudonymised identifiers
            # in diagnostic examples.
            unusual = (
                (observed == "1" and raw_rows == 0)
                or (
                    observed == "0"
                    and interpretation not in {
                        "<blank>",
                        "null",
                    }
                )
            )

            if unusual and len(anomalies) < 15:
                anomalies.append({
                    "line": line,
                    "site": site,
                    "observed": observed,
                    "antibiotic": row["antibiotic"],
                    "interpretation": interpretation,
                    "conflict": conflict,
                    "raw_ast_rows": raw_rows,
                    "noninterpretable_rows": (
                        noninterpretable
                    ),
                })

    if strict:

        actual = (
            overall["opportunities"],
            overall["observed"],
        )

        expected = (
            4850020,
            2475967,
        )

        if actual != expected:
            raise ValueError(
                "Opportunity population contract failed: "
                f"{actual} != {expected}"
            )

    return {
        "overall": dict(overall),
        "by_site_observation": [
            {
                "site": site,
                "observed": int(observed),
                **dict(counts),
            }
            for (site, observed), counts
            in sorted(groups.items())
        ],
        "anonymous_anomaly_examples": anomalies,
    }


# ============================================================
# 5. EXTRACT ORIGINAL PIPELINE LOGIC
# ============================================================

def code_excerpts(path):
    """
    Locate expressions that construct AST metadata.

    Also inspect the historical source-processing
    ranges identified by the provenance inventory.
    """

    lines = path.read_text(
        encoding="utf-8"
    ).splitlines()

    expression = re.compile(
        r"\bAS\s+ast_observed\b"
        r"|\bAS\s+ast_interpretation\b"
        r"|\bAS\s+ast_conflict\b"
        r"|\bAS\s+raw_ast_rows\b"
        r"|\bAS\s+noninterpretable_rows\b",
        re.IGNORECASE,
    )

    hits = [
        index
        for index, line in enumerate(lines)
        if expression.search(line)
    ]

    # Relevant sections from the earlier inventory.
    for start, end in (
        (720, 900),
        (1280, 1390),
    ):
        if start <= len(lines):
            hits.extend([
                max(start - 1, 0),
                min(end - 1, len(lines) - 1),
            ])

    windows = []

    for index in sorted(set(hits)):

        lower = max(
            0,
            index - 12,
        )

        upper = min(
            len(lines),
            index + 13,
        )

        if (
            not windows
            or lower > windows[-1][1]
        ):
            windows.append(
                [lower, upper]
            )

        else:
            windows[-1][1] = max(
                windows[-1][1],
                upper,
            )

    return [
        {
            "line_start": lower + 1,
            "line_end": upper,
            "text": "\n".join(
                f"{index + 1:5d} {lines[index]}"
                for index in range(lower, upper)
            ),
        }
        for lower, upper in windows
    ]


# ============================================================
# 6. COMPLETE TARGETED AUDIT
# ============================================================

def run(args):

    previous = recover_diagnostic(
        args.diagnostic
    )

    current = audit_opportunities(
        args.opportunities,
        strict=not args.no_population_gate,
    )

    excerpts = code_excerpts(
        args.builder
    )

    report = {
        "stage": "5C.3C-targeted",
        "status": (
            "investigation_not_outcome_reconciliation"
        ),
        "source_sha256": {
            "opportunities": digest(
                args.opportunities
            ),
            "diagnostic": digest(
                args.diagnostic
            ),
            "builder": digest(
                args.builder
            ),
        },
        "prior_join_diagnostic_observed": previous,
        "existing_opportunity_metadata_audit": current,
        "source_code_excerpts": excerpts,
        "limitations": [
            (
                "Existing AST metadata counts do not "
                "independently validate underlying outcomes."
            ),
            (
                "Unmatched source rows may reflect "
                "harmonisation or source selection."
            ),
            (
                "No result-availability indicators "
                "are changed."
            ),
            (
                "No binary resistance outcomes "
                "are constructed."
            ),
        ],
    }

    args.out.mkdir(
        parents=True,
        exist_ok=True,
    )

    target = (
        args.out / "targeted_ast_provenance.json"
    )

    with target.open(
        "x",
        encoding="utf-8",
    ) as handle:
        json.dump(
            report,
            handle,
            indent=2,
        )
        handle.write("\n")

    print("\nPREVIOUS JOIN DIAGNOSTIC")

    for site, values in previous.items():
        print(site, values)

    print("\nOPPORTUNITY METADATA SUMMARY")

    for row in current["by_site_observation"]:

        print(
            row["site"],
            f"observed={row['observed']}",
            f"n={row['opportunities']:,}",
            f"zero_raw={row.get('zero_raw_rows', 0):,}",
            f"positive_raw={row.get('positive_raw_rows', 0):,}",
            f"conflicts={row.get('conflict_flagged', 0):,}",
        )

        interpretations = {
            name.split("::", 1)[1]: value
            for name, value in row.items()
            if name.startswith("interpretation::")
        }

        print(
            "  interpretation:",
            interpretations,
        )

    print(
        "\nSOURCE CODE WINDOWS:",
        len(excerpts),
    )

    print("REPORT:", target)


# ============================================================
# 7. SYNTHETIC SELF-TESTS
# ============================================================

def self_test():

    with tempfile.TemporaryDirectory() as folder:

        root = Path(folder)

        diagnostic = (
            root / "diagnostic.json"
        )

        diagnostic.write_text(
            json.dumps({
                "by_site_and_observation": [
                    {
                        "site": site,
                        "observed": 1,
                        "opportunities": expected[0],
                        "no_source_rows": expected[1],
                        "conflicting_s_r": expected[2],
                    }
                    for site, expected in EXPECTED.items()
                ]
            }),
            encoding="utf-8",
        )

        assert len(
            recover_diagnostic(diagnostic)
        ) == 3

        opportunities = (
            root / "opportunities.csv"
        )

        opportunities.write_text(
            (
                "source_site,anon_id,"
                "pat_enc_csn_id_coded,"
                "order_proc_id_coded,"
                "antibiotic,is_eligible,ast_observed,"
                "ast_interpretation,ast_conflict,"
                "raw_ast_rows,noninterpretable_rows\n"
                "stanford,p,e,c,ampicillin,1,1,"
                "resistant,0,1,0\n"
                "stanford,p,e,c,ceftriaxone,1,0,"
                ",0,0,0\n"
            ),
            encoding="utf-8",
        )

        result = audit_opportunities(
            opportunities,
            strict=False,
        )

        assert result["overall"] == {
            "opportunities": 2,
            "observed": 1,
        }

        builder = root / "builder.py"

        builder.write_text(
            "SELECT\n"
            "CASE WHEN x THEN 1 ELSE 0 "
            "END AS ast_observed\n",
            encoding="utf-8",
        )

        assert code_excerpts(builder)

    print(
        "STAGE 5C.3C TARGETED SELF-TESTS: PASSED"
    )


# ============================================================
# 8. COMMAND-LINE INTERFACE
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--self-test",
        action="store_true",
    )

    parser.add_argument(
        "--opportunities",
        type=Path,
    )

    parser.add_argument(
        "--diagnostic",
        type=Path,
    )

    parser.add_argument(
        "--builder",
        type=Path,
    )

    parser.add_argument(
        "--out",
        type=Path,
    )

    parser.add_argument(
        "--no-population-gate",
        action="store_true",
        help="Synthetic troubleshooting only",
    )

    args = parser.parse_args()

    if args.self_test:
        self_test()
        return

    if not all([
        args.opportunities,
        args.diagnostic,
        args.builder,
        args.out,
    ]):
        parser.error(
            "Require --opportunities, --diagnostic, "
            "--builder and --out"
        )

    run(args)


if __name__ == "__main__":
    main()
