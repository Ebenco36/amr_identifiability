
"""Stage 5C.1: fail-closed one-to-one clinical cohort integration.

This integrates audited episode-level feature tables only. It does not
identify causal effects or approve included features as predictors.
Keep pseudonymised patient data in the restricted project workspace.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import tempfile

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


KEY = (
    "source_site",
    "anon_id",
    "pat_enc_csn_id_coded",
    "order_proc_id_coded",
)

TIME = "order_time_jittered"

SITES = {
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

SOURCES = {
    "baseline": "baseline_clinical_features.csv",
    "history": "clinical_history_features.csv",
    "comorbidity": "comorbidity_history_features.csv",
    "nursing": "nursing_history_features.csv",
    "resistance_audit": (
        "historical_resistance_audit_features.csv"
    ),
}


# ============================================================
# 1. HELPERS
# ============================================================

def parse_time(value):
    """Preserve timezone-aware versus naive status."""

    if str(value).strip().lower() in NULL:
        raise ValueError("Missing episode timestamp")

    dt = datetime.fromisoformat(
        str(value).strip().replace("Z", "+00:00")
    )

    if dt.tzinfo is None:
        return "naive", dt.isoformat()

    return (
        "aware",
        dt.astimezone(timezone.utc).isoformat(),
    )


def checksum(path):
    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for chunk in iter(
            lambda: stream.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


# ============================================================
# 2. LOAD AND VALIDATE AN EPISODE TABLE
# ============================================================

def load_table(path, role):

    if not path.is_file():
        raise FileNotFoundError(path)

    rows = {}
    counts = Counter()

    with path.open(
        encoding="utf-8-sig",
        newline="",
    ) as handle:

        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []

        if len(fields) != len(set(fields)):
            raise ValueError(
                f"{role}: duplicate column names"
            )

        required = set(KEY)

        if role in (
            "baseline",
            "history",
            "nursing",
            "resistance_audit",
        ):
            required.add(TIME)

        missing = required - set(fields)

        if missing:
            raise ValueError(
                f"{role}: missing columns {sorted(missing)}"
            )

        for line, row in enumerate(reader, 2):

            if (
                None in row
                or any(value is None for value in row.values())
            ):
                raise ValueError(
                    f"{role}: malformed CSV row {line}"
                )

            key = tuple(
                row[column].strip()
                for column in KEY
            )

            if (
                key[0] not in SITES
                or any(value.lower() in NULL for value in key)
            ):
                raise ValueError(
                    f"{role}: invalid episode key on line {line}"
                )

            if key in rows:
                raise ValueError(
                    f"{role}: duplicate episode key on line {line}"
                )

            if TIME in fields:
                parse_time(row[TIME])

            rows[key] = row
            counts[key[0]] += 1

    return rows, fields, dict(counts)


# ============================================================
# 3. INTEGRATE THE FIVE FEATURE TABLES
# ============================================================

def integrate(
    paths,
    out,
    expected_sites=None,
    verify_utsw=True,
):

    expected_sites = (
        expected_sites
        if expected_sites is not None
        else SITES
    )

    tables = {}
    columns = {}
    reports = {}

    # --------------------------------------------------------
    # Validate every input independently.
    # --------------------------------------------------------

    for role, path in paths.items():

        table, fields, counts = load_table(
            path,
            role,
        )

        if counts != expected_sites:
            raise ValueError(
                f"{role}: population mismatch: "
                f"{counts} != {expected_sites}"
            )

        tables[role] = table
        columns[role] = fields

        reports[role] = {
            "path": str(path),
            "sha256": checksum(path),
            "episodes": len(table),
            "sites": counts,
        }

        print(
            f"{role}: {len(table):,} unique eligible episodes",
            flush=True,
        )

    # --------------------------------------------------------
    # Require identical episode-key sets.
    # --------------------------------------------------------

    base = tables["baseline"]
    base_keys = set(base)

    for role, table in tables.items():

        if set(table) != base_keys:

            missing = base_keys - set(table)
            extra = set(table) - base_keys

            raise ValueError(
                f"{role}: nonmatching episode keys; "
                f"missing={len(missing)}, "
                f"extra={len(extra)}; "
                f"example_missing={next(iter(missing), None)}, "
                f"example_extra={next(iter(extra), None)}"
            )

    # --------------------------------------------------------
    # Verify index timestamps where available.
    # --------------------------------------------------------

    for role, table in tables.items():

        if role == "baseline" or TIME not in columns[role]:
            continue

        for key, row in table.items():

            if (
                parse_time(row[TIME])
                != parse_time(base[key][TIME])
            ):
                raise ValueError(
                    f"{role}: index-time mismatch "
                    f"for episode {key}"
                )

    # --------------------------------------------------------
    # Reconcile the outstanding UTSW comorbidity issue.
    # --------------------------------------------------------

    if verify_utsw:

        com = tables["comorbidity"]

        required = {
            "comorbidity_unknown_start_present",
            "comorbidity_prior_ever",
        }

        missing = required - set(
            columns["comorbidity"]
        )

        if missing:
            raise ValueError(
                "Comorbidity decomposition columns missing: "
                f"{missing}"
            )

        unknown = 0
        both = 0
        unknown_only = 0

        for key, row in com.items():

            if key[0] != "utsw":
                continue

            u = row[
                "comorbidity_unknown_start_present"
            ].strip()

            p = row[
                "comorbidity_prior_ever"
            ].strip()

            if u not in ("0", "1") or p not in ("0", "1"):
                raise ValueError(
                    f"UTSW: invalid binary comorbidity "
                    f"flags for {key}"
                )

            if u == "1":

                unknown += 1
                both += int(p == "1")
                unknown_only += int(p == "0")

        actual = (
            unknown,
            both,
            unknown_only,
        )

        expected = (
            14891,
            13973,
            918,
        )

        if actual != expected:
            raise ValueError(
                "UTSW unknown-start decomposition differs: "
                f"{actual} vs {expected}"
            )

        print(
            f"UTSW comorbidity decomposition: "
            f"{actual} — PASSED",
            flush=True,
        )

    # --------------------------------------------------------
    # Establish output schema and column provenance.
    # --------------------------------------------------------

    output_cols = list(
        columns["baseline"]
    )

    ownership = {
        column: "baseline"
        for column in output_cols
    }

    for role in (
        "history",
        "comorbidity",
        "nursing",
        "resistance_audit",
    ):

        for column in columns[role]:

            if column in KEY or column == TIME:
                continue

            if column in ownership:
                raise ValueError(
                    f"Column collision: {column} "
                    f"({ownership[column]}, {role})"
                )

            ownership[column] = role
            output_cols.append(column)

    # --------------------------------------------------------
    # Prepare output without overwriting prior results.
    # --------------------------------------------------------

    out.mkdir(
        parents=True,
        exist_ok=True,
    )

    result = (
        out / "integrated_clinical_cohort.csv"
    )

    report_path = (
        out / "integration_audit.json"
    )

    if result.exists() or report_path.exists():
        raise FileExistsError(
            "Output already exists: "
            "choose a new --out directory"
        )

    temporary_path = None

    try:

        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            newline="",
            dir=out,
            prefix=".stage5c1_",
            suffix=".csv",
            delete=False,
        ) as handle:

            temporary_path = Path(
                handle.name
            )

            writer = csv.DictWriter(
                handle,
                fieldnames=output_cols,
            )

            writer.writeheader()

            for key, base_row in base.items():

                merged = dict(
                    base_row
                )

                for role in (
                    "history",
                    "comorbidity",
                    "nursing",
                    "resistance_audit",
                ):

                    merged.update({
                        column: value
                        for column, value
                        in tables[role][key].items()
                        if (
                            column not in KEY
                            and column != TIME
                        )
                    })

                writer.writerow(
                    merged
                )

        # ----------------------------------------------------
        # Create reproducible integration audit.
        # ----------------------------------------------------

        audit = {
            "stage": "5C.1",
            "status": (
                "integrated_pending_causal_review"
            ),
            "episodes": len(base),
            "site_episodes": expected_sites,
            "columns": output_cols,
            "column_origin": ownership,
            "source_inputs": reports,
            "comorbidity_utsw_decomposition_validated": (
                verify_utsw
            ),
            "restricted_feature_groups": [
                "nursing",
                "resistance_audit",
            ],
            "limitations": [
                (
                    "One row per culture episode, "
                    "not per antibiotic opportunity."
                ),
                (
                    "A recorded history flag does not "
                    "establish complete exposure ascertainment."
                ),
                (
                    "Same-day historical resistance and "
                    "restricted features are not "
                    "approved predictors."
                ),
                (
                    "The culture timestamp does not "
                    "establish laboratory decision-time "
                    "availability."
                ),
                (
                    "Integration does not establish "
                    "causal identifiability or "
                    "resistance prevalence recovery."
                ),
            ],
        }

        with report_path.open(
            "x",
            encoding="utf-8",
        ) as handle:

            json.dump(
                audit,
                handle,
                indent=2,
            )

            handle.write("\n")

        os.replace(
            temporary_path,
            result,
        )

        temporary_path = None

    finally:

        if temporary_path is not None:
            temporary_path.unlink(
                missing_ok=True
            )

    print(
        f"STAGE 5C.1 INTEGRATION PASSED: "
        f"{len(base):,} episodes"
    )

    print(
        f"DATA: {result}"
    )

    print(
        f"AUDIT: {report_path}"
    )


# ============================================================
# 4. SYNTHETIC SELF-TEST
# ============================================================

def self_test():

    with tempfile.TemporaryDirectory() as directory:

        root = Path(
            directory
        )

        paths = {
            role: root / filename
            for role, filename in SOURCES.items()
        }

        keys = [
            dict(zip(
                KEY,
                ("stanford", "p1", "e1", "c1"),
            )),
            dict(zip(
                KEY,
                ("ecuh", "p2", "e2", "c2"),
            )),
        ]

        for role, path in paths.items():

            extra = {
                "baseline": ["age_category"],
                "history": ["med_prior"],
                "comorbidity": [
                    "comorbidity_prior_ever"
                ],
                "nursing": ["nursing_prior"],
                "resistance_audit": [
                    "historical_resistance_prior"
                ],
            }[role]

            fields = (
                list(KEY)
                + (
                    [TIME]
                    if role != "comorbidity"
                    else []
                )
                + extra
            )

            with path.open(
                "w",
                encoding="utf-8",
                newline="",
            ) as handle:

                writer = csv.DictWriter(
                    handle,
                    fieldnames=fields,
                )

                writer.writeheader()

                for key in keys:

                    writer.writerow({
                        **key,
                        **(
                            {TIME: "2020-01-01 09:00:00"}
                            if TIME in fields
                            else {}
                        ),
                        extra[0]: "1",
                    })

        integrate(
            paths,
            root / "ok",
            {
                "stanford": 1,
                "ecuh": 1,
            },
            verify_utsw=False,
        )

        # Test duplicate rejection.
        with paths["history"].open(
            "a",
            encoding="utf-8",
        ) as handle:

            handle.write(
                "stanford,p1,e1,c1,"
                "2020-01-01 09:00:00,1\n"
            )

        try:

            integrate(
                paths,
                root / "duplicate",
                {
                    "stanford": 1,
                    "ecuh": 1,
                },
                verify_utsw=False,
            )

        except ValueError as exc:

            assert (
                "duplicate episode"
                in str(exc)
            )

        else:

            raise AssertionError(
                "Duplicate rows were accepted"
            )

    print(
        "STAGE 5C.1 SELF-TESTS: PASSED"
    )


# ============================================================
# 5. COMMAND-LINE INTERFACE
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
        "--baseline",
        type=Path,
        default=Path(
            "reports/audit/step05b1_v2/"
            "baseline_clinical_features.csv"
        ),
    )

    parser.add_argument(
        "--history",
        type=Path,
        default=Path(
            "reports/audit/step05b2/"
            "clinical_history_features.csv"
        ),
    )

    parser.add_argument(
        "--comorbidity",
        type=Path,
        default=Path(
            "reports/audit/step05b3_v1/"
            "comorbidity_history_features.csv"
        ),
    )

    parser.add_argument(
        "--nursing",
        type=Path,
        default=Path(
            "reports/audit/step05b4_v1/"
            "nursing_history_features.csv"
        ),
    )

    parser.add_argument(
        "--resistance-audit",
        type=Path,
        default=Path(
            "reports/audit/step05b5_v1/"
            "historical_resistance_audit_features.csv"
        ),
    )

    parser.add_argument(
        "--out",
        type=Path,
        default=Path(
            "reports/audit/step05c1_v1"
        ),
    )

    args = parser.parse_args()

    if args.self_test:

        self_test()

    else:

        integrate(
            {
                "baseline": args.baseline,
                "history": args.history,
                "comorbidity": args.comorbidity,
                "nursing": args.nursing,
                "resistance_audit": (
                    args.resistance_audit
                ),
            },
            args.out,
        )


if __name__ == "__main__":
    main()
