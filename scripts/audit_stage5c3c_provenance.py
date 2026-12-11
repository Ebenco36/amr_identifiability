
"""Stage 5C.3C: AST observation and outcome provenance discovery.

This is a source-lineage investigation, not an outcome builder.
It does not change R_k, infer Y_k, or resolve susceptibility conflicts.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import tempfile
from pathlib import Path


EXPECTED = {
    "stanford": (319, 1625),
    "ecuh": (117241, 354),
    "utsw": (62590, 190),
}

CODE_EXTENSIONS = {
    ".py", ".sql", ".r", ".ipynb",
    ".yaml", ".yml", ".toml",
}

DATA_EXTENSIONS = {
    ".csv", ".parquet", ".feather", ".arrow",
}

SIGNALS = (
    "ast_observed",
    "observed_culture",
    "culture_drug",
    "susceptibility",
    "is_eligible",
    "testing_matrix",
)

KEY = {
    "anon_id",
    "pat_enc_csn_id_coded",
    "order_proc_id_coded",
}

MAX_CODE_HITS = 200


def csv_header(path):
    with path.open(
        "r", encoding="utf-8-sig", newline=""
    ) as handle:
        result = next(csv.reader(handle), [])

    if len(result) != len(set(result)):
        raise ValueError(
            f"Duplicate CSV headers: {path}"
        )

    return result


def sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def extract_summaries(diagnostic):
    """Read supported diagnostic summary layouts."""

    for field in ("summary", "summaries"):
        value = diagnostic.get(field)

        if isinstance(value, list):
            return [
                row for row in value
                if isinstance(row, dict)
            ]

    return []


def diagnose_counts(rows):
    """Reconcile reported opportunity-level discrepancies."""

    result = {}

    for site in EXPECTED:
        matches = [
            row for row in rows
            if row.get("site") == site
            and str(row.get("observed")) == "1"
        ]

        if len(matches) != 1:
            continue

        row = matches[0]

        unmatched = int(row["no_source_rows"])
        conflicts = int(row["conflicting_s_r"])

        result[site] = {
            "observed_opportunities": int(
                row["opportunities"]
            ),
            "unmatched_observed": unmatched,
            "s_r_conflicts": conflicts,
            "matches_previous_diagnostic": (
                (unmatched, conflicts) == EXPECTED[site]
            ),
        }

    return result


def inventory_data(roots, max_files):
    """Identify candidate data sources without reading all their rows."""

    output = []
    inspected = 0

    for root in roots:
        if not root.is_dir():
            raise FileNotFoundError(root)

        for path in sorted(root.rglob("*")):
            if (
                not path.is_file()
                or path.suffix.lower() not in DATA_EXTENSIONS
            ):
                continue

            inspected += 1

            if inspected > max_files:
                raise RuntimeError(
                    "Data inventory exceeded --max-files. "
                    "Narrow the data-root directories."
                )

            columns = []

            if path.suffix.lower() == ".csv":
                columns = csv_header(path)

            names = {
                value.casefold()
                for value in columns
            }

            filename = path.name.casefold()

            signals = sorted({
                signal
                for signal in SIGNALS
                if (
                    signal in filename
                    or any(
                        signal in name
                        for name in names
                    )
                )
            })

            relevant_key_schema = (
                KEY.issubset(names)
                and "antibiotic" in names
            )

            if not signals and not relevant_key_schema:
                continue

            output.append({
                "path": str(path),
                "bytes": path.stat().st_size,
                "format": path.suffix.lower(),
                "columns": columns,
                "signals": signals,
                "episode_keys_present": (
                    KEY.issubset(names)
                    if columns else None
                ),
                "has_antibiotic": (
                    "antibiotic" in names
                    if columns else None
                ),
                "has_susceptibility": (
                    "susceptibility" in names
                    if columns else None
                ),
                "schema_inspected": (
                    path.suffix.lower() == ".csv"
                ),
            })

    return output


def scan_code(roots, max_files):
    """Locate likely pipeline transformations for manual verification."""

    hits = []
    inspected = 0

    ignored = {
        ".git",
        ".venv",
        "node_modules",
        "__pycache__",
    }

    for root in roots:
        if not root.is_dir():
            raise FileNotFoundError(root)

        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue

            if path.suffix.lower() not in CODE_EXTENSIONS:
                continue

            if any(
                part in ignored
                for part in path.parts
            ):
                continue

            inspected += 1

            if inspected > max_files:
                raise RuntimeError(
                    "Code inventory exceeded --max-files. "
                    "Narrow the code-root directories."
                )

            if path.stat().st_size > 3_000_000:
                continue

            try:
                lines = path.read_text(
                    encoding="utf-8"
                ).splitlines()
            except (UnicodeError, OSError):
                continue

            for index, line in enumerate(lines):
                if not any(
                    signal in line.casefold()
                    for signal in SIGNALS
                ):
                    continue

                hits.append({
                    "path": str(path),
                    "line": index + 1,
                    "text": line.strip()[:300],
                    "context_before": (
                        lines[index - 1].strip()[:300]
                        if index else ""
                    ),
                    "context_after": (
                        lines[index + 1].strip()[:300]
                        if index + 1 < len(lines)
                        else ""
                    ),
                })

                if len(hits) >= MAX_CODE_HITS:
                    return hits

    return hits


def run(args):
    source = json.loads(
        args.diagnostic.read_text(
            encoding="utf-8"
        )
    )

    summaries = extract_summaries(source)
    parsed_counts = diagnose_counts(summaries)

    candidates = inventory_data(
        args.data_root,
        args.max_files,
    )

    code_hits = scan_code(
        args.code_root,
        args.max_files,
    )

    report = {
        "stage": "5C.3C",
        "status": (
            "provenance_discovery_only_not_reconciled"
        ),
        "diagnostic_file": str(args.diagnostic),
        "diagnostic_sha256": sha256(args.diagnostic),
        "diagnostic_top_level_keys": sorted(source),
        "parsed_diagnostic_counts": parsed_counts,
        "previously_reported_discrepancies": {
            site: {
                "unmatched_observed": values[0],
                "s_r_conflicts": values[1],
            }
            for site, values in EXPECTED.items()
        },
        "candidate_data_files": candidates,
        "pipeline_code_hits": code_hits,
        "unresolved": [
            (
                "Exact transformation defining ast_observed "
                "and its source-table lineage"
            ),
            (
                "Gold or harmonised outcomes corresponding "
                "to unmatched observed opportunities"
            ),
            (
                "Antibiotic naming, episode-drug joins "
                "and duplicate-isolate reconciliation"
            ),
            (
                "Intermediate and inconclusive AST labels"
            ),
            (
                "Distinction between recorded AST "
                "availability and interpretable binary "
                "resistance availability"
            ),
        ],
    }

    args.out.mkdir(
        parents=True,
        exist_ok=True,
    )

    target = (
        args.out / "ast_provenance_inventory.json"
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

    print("\nSTAGE 5C.3C PROVENANCE DISCOVERY")

    print(
        "Diagnostic keys:",
        report["diagnostic_top_level_keys"],
    )

    print(
        "Parsed site summaries:",
        len(parsed_counts),
        "of 3",
    )

    print(
        "Candidate data files:",
        len(candidates),
    )

    print(
        "Pipeline code references:",
        len(code_hits),
    )

    for site, counts in parsed_counts.items():
        print(site, counts)

    print("\nREPORT:", target)
    print("STATUS: DISCOVERY ONLY — NOT RECONCILED")


def self_test():
    sample = [{
        "site": "stanford",
        "observed": 1,
        "opportunities": 871638,
        "no_source_rows": 319,
        "conflicting_s_r": 1625,
    }]

    counts = diagnose_counts(sample)

    assert counts["stanford"][
        "matches_previous_diagnostic"
    ]

    assert not extract_summaries({
        "unknown_schema": []
    })

    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)

        data = root / "example.csv"
        data.write_text(
            "anon_id,pat_enc_csn_id_coded,"
            "order_proc_id_coded,antibiotic,susceptibility\n"
            "a,b,c,ceftriaxone,resistant\n",
            encoding="utf-8",
        )

        items = inventory_data([root], 10)

        assert len(items) == 1
        assert items[0]["episode_keys_present"]
        assert items[0]["has_susceptibility"]

        code = root / "example.py"
        code.write_text(
            "ast_observed = some_expression\n",
            encoding="utf-8",
        )

        matches = scan_code([root], 10)

        assert len(matches) == 1
        assert matches[0]["line"] == 1

    print(
        "STAGE 5C.3C SELF-TESTS: PASSED"
    )


def main():
    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--self-test",
        action="store_true",
    )

    parser.add_argument(
        "--diagnostic",
        type=Path,
    )

    parser.add_argument(
        "--code-root",
        type=Path,
        action="append",
    )

    parser.add_argument(
        "--data-root",
        type=Path,
        action="append",
    )

    parser.add_argument(
        "--out",
        type=Path,
    )

    parser.add_argument(
        "--max-files",
        type=int,
        default=20000,
    )

    args = parser.parse_args()

    if args.self_test:
        self_test()
        return

    if not all([
        args.diagnostic,
        args.code_root,
        args.data_root,
        args.out,
    ]):
        parser.error(
            "--diagnostic, --code-root, "
            "--data-root and --out are required"
        )

    if args.max_files <= 0:
        parser.error(
            "--max-files must be positive"
        )

    run(args)


if __name__ == "__main__":
    main()
