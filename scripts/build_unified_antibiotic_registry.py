
#!/usr/bin/env python3
"""Build an auditable, cross-site antibiotic identity registry."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path("../amr_cascade_platform/data/raw")
OUT = Path("config/antibiotic_registry_v1")

SOURCES = {
    "stanford": ROOT / "armd/microbiology_cultures_cohort.csv",
    "ecuh": ROOT / "armd_ecuh/00_microbiology_cultures_cohort.csv",
    "utsw": ROOT / "armd_utsw/microbiology_cultures_cohort.csv",
}

GOLD = Path("reports/audit/step02/eligible_opportunities.csv")

# Explicit aliases. These represent drug-name equivalence,
# not independently verified equivalence of AST methods.
ALIASES = {
    "trimeth-sulfamethoxazole": "trimethoprim/sulfamethoxazole",
    "trimeth/sulf": "trimethoprim/sulfamethoxazole",
    "amp/sulbactam": "ampicillin/sulbactam",
    "pip/tazobactam": "piperacillin/tazobactam",
    "amox/clavulanate": "amoxicillin/clavulanic acid",
    "augmentin": "amoxicillin/clavulanic acid",
    "ticarcillin-clavulanic acid": "ticarcillin/clavulanic acid",
    "ticarcil/clavulanate": "ticarcillin/clavulanic acid",
    "ticacarcillin/clavulanic acid": "ticarcillin/clavulanic acid",
}

# Candidate identities that must not enter a validated
# susceptibility aggregation without further review.
REVIEW = {
    "tobramycin rm": (
        "tobramycin",
        "Unverified RM suffix; inspect assay metadata",
    ),
    "amoxicillin/k clavulanate aug": (
        "amoxicillin/clavulanic acid",
        "Verify original builder and assay identity",
    ),
}

def norm(value: str) -> str:
    return re.sub(
        r"\s+",
        " ",
        (value or "").strip().casefold(),
    )

def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def read_counts(path: Path, site: str | None = None):
    counts = Counter()

    with path.open(
        newline="",
        encoding="utf-8-sig",
    ) as f:
        reader = csv.DictReader(f)
        columns = set(reader.fieldnames or [])

        required = {"antibiotic"}
        if site is not None:
            required.add("source_site")

        if not required <= columns:
            raise ValueError(
                f"{path}: missing {sorted(required-columns)}"
            )

        for row in reader:
            if site is not None and norm(row["source_site"]) != site:
                continue
            label = norm(row["antibiotic"])
            if label:
                counts[label] += 1

    return counts

def write_csv(path, fields, rows):
    with path.open("x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

def main():
    if not GOLD.is_file():
        raise FileNotFoundError(GOLD)

    gold = Counter()
    for site in SOURCES:
        gold.update(read_counts(GOLD, site))

    raw_counts = {}
    for site, path in SOURCES.items():
        if not path.is_file():
            raise FileNotFoundError(path)
        raw_counts[site] = read_counts(path)

    # Every gold identity is an accepted canonical label.
    # Source aliases may map to one of these identities.
    canonical_names = set(gold)

    if not set(ALIASES.values()) <= canonical_names:
        missing = set(ALIASES.values()) - canonical_names
        raise ValueError(
            f"Alias targets absent from gold: {sorted(missing)}"
        )

    rows = []
    unresolved = []

    all_labels = sorted(
        set().union(*(set(c) for c in raw_counts.values()))
    )

    for label in all_labels:
        if label in REVIEW:
            canonical, explanation = REVIEW[label]
            status = "REVIEW"
            merge_for_ast = "0"

        elif label in ALIASES:
            canonical = ALIASES[label]
            explanation = "Explicit drug identity alias"
            status = "ALIASED"
            merge_for_ast = "1"

        elif label in canonical_names:
            canonical = label
            explanation = "Exact canonical gold identity"
            status = "EXACT"
            merge_for_ast = "1"

        else:
            canonical = ""
            explanation = "No validated canonical identity"
            status = "UNRESOLVED"
            merge_for_ast = "0"

        row = {
            "raw_antibiotic": label,
            "canonical_antibiotic": canonical,
            "status": status,
            "merge_for_ast": merge_for_ast,
            "stanford_rows": raw_counts["stanford"][label],
            "ecuh_rows": raw_counts["ecuh"][label],
            "utsw_rows": raw_counts["utsw"][label],
            "review_note": explanation,
        }

        rows.append(row)

        if status in {"REVIEW", "UNRESOLVED"}:
            unresolved.append(row)

    fields = [
        "raw_antibiotic",
        "canonical_antibiotic",
        "status",
        "merge_for_ast",
        "stanford_rows",
        "ecuh_rows",
        "utsw_rows",
        "review_note",
    ]

    OUT.mkdir(parents=True, exist_ok=True)

    write_csv(
        OUT / "antibiotic_registry.csv",
        fields,
        rows,
    )
    write_csv(
        OUT / "review_required.csv",
        fields,
        unresolved,
    )

    # Export only approved aliases in the format consumed
    # by the existing Stage 7A.1 reconciliation script.
    approved = [
        {
            "raw_antibiotic": label,
            "canonical_antibiotic": target,
        }
        for label, target in sorted(ALIASES.items())
    ]

    write_csv(
        OUT / "approved_aliases.csv",
        ["raw_antibiotic", "canonical_antibiotic"],
        approved,
    )

    report = {
        "stage": "unified_antibiotic_registry_v1",
        "raw_source_hashes": {
            site: digest(path)
            for site, path in SOURCES.items()
        },
        "gold_sha256": digest(GOLD),
        "distinct_raw_labels": len(all_labels),
        "distinct_gold_canonical_labels": len(canonical_names),
        "status_counts": dict(
            Counter(row["status"] for row in rows)
        ),
        "unresolved_labels": [
            row["raw_antibiotic"]
            for row in unresolved
        ],
        "limitation": (
            "Identity harmonisation is not proof that "
            "assays and susceptibility interpretations "
            "are interchangeable."
        ),
    }

    with (OUT / "registry_audit.json").open(
        "x",
        encoding="utf-8",
    ) as f:
        json.dump(report, f, indent=2)
        f.write("\n")

    print("UNIFIED ANTIBIOTIC REGISTRY: CREATED")
    print("Distinct raw labels:", len(all_labels))
    print("Canonical gold labels:", len(canonical_names))
    print("Status counts:", report["status_counts"])
    print("Review required:", len(unresolved))
    print("OUTPUT:", OUT)

if __name__ == "__main__":
    main()
