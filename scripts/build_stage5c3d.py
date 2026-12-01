
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sqlite3
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

KEY = (
    "source_site",
    "anon_id",
    "pat_enc_csn_id_coded",
    "order_proc_id_coded",
)

SITES = {
    "stanford": 61364,
    "ecuh": 56136,
    "utsw": 39294,
}

EXPECTED = {
    "stanford": {
        "s": 727172,
        "r": 120805,
        "i": 20924,
        "conflict": 2737,
        "observed": 871638,
    },
    "ecuh": {
        "s": 865320,
        "r": 106095,
        "i": 25637,
        "conflict": 638,
        "observed": 997690,
    },
    "utsw": {
        "s": 496704,
        "r": 91863,
        "i": 17651,
        "conflict": 421,
        "observed": 606639,
    },
}

EXPECTED_OPPORTUNITIES = 4850020
EXPECTED_SIR_OBSERVED = 2475967
EXPECTED_ANTIBIOTICS = 42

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

CLINICAL = (
    "age_category",
    "age_category_status",
    "gender_source_code",
    "gender_source_code_status",
    "care_setting",
    "care_setting_status",
    "adi_raw",
    "adi_raw_status",
    "med_prior_90",
    "med_prior_365",
    "organism_prior_90",
    "organism_prior_365",
    "procedure_prior_90",
    "procedure_prior_365",
    "comorbidity_prior_90",
    "comorbidity_prior_365",
    "comorbidity_unknown_start_present",
)

OP_FIELDS = (
    *KEY,
    "order_time_jittered",
    "antibiotic",
    "is_eligible",
    "ast_observed",
    "ast_interpretation",
    "ast_conflict",
    "raw_ast_rows",
    "noninterpretable_rows",
)


# ============================================================
# 1. COMMON HELPERS
# ============================================================

def normalise(value):
    return " ".join(
        str(value).strip().casefold().split()
    )


def canonical_timestamp(value):
    raw = str(value).strip()

    if normalise(raw) in NULL:
        raise ValueError("Missing culture timestamp")

    dt = datetime.fromisoformat(
        raw.replace("Z", "+00:00")
    )

    if dt.tzinfo is None:
        return "naive", dt.isoformat()

    return (
        "aware",
        dt.astimezone(timezone.utc).isoformat(),
    )


def sha256(path):
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def read_csv_checked(path, required):
    with path.open(
        encoding="utf-8-sig",
        newline="",
    ) as handle:
        reader = csv.DictReader(handle)
        columns = reader.fieldnames or []

        if len(columns) != len(set(columns)):
            raise ValueError(
                f"Duplicate CSV headers: {path}"
            )

        missing = set(required) - set(columns)

        if missing:
            raise ValueError(
                f"{path}: missing columns {sorted(missing)}"
            )

        for line, row in enumerate(reader, 2):
            if (
                None in row
                or any(v is None for v in row.values())
            ):
                raise ValueError(
                    f"{path}: malformed row {line}"
                )

            yield line, row


# ============================================================
# 2. STRICT OUTCOME CONTRACT
# ============================================================

def classify_outcome(row, line):
    observed = row["ast_observed"].strip()
    conflict = row["ast_conflict"].strip()
    interpretation = normalise(
        row["ast_interpretation"]
    )

    if observed not in ("0", "1"):
        raise ValueError(
            f"Line {line}: invalid AST observation flag"
        )

    if conflict not in ("0", "1"):
        raise ValueError(
            f"Line {line}: invalid AST conflict flag"
        )

    try:
        raw_rows = int(row["raw_ast_rows"])
        noninterpretable = int(
            row["noninterpretable_rows"]
        )
    except ValueError as exc:
        raise ValueError(
            f"Line {line}: invalid AST row counts"
        ) from exc

    if (
        raw_rows < 0
        or not 0 <= noninterpretable <= raw_rows
    ):
        raise ValueError(
            f"Line {line}: inconsistent AST row counts"
        )

    if observed == "0":
        if (
            interpretation not in NULL
            or conflict != "0"
        ):
            raise ValueError(
                f"Line {line}: unobserved AST has "
                "interpretation or conflict metadata"
            )

        return (
            "absent_sir", "0", "0", "",
            raw_rows, noninterpretable,
        )

    if raw_rows == 0:
        raise ValueError(
            f"Line {line}: observed AST has zero raw rows"
        )

    if interpretation not in {
        "s", "i", "r", "conflict"
    }:
        raise ValueError(
            f"Line {line}: unknown interpretation "
            f"{interpretation!r}"
        )

    if (
        (interpretation == "conflict")
        != (conflict == "1")
    ):
        raise ValueError(
            f"Line {line}: conflict metadata disagreement"
        )

    if interpretation == "s":
        return (
            "s", "1", "1", "0",
            raw_rows, noninterpretable,
        )

    if interpretation == "r":
        return (
            "r", "1", "1", "1",
            raw_rows, noninterpretable,
        )

    return (
        interpretation, "1", "0", "",
        raw_rows, noninterpretable,
    )


# ============================================================
# 3. LOAD INTEGRATED CLINICAL COHORT
# ============================================================

def initialise_database(db):
    db.execute("""
        CREATE TABLE episode (
            site TEXT NOT NULL,
            patient TEXT NOT NULL,
            encounter TEXT NOT NULL,
            culture TEXT NOT NULL,
            payload TEXT NOT NULL,
            PRIMARY KEY (
                site, patient, encounter, culture
            )
        ) WITHOUT ROWID
    """)

    db.execute("""
        CREATE TABLE opportunity_key (
            site TEXT NOT NULL,
            patient TEXT NOT NULL,
            encounter TEXT NOT NULL,
            culture TEXT NOT NULL,
            drug TEXT NOT NULL,
            PRIMARY KEY (
                site, patient, encounter, culture, drug
            )
        ) WITHOUT ROWID
    """)


def load_clinical(db, path, strict=True):
    counts = Counter()
    batch = []

    required = (
        *KEY,
        "order_time_jittered",
        *CLINICAL,
    )

    for line, row in read_csv_checked(
        path, required
    ):
        key = tuple(
            row[column].strip()
            for column in KEY
        )

        if (
            key[0] not in SITES
            or any(normalise(x) in NULL for x in key)
        ):
            raise ValueError(
                f"Clinical line {line}: invalid episode key"
            )

        payload = {
            "timestamp": canonical_timestamp(
                row["order_time_jittered"]
            ),
            "clinical": {
                column: row[column]
                for column in CLINICAL
            },
        }

        batch.append((
            *key,
            json.dumps(payload, separators=(",", ":")),
        ))

        counts[key[0]] += 1

        if len(batch) >= 10000:
            insert_episodes(db, batch)
            batch.clear()

    if batch:
        insert_episodes(db, batch)

    if strict and dict(counts) != SITES:
        raise ValueError(
            f"Clinical population mismatch: {dict(counts)}"
        )

    return counts


def insert_episodes(db, batch):
    try:
        db.executemany(
            "INSERT INTO episode VALUES (?,?,?,?,?)",
            batch,
        )
    except sqlite3.IntegrityError as exc:
        raise ValueError(
            "Duplicate clinical episode key"
        ) from exc


def insert_opportunity_keys(db, batch):
    try:
        db.executemany(
            "INSERT INTO opportunity_key "
            "VALUES (?,?,?,?,?)",
            batch,
        )
    except sqlite3.IntegrityError as exc:
        raise ValueError(
            "Duplicate eligible episode–antibiotic "
            "opportunity"
        ) from exc


# ============================================================
# 4. CONSTRUCT ANTIBIOTIC-SPECIFIC OUTCOMES
# ============================================================

def build(
    opportunities,
    integrated,
    out,
    strict=True,
):
    out.mkdir(parents=True, exist_ok=True)

    data_path = (
        out / "antibiotic_outcomes_provisional.csv"
    )

    audit_path = (
        out / "outcome_contract_audit.json"
    )

    if data_path.exists() or audit_path.exists():
        raise FileExistsError(
            "Output already exists. Choose a new "
            "--out directory."
        )

    counts = Counter()
    site_classes = defaultdict(Counter)
    antibiotics = set()
    matched_episodes = set()

    with tempfile.TemporaryDirectory(
        prefix=".stage5c3d_sqlite_",
        dir=out,
    ) as temporary_directory:

        database_path = (
            Path(temporary_directory) / "keys.db"
        )

        db = sqlite3.connect(
            str(database_path)
        )

        db.execute("PRAGMA journal_mode=OFF")
        db.execute("PRAGMA synchronous=OFF")
        db.execute("PRAGMA temp_store=FILE")

        initialise_database(db)

        load_clinical(
            db,
            integrated,
            strict=strict,
        )

        db.commit()

        temporary_output = None

        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                newline="",
                dir=out,
                prefix=".stage5c3d_",
                suffix=".csv",
                delete=False,
            ) as handle:

                temporary_output = Path(
                    handle.name
                )

                columns = [
                    *KEY,
                    "order_time_jittered",
                    "antibiotic",
                    "is_eligible",
                    "r_sir",
                    "r_rs",
                    "y_star_rs",
                    "outcome_class",
                    "ast_conflict",
                    "raw_ast_rows",
                    "noninterpretable_rows",
                    *CLINICAL,
                ]

                writer = csv.DictWriter(
                    handle,
                    fieldnames=columns,
                )

                writer.writeheader()

                lookup = db.cursor()
                batch = []

                for line, row in read_csv_checked(
                    opportunities,
                    OP_FIELDS,
                ):
                    key = tuple(
                        row[column].strip()
                        for column in KEY
                    )

                    if (
                        key[0] not in SITES
                        or any(
                            normalise(x) in NULL
                            for x in key
                        )
                    ):
                        raise ValueError(
                            f"Opportunity line {line}: "
                            "invalid episode key"
                        )

                    if row["is_eligible"].strip() != "1":
                        raise ValueError(
                            f"Opportunity line {line}: "
                            "ineligible opportunity"
                        )

                    drug = normalise(
                        row["antibiotic"]
                    )

                    if drug in NULL:
                        raise ValueError(
                            f"Opportunity line {line}: "
                            "blank antibiotic"
                        )

                    record = lookup.execute(
                        """
                        SELECT payload
                        FROM episode
                        WHERE site = ?
                          AND patient = ?
                          AND encounter = ?
                          AND culture = ?
                        """,
                        key,
                    ).fetchone()

                    if record is None:
                        raise ValueError(
                            f"Opportunity line {line}: "
                            "no matching clinical episode"
                        )

                    payload = json.loads(record[0])

                    if tuple(
                        payload["timestamp"]
                    ) != canonical_timestamp(
                        row["order_time_jittered"]
                    ):
                        raise ValueError(
                            f"Opportunity line {line}: "
                            "episode timestamp mismatch"
                        )

                    (
                        outcome_class,
                        r_sir,
                        r_rs,
                        y_star_rs,
                        raw_rows,
                        noninterpretable,
                    ) = classify_outcome(row, line)

                    batch.append((*key, drug))

                    if len(batch) >= 10000:
                        insert_opportunity_keys(
                            db, batch
                        )
                        batch.clear()

                    counts["opportunities"] += 1
                    counts["sir_observed"] += int(r_sir)
                    counts["rs_observed"] += int(r_rs)

                    site_classes[
                        key[0]
                    ][outcome_class] += 1

                    antibiotics.add(drug)
                    matched_episodes.add(key)

                    writer.writerow({
                        **{
                            field: row[field].strip()
                            for field in KEY
                        },
                        "order_time_jittered": (
                            row["order_time_jittered"]
                        ),
                        "antibiotic": drug,
                        "is_eligible": "1",
                        "r_sir": r_sir,
                        "r_rs": r_rs,
                        "y_star_rs": y_star_rs,
                        "outcome_class": outcome_class,
                        "ast_conflict": (
                            row["ast_conflict"]
                        ),
                        "raw_ast_rows": raw_rows,
                        "noninterpretable_rows": (
                            noninterpretable
                        ),
                        **payload["clinical"],
                    })

                if batch:
                    insert_opportunity_keys(
                        db, batch
                    )

            # ---------------------------------------------
            # Validate site-level outcome classifications.
            # ---------------------------------------------

            for site in SITES:
                actual = site_classes[site]

                expected = EXPECTED[site]

                for category in (
                    "s", "r", "i", "conflict"
                ):
                    if (
                        strict
                        and actual[category]
                        != expected[category]
                    ):
                        raise ValueError(
                            f"{site}/{category}: "
                            f"{actual[category]} != "
                            f"{expected[category]}"
                        )

                observed = sum(
                    actual[category]
                    for category in (
                        "s", "r", "i", "conflict"
                    )
                )

                if (
                    strict
                    and observed != expected["observed"]
                ):
                    raise ValueError(
                        f"{site}: S/I/R observation "
                        "total mismatch"
                    )

            episode_counts = dict(
                Counter(
                    key[0]
                    for key in matched_episodes
                )
            )

            if strict:
                if (
                    counts["opportunities"]
                    != EXPECTED_OPPORTUNITIES
                ):
                    raise ValueError(
                        "Eligible opportunity count mismatch"
                    )

                if (
                    counts["sir_observed"]
                    != EXPECTED_SIR_OBSERVED
                ):
                    raise ValueError(
                        "S/I/R observation count mismatch"
                    )

                if (
                    len(antibiotics)
                    != EXPECTED_ANTIBIOTICS
                ):
                    raise ValueError(
                        "Antibiotic count mismatch"
                    )

                if episode_counts != SITES:
                    raise ValueError(
                        "Episode coverage mismatch: "
                        f"{episode_counts}"
                    )

                expected_rs = sum(
                    site["s"] + site["r"]
                    for site in EXPECTED.values()
                )

                if (
                    counts["rs_observed"]
                    != expected_rs
                ):
                    raise ValueError(
                        "Strict S/R count mismatch"
                    )

            report = {
                "stage": "5C.3D",
                "status": (
                    "provisional_not_independently_"
                    "raw_source_validated"
                ),
                "eligible_opportunities": (
                    counts["opportunities"]
                ),
                "sir_observed": (
                    counts["sir_observed"]
                ),
                "rs_observed": (
                    counts["rs_observed"]
                ),
                "unique_antibiotics": (
                    len(antibiotics)
                ),
                "site_episode_counts": (
                    episode_counts
                ),
                "site_outcome_classes": {
                    site: dict(site_classes[site])
                    for site in SITES
                },
                "definitions": {
                    "r_sir": (
                        "At least one valid S/I/R result "
                        "in the original opportunity pipeline"
                    ),
                    "r_rs": (
                        "Uniquely resolved S or R "
                        "interpretation"
                    ),
                    "y_star_rs": (
                        "1 for R; 0 for S; "
                        "blank otherwise"
                    ),
                },
                "source_files": {
                    "opportunities": (
                        str(opportunities)
                    ),
                    "opportunities_sha256": (
                        sha256(opportunities)
                    ),
                    "integrated": str(integrated),
                    "integrated_sha256": (
                        sha256(integrated)
                    ),
                },
                "limitations": [
                    (
                        "The original AST aggregation "
                        "has not yet been independently "
                        "validated against raw source rows."
                    ),
                    (
                        "Intermediate and conflicting "
                        "interpretations are not assigned "
                        "binary resistance states."
                    ),
                    (
                        "Clinical-history variables are "
                        "recorded proxies, not automatically "
                        "approved causal covariates."
                    ),
                    (
                        "AST result availability is not "
                        "equivalent to actual laboratory "
                        "test performance."
                    ),
                ],
            }

            with audit_path.open(
                "x",
                encoding="utf-8",
            ) as handle:
                json.dump(
                    report,
                    handle,
                    indent=2,
                )
                handle.write("\n")

            os.replace(
                temporary_output,
                data_path,
            )

            temporary_output = None

        finally:
            if temporary_output is not None:
                temporary_output.unlink(
                    missing_ok=True
                )

            db.close()

    print(
        "STAGE 5C.3D PROVISIONAL "
        "OUTCOME CONTRACT: PASSED"
    )

    print(
        f"Eligible opportunities: "
        f"{counts['opportunities']:,}"
    )

    print(
        f"S/I/R observed: "
        f"{counts['sir_observed']:,}"
    )

    print(
        f"Strict S/R observed: "
        f"{counts['rs_observed']:,}"
    )

    for site in SITES:
        print(
            site,
            dict(site_classes[site]),
        )

    print("DATA:", data_path)
    print("AUDIT:", audit_path)


# ============================================================
# 5. SYNTHETIC SELF-TESTS
# ============================================================

def self_test():
    def row(
        interpretation,
        observed="1",
        conflict="0",
        raw="1",
    ):
        return {
            "ast_interpretation": interpretation,
            "ast_observed": observed,
            "ast_conflict": conflict,
            "raw_ast_rows": raw,
            "noninterpretable_rows": "0",
        }

    assert classify_outcome(
        row("S"), 2
    )[:4] == ("s", "1", "1", "0")

    assert classify_outcome(
        row("R"), 2
    )[:4] == ("r", "1", "1", "1")

    assert classify_outcome(
        row("I"), 2
    )[:4] == ("i", "1", "0", "")

    assert classify_outcome(
        row(
            "CONFLICT",
            conflict="1",
            raw="2",
        ), 2
    )[:4] == (
        "conflict", "1", "0", ""
    )

    assert classify_outcome(
        row("", observed="0", raw="0"), 2
    )[:4] == (
        "absent_sir", "0", "0", ""
    )

    for invalid in (
        row("CONFLICT"),
        row("R", observed="0"),
        row("I", raw="0"),
    ):
        try:
            classify_outcome(invalid, 2)
        except ValueError:
            pass
        else:
            raise AssertionError(
                "Invalid AST metadata accepted"
            )

    print(
        "STAGE 5C.3D SELF-TESTS: PASSED"
    )


# ============================================================
# 6. COMMAND-LINE INTERFACE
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
        default=Path(
            "reports/audit/step02/"
            "eligible_opportunities.csv"
        ),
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
            "reports/audit/step05c3d_v1"
        ),
    )

    parser.add_argument(
        "--no-strict",
        action="store_true",
        help="Synthetic troubleshooting only",
    )

    args = parser.parse_args()

    if args.self_test:
        self_test()
    else:
        build(
            opportunities=args.opportunities,
            integrated=args.integrated,
            out=args.out,
            strict=not args.no_strict,
        )


if __name__ == "__main__":
    main()
