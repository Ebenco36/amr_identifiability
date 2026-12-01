
"""
Stage 5B.4 — Nursing-home history.

Purpose:
    Construct documented nursing-home history features for
    156,794 eligible E. coli culture episodes.

Modes:
    --self-test
    --discover
    --make-mapping
    --build

Interpretation:
    Positive offset = recorded days before index culture.
    Zero offset = same-day, temporally ambiguous.
    Missing offset = historical timing unknown.

    A zero prior-history flag does NOT establish that a patient
    had no prior nursing-home visits.

    Outputs are exploratory and are not automatically approved
    as causal adjustment variables.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import tempfile

from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


# ============================================================
# 1. CONFIGURATION
# ============================================================

KEY = (
    "anon_id",
    "pat_enc_csn_id_coded",
    "order_proc_id_coded",
)

TIMES = (
    "order_time_jittered_utc",
    "order_time_jittered",
)

OFFSET = "nursing_home_visit_culture"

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

# Independent Stage 4B audit targets.
# Counts refer to eligible E. coli culture episodes.

REFERENCE = {
    "stanford": {
        "linked": 499,
        "prior": 244,
        "prior_90": 244,
        "same_day": 262,
        "missing_offset": 0,
    },
    "ecuh": {
        "linked": 53683,
        "prior": 379,
        "prior_90": 375,
        "same_day": 2569,
        "missing_offset": 50736,
    },
    "utsw": {
        "linked": 38689,
        "prior": 32,
        "prior_90": 32,
        "same_day": 107,
        "missing_offset": 38550,
    },
}


# ============================================================
# 2. GENERAL HELPERS
# ============================================================

def norm(value):
    return " ".join(
        str(value).strip().casefold().split()
    )


def columns(path):
    with path.open(
        encoding="utf-8-sig",
        newline="",
    ) as handle:
        return next(csv.reader(handle), [])


def timestamp(value):
    """
    Preserve timezone semantics.

    Never assume a timezone-naive source timestamp is UTC.
    """

    raw = str(value).strip()

    if norm(raw) in NULL:
        raise ValueError("Missing index timestamp")

    dt = datetime.fromisoformat(
        raw.replace("Z", "+00:00")
    )

    if dt.tzinfo is None:
        return ("naive", dt.isoformat())

    return (
        "aware",
        dt.astimezone(timezone.utc).isoformat(),
    )


def offset_day(raw):
    """
    Return (integer_day, temporal_category).
    """

    if norm(raw) in NULL:
        return None, "missing"

    try:
        number = float(str(raw).strip())
    except ValueError:
        return None, "invalid"

    if (
        not math.isfinite(number)
        or not number.is_integer()
    ):
        return None, "invalid"

    day = int(number)

    if day > 0:
        return day, "prior"

    if day == 0:
        return 0, "same_day"

    return day, "post"


def file_sha256(path):
    result = hashlib.sha256()

    with path.open("rb") as handle:
        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            result.update(chunk)

    return result.hexdigest()


# ============================================================
# 3. VALIDATE BASELINE POPULATION
# ============================================================

def baseline_index(path, strict=True):

    required = {
        "source_site",
        *KEY,
        "order_time_jittered",
    }

    index = {}
    counts = Counter()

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
                f"Missing baseline fields: {sorted(missing)}"
            )

        for line, row in enumerate(reader, 2):

            site = row["source_site"].strip()

            if site not in SITES:
                raise ValueError(
                    f"Unexpected site on line {line}: {site}"
                )

            key = (site,) + tuple(
                row[column].strip()
                for column in KEY
            )

            if any(norm(value) in NULL for value in key):
                raise ValueError(
                    f"Null episode key on line {line}"
                )

            if key in index:
                raise ValueError(
                    f"Duplicate baseline episode on line {line}"
                )

            raw_time = row[
                "order_time_jittered"
            ].strip()

            index[key] = (
                raw_time,
                timestamp(raw_time),
            )

            counts[site] += 1

    if strict and dict(counts) != SITES:
        raise ValueError(
            f"Baseline population mismatch: {dict(counts)}"
        )

    return index


# ============================================================
# 4. DISCOVER SOURCE SCHEMAS
# ============================================================

def discover_site(root):

    found = []

    for path in sorted(root.rglob("*.csv")):

        header = columns(path)

        if not set(KEY).issubset(header):
            continue

        if OFFSET not in header:
            continue

        available_times = [
            column
            for column in TIMES
            if column in header
        ]

        found.append({
            "file": str(path.relative_to(root)),
            "offset_column": OFFSET,
            "time_columns": available_times,
            "columns": header,
        })

    return found


def discover(roots):

    results = {
        site: discover_site(root)
        for site, root in roots.items()
    }

    for site, candidates in results.items():

        print(
            f"\n{site.upper()}: "
            f"{len(candidates)} candidate source(s)"
        )

        for item in candidates:

            print(f"  FILE: {item['file']}")
            print(f"  OFFSET: {item['offset_column']}")
            print(f"  TIMES: {item['time_columns']}")
            print(
                "  COLUMNS: "
                + ", ".join(item["columns"])
            )

    return results


# ============================================================
# 5. CREATE SOURCE MAPPING
# ============================================================

def make_mapping(roots, target):

    found = discover(roots)

    mapping = {
        "version": "stage5b4-1",
        "sites": {},
    }

    for site, candidates in found.items():

        if len(candidates) != 1:
            raise ValueError(
                f"{site}: expected exactly one nursing "
                f"source; found {len(candidates)}"
            )

        item = candidates[0]

        if len(item["time_columns"]) > 1:
            raise ValueError(
                f"{site}: multiple timestamp columns "
                "require manual review"
            )

        time_column = (
            item["time_columns"][0]
            if item["time_columns"]
            else None
        )

        mapping["sites"][site] = {
            "file": item["file"],
            "offset_column": OFFSET,
            "time_column": time_column,
            "offset_semantics": (
                "integer_days_before_index_culture"
            ),
        }

    target.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with target.open(
        "x",
        encoding="utf-8",
    ) as handle:
        json.dump(mapping, handle, indent=2)
        handle.write("\n")

    print(f"\nMAPPING CREATED: {target}")


# ============================================================
# 6. VALIDATE SOURCE MAPPING
# ============================================================

def read_mapping(path, roots):

    mapping = json.loads(
        path.read_text(encoding="utf-8")
    )

    if mapping.get("version") != "stage5b4-1":
        raise ValueError("Unsupported mapping version")

    if set(mapping.get("sites", {})) != set(SITES):
        raise ValueError(
            "Mapping must contain all three sites"
        )

    approved = {}

    for site, spec in mapping["sites"].items():

        root = roots[site].resolve()

        relative = spec.get("file")

        if not isinstance(relative, str) or not relative:
            raise ValueError(
                f"{site}: missing source file"
            )

        source = (root / relative).resolve()

        if (
            not source.is_relative_to(root)
            or not source.is_file()
        ):
            raise ValueError(
                f"{site}: invalid source path {source}"
            )

        if spec.get("offset_column") != OFFSET:
            raise ValueError(
                f"{site}: unapproved offset column"
            )

        if spec.get("offset_semantics") != (
            "integer_days_before_index_culture"
        ):
            raise ValueError(
                f"{site}: unapproved offset semantics"
            )

        time_column = spec.get("time_column")

        if (
            time_column is not None
            and time_column not in TIMES
        ):
            raise ValueError(
                f"{site}: unsupported timestamp column"
            )

        available = set(columns(source))

        required = {*KEY, OFFSET}

        if time_column:
            required.add(time_column)

        missing = required - available

        if missing:
            raise ValueError(
                f"{site}: missing columns {sorted(missing)}"
            )

        if (
            time_column is None
            and any(column in available for column in TIMES)
        ):
            raise ValueError(
                f"{site}: mapping omits an available timestamp"
            )

        approved[site] = (
            source,
            time_column,
        )

    return approved


# ============================================================
# 7. EPISODE HISTORY STATE
# ============================================================

def new_state():

    return {
        "linked": 0,
        "prior": 0,
        "prior_90": 0,
        "prior_365": 0,
        "same_day": 0,
        "post": 0,
        "missing_offset": 0,
        "invalid_offset": 0,
    }


# ============================================================
# 8. SCAN NURSING-HOME HISTORY
# ============================================================

def scan_site(
    site,
    source,
    time_column,
    baseline,
    chunk_size,
):

    fields = list(
        dict.fromkeys([
            *KEY,
            *([time_column] if time_column else []),
            OFFSET,
        ])
    )

    states = defaultdict(new_state)
    row_counts = Counter()

    for chunk in pd.read_csv(
        source,
        usecols=fields,
        dtype=str,
        chunksize=chunk_size,
        keep_default_na=False,
        na_filter=False,
    ):

        row_counts["source_rows"] += len(chunk)

        for record_tuple in chunk[fields].itertuples(
            index=False,
            name=None,
        ):

            record = dict(
                zip(fields, record_tuple)
            )

            key = (site,) + tuple(
                record[column].strip()
                for column in KEY
            )

            anchor = baseline.get(key)

            if anchor is None:
                continue

            row_counts["linked_rows"] += 1

            if time_column is not None:

                actual_time = timestamp(
                    record[time_column]
                )

                if actual_time != anchor[1]:
                    raise ValueError(
                        f"{site}: linked source/index "
                        f"timestamp mismatch for {key}"
                    )

            state = states[key]
            state["linked"] = 1

            day, category = offset_day(
                record[OFFSET]
            )

            state_field = {
                "missing": "missing_offset",
                "invalid": "invalid_offset",
            }.get(category, category)

            state[state_field] = 1

            row_counts[f"{category}_rows"] += 1

            if category == "prior":

                if day <= 90:
                    state["prior_90"] = 1

                if day <= 365:
                    state["prior_365"] = 1

    # --------------------------------------------------------
    # Build one feature record per eligible culture episode.
    # --------------------------------------------------------

    features = {}
    totals = Counter()

    for key in baseline:

        if key[0] != site:
            continue

        state = states[key]

        if state["prior"]:
            status = "documented_prior"

        elif (
            state["missing_offset"]
            or state["invalid_offset"]
        ):
            status = "temporally_unresolved"

        elif state["same_day"]:
            status = "same_day_only"

        elif state["post"]:
            status = "post_only"

        elif state["linked"]:
            status = "no_qualifying_prior_record"

        else:
            status = "no_linked_source_record"

        features[key] = {
            **state,
            "status": status,
        }

        for name, value in state.items():
            totals[name] += value

        totals[f"status_{status}"] += 1

    # --------------------------------------------------------
    # Internal integrity checks.
    # --------------------------------------------------------

    if not (
        totals["prior_90"]
        <= totals["prior_365"]
        <= totals["prior"]
    ):
        raise AssertionError(
            f"{site}: lookback monotonicity failed"
        )

    status_total = sum(
        value
        for name, value in totals.items()
        if name.startswith("status_")
    )

    if status_total != SITES[site]:
        raise AssertionError(
            f"{site}: episode-status partition failed"
        )

    report = {
        "site": site,
        "source_file": str(source),
        "source_sha256": file_sha256(source),
        "linkage_method": (
            "episode_key_plus_timestamp"
            if time_column
            else "episode_key_only"
        ),
        "eligible_episodes": SITES[site],
        **dict(row_counts),
        **{
            f"episodes_{name}": totals[name]
            for name in new_state()
        },
        **{
            name: value
            for name, value in totals.items()
            if name.startswith("status_")
        },
    }

    # --------------------------------------------------------
    # Independent reconciliation with Stage 4 nursing audits.
    # --------------------------------------------------------

    for field, expected in REFERENCE[site].items():

        actual = totals[field]

        if actual != expected:
            raise ValueError(
                f"{site}: nursing history reconciliation "
                f"FAILED for {field}: "
                f"actual={actual}, expected={expected}"
            )

    return features, report


# ============================================================
# 9. CONSTRUCT EPISODE-LEVEL FEATURES
# ============================================================

def build(args, roots):

    approved = read_mapping(
        args.mapping,
        roots,
    )

    baseline = baseline_index(
        args.baseline
    )

    results = {}
    reports = []

    for site in SITES:

        source, time_column = approved[site]

        features, report = scan_site(
            site=site,
            source=source,
            time_column=time_column,
            baseline=baseline,
            chunk_size=args.chunk_size,
        )

        results[site] = features
        reports.append(report)

        print(
            f"{site}: "
            f"linked={report['episodes_linked']:,}, "
            f"prior={report['episodes_prior']:,}, "
            f"90d={report['episodes_prior_90']:,}, "
            f"365d={report['episodes_prior_365']:,}, "
            f"same-day={report['episodes_same_day']:,}, "
            f"missing-offset={report['episodes_missing_offset']:,}",
            flush=True,
        )

    args.out.mkdir(
        parents=True,
        exist_ok=True,
    )

    data_path = (
        args.out / "nursing_history_features.csv"
    )

    audit_path = (
        args.out / "nursing_history_audit.json"
    )

    if data_path.exists() or audit_path.exists():
        raise FileExistsError(
            "Stage 5B.4 outputs already exist. "
            "Choose a new --out directory."
        )

    output_columns = [
        "source_site",
        *KEY,
        "order_time_jittered",
        "nursing_status",
        *[
            f"nursing_{name}"
            for name in new_state()
        ],
    ]

    temporary_path = None

    try:

        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=args.out,
            prefix=".stage5b4_",
            suffix=".csv",
            delete=False,
        ) as handle:

            temporary_path = Path(handle.name)

            writer = csv.DictWriter(
                handle,
                fieldnames=output_columns,
            )

            writer.writeheader()

            written = Counter()

            for key, (
                raw_time,
                canonical_time,
            ) in baseline.items():

                site = key[0]

                state = results[site][key]

                row = {
                    "source_site": site,
                    **dict(zip(KEY, key[1:])),
                    "order_time_jittered": raw_time,
                    "nursing_status": state["status"],
                    **{
                        f"nursing_{name}": state[name]
                        for name in new_state()
                    },
                }

                writer.writerow(row)
                written[site] += 1

        if dict(written) != SITES:
            raise AssertionError(
                f"Output population mismatch: {dict(written)}"
            )

        audit = {
            "stage": "5B.4",
            "status": "reconciled_exploratory_only",
            "baseline_file": str(args.baseline),
            "baseline_sha256": file_sha256(args.baseline),
            "mapping_sha256": file_sha256(args.mapping),
            "total_episodes": len(baseline),
            "site_episodes": dict(written),
            "source_reports": reports,
            "interpretation": [
                (
                    "The nursing-home field contains recorded "
                    "days before index culture, not visit counts."
                ),
                (
                    "Only positive offsets qualify as "
                    "strictly prior records."
                ),
                (
                    "Day-zero records are temporally ambiguous."
                ),
                (
                    "Zero means no documented qualifying prior "
                    "record, not confirmed absence of a visit."
                ),
                (
                    "Unknown offsets do not establish negative "
                    "nursing-home history."
                ),
                (
                    "Features remain exploratory and are not "
                    "automatically approved causal covariates."
                ),
                (
                    "Index culture time is not necessarily the "
                    "AST testing or reporting decision time."
                ),
            ],
        }

        with audit_path.open(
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
            data_path,
        )

        temporary_path = None

    finally:

        if temporary_path is not None:
            temporary_path.unlink(
                missing_ok=True
            )

    print(
        f"\nSTAGE 5B.4 RECONCILED: "
        f"{len(baseline):,} eligible episodes"
    )

    print(f"DATA: {data_path}")
    print(f"AUDIT: {audit_path}")


# ============================================================
# 10. SYNTHETIC SELF-TESTS
# ============================================================

def self_test():

    assert offset_day("45") == (45, "prior")
    assert offset_day("90.0") == (90, "prior")
    assert offset_day("0") == (0, "same_day")
    assert offset_day("-1") == (-1, "post")
    assert offset_day("NULL") == (None, "missing")
    assert offset_day("1.3") == (None, "invalid")

    assert timestamp(
        "2018-03-01 10:00:00"
    ) == timestamp(
        "2018-03-01T10:00:00"
    )

    assert timestamp(
        "2018-03-01T10:00:00Z"
    ) == timestamp(
        "2018-03-01 11:00:00+01:00"
    )

    assert timestamp(
        "2018-03-01 10:00:00"
    ) != timestamp(
        "2018-03-01T10:00:00Z"
    )

    with tempfile.TemporaryDirectory() as directory:

        path = Path(directory) / "nursing.csv"

        path.write_text(
            (
                "anon_id,pat_enc_csn_id_coded,"
                "order_proc_id_coded,"
                "nursing_home_visit_culture\n"
                "p,e,c,0\n"
                "p,e,c,24\n"
                "p,e,c,NULL\n"
                "x,y,z,25\n"
            ),
            encoding="utf-8",
        )

        key = (
            "stanford",
            "p",
            "e",
            "c",
        )

        baseline = {
            key: (
                "2019-01-01 09:00:00",
                timestamp("2019-01-01 09:00:00"),
            )
        }

        original_population = SITES["stanford"]
        original_reference = REFERENCE["stanford"]

        try:

            SITES["stanford"] = 1

            REFERENCE["stanford"] = {
                "linked": 1,
                "prior": 1,
                "prior_90": 1,
                "same_day": 1,
                "missing_offset": 1,
            }

            features, report = scan_site(
                site="stanford",
                source=path,
                time_column=None,
                baseline=baseline,
                chunk_size=2,
            )

            assert features[key]["prior"] == 1
            assert features[key]["prior_90"] == 1
            assert features[key]["prior_365"] == 1
            assert features[key]["same_day"] == 1
            assert features[key]["missing_offset"] == 1

            assert features[key][
                "status"
            ] == "documented_prior"

            assert report["linked_rows"] == 3

        finally:

            SITES["stanford"] = original_population

            REFERENCE["stanford"] = original_reference

    print("STAGE 5B.4 SELF-TESTS: PASSED")


# ============================================================
# 11. COMMAND-LINE INTERFACE
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    modes = parser.add_mutually_exclusive_group(
        required=True
    )

    for mode in (
        "self-test",
        "discover",
        "make-mapping",
        "build",
    ):

        modes.add_argument(
            f"--{mode}",
            action="store_true",
        )

    for site in SITES:

        parser.add_argument(
            f"--{site}",
            type=Path,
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
        "--mapping",
        type=Path,
        default=Path(
            "reports/audit/step05b4/"
            "nursing_mapping.json"
        ),
    )

    parser.add_argument(
        "--out",
        type=Path,
        default=Path(
            "reports/audit/step05b4_v1"
        ),
    )

    parser.add_argument(
        "--chunk-size",
        type=int,
        default=100000,
    )

    args = parser.parse_args()

    if args.self_test:
        self_test()
        return

    roots = {
        site: getattr(args, site)
        for site in SITES
    }

    if any(
        root is None or not root.is_dir()
        for root in roots.values()
    ):
        parser.error(
            "Provide existing --stanford, "
            "--ecuh and --utsw directories"
        )

    if args.chunk_size < 1:
        parser.error(
            "--chunk-size must be positive"
        )

    if args.discover:
        discover(roots)

    elif args.make_mapping:
        make_mapping(
            roots,
            args.mapping,
        )

    else:
        build(
            args,
            roots,
        )


if __name__ == "__main__":
    main()
