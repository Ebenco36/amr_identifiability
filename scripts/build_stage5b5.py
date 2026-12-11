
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


# ============================================================
# 1. STUDY CONTRACT
# ============================================================

KEY = (
    "anon_id",
    "pat_enc_csn_id_coded",
    "order_proc_id_coded",
)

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

TIMES = (
    "order_time_jittered_utc",
    "order_time_jittered",
)

FIELDS = (
    "organism",
    "antibiotic",
    "resistant_time_to_culturetime",
)

# Independent Stage 4B validation targets.
REFERENCE = {
    "stanford": {
        "prior": 20216,
        "prior_90": 6304,
        "prior_365": 12490,
        "same_day": 0,
    },
    "ecuh": {
        "prior": 24253,
        "prior_90": 5630,
        "prior_365": 12075,
        "same_day": 31386,
    },
    "utsw": {
        "prior": 13711,
        "prior_90": 4375,
        "prior_365": 8484,
        "same_day": 23697,
    },
}


# ============================================================
# 2. GENERAL UTILITIES
# ============================================================

def norm(value):
    return " ".join(
        str(value).strip().casefold().split()
    )


def header(path):
    with path.open(
        encoding="utf-8-sig",
        newline="",
    ) as handle:
        return next(csv.reader(handle), [])


def sha(path):
    result = hashlib.sha256()

    with path.open("rb") as handle:
        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            result.update(chunk)

    return result.hexdigest()


def canon(raw):
    """
    Canonicalise an index-culture timestamp.

    Naive timestamps remain naive.
    Timezone-aware timestamps are normalised to UTC.

    No undocumented timezone is inferred.
    """

    value = str(raw).strip()

    if norm(value) in NULL:
        raise ValueError(
            "Missing index timestamp"
        )

    dt = datetime.fromisoformat(
        value.replace("Z", "+00:00")
    )

    if dt.tzinfo is None:
        return (
            "naive",
            dt.isoformat(),
        )

    return (
        "aware",
        dt.astimezone(
            timezone.utc
        ).isoformat(),
    )


def day_parse(value):
    """
    Interpret the history offset relative to the index culture.

    Positive: strictly prior.
    Zero: same-day, not safely pre-index.
    Negative: after the index.
    Missing or invalid: temporal status unresolved.
    """

    raw = norm(value)

    if raw in NULL:
        return None, "unknown"

    try:
        number = float(raw)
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


# ============================================================
# 3. LOAD VALIDATED EPISODE POPULATION
# ============================================================

def baseline_index(path, strict=True):

    index = {}
    counts = Counter()

    required = {
        "source_site",
        *KEY,
        "order_time_jittered",
    }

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
                f"Missing baseline fields: {missing}"
            )

        for line, row in enumerate(reader, 2):

            site = row[
                "source_site"
            ].strip()

            if site not in SITES:
                raise ValueError(
                    f"Unknown site at line {line}: {site}"
                )

            key = (
                site,
                *(
                    row[column].strip()
                    for column in KEY
                ),
            )

            if any(
                norm(value) in NULL
                for value in key
            ):
                raise ValueError(
                    f"Blank episode key at line {line}"
                )

            if key in index:
                raise ValueError(
                    f"Duplicate episode at line {line}"
                )

            raw_time = row[
                "order_time_jittered"
            ].strip()

            index[key] = (
                raw_time,
                canon(raw_time),
            )

            counts[site] += 1

    if strict and dict(counts) != SITES:
        raise ValueError(
            f"Population mismatch: {dict(counts)}"
        )

    return index


# ============================================================
# 4. HISTORICAL RESISTANCE SOURCE DISCOVERY
# ============================================================

def discovery(roots):

    output = {}

    for site, root in roots.items():

        output[site] = []

        for path in sorted(
            root.rglob("*.csv")
        ):

            available = header(path)

            if (
                set(KEY).issubset(available)
                and "resistant_time_to_culturetime"
                in available
            ):

                output[site].append({
                    "file": str(
                        path.relative_to(root)
                    ),
                    "columns": available,
                    "times": [
                        column
                        for column in TIMES
                        if column in available
                    ],
                })

    return output


# ============================================================
# 5. CREATE HISTORICAL RESISTANCE MAPPING
# ============================================================

def make_mapping(roots, target):

    found = discovery(roots)

    mapping = {
        "version": "stage5b5-1",
        "sites": {},
    }

    for site, items in found.items():

        candidates = [
            item
            for item in items
            if all(
                column in item["columns"]
                for column in FIELDS
            )
        ]

        if len(candidates) != 1:
            raise ValueError(
                f"{site}: expected exactly one complete "
                "historical resistance source. "
                f"Candidates: {candidates}"
            )

        item = candidates[0]

        if len(item["times"]) > 1:
            raise ValueError(
                f"{site}: ambiguous timestamp columns"
            )

        mapping["sites"][site] = {
            "file": item["file"],
            "organism_column": "organism",
            "antibiotic_column": "antibiotic",
            "offset_column": (
                "resistant_time_to_culturetime"
            ),
            "time_column": (
                item["times"][0]
                if item["times"]
                else None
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

        json.dump(
            mapping,
            handle,
            indent=2,
        )

        handle.write("\n")

    print(
        "MAPPING CREATED:",
        target,
    )

    for site, item in mapping["sites"].items():
        print(
            site,
            item,
        )


# ============================================================
# 6. VALIDATE HISTORICAL RESISTANCE MAPPING
# ============================================================

def mapping_read(path, roots):

    mapping = json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )

    if (
        mapping.get("version") != "stage5b5-1"
        or set(mapping.get("sites", {}))
        != set(SITES)
    ):
        raise ValueError(
            "Invalid mapping version or sites"
        )

    output = {}

    for site, spec in mapping[
        "sites"
    ].items():

        root = roots[
            site
        ].resolve()

        relative = spec["file"]

        source = (
            root / relative
        ).resolve()

        if (
            not source.is_relative_to(root)
            or not source.is_file()
        ):
            raise ValueError(
                f"Invalid source path: {source}"
            )

        configured_fields = (
            spec["organism_column"],
            spec["antibiotic_column"],
            spec["offset_column"],
        )

        if configured_fields != FIELDS:
            raise ValueError(
                f"{site}: unexpected historical field mapping"
            )

        actual = header(source)

        time_column = spec.get(
            "time_column"
        )

        if (
            time_column is not None
            and time_column not in TIMES
        ):
            raise ValueError(
                f"{site}: unsupported timestamp column"
            )

        if (
            time_column is None
            and any(
                name in actual
                for name in TIMES
            )
        ):
            raise ValueError(
                f"{site}: mapping suppresses available "
                "timestamp verification"
            )

        required = {
            *KEY,
            *FIELDS,
            *(
                [time_column]
                if time_column
                else []
            ),
        }

        if not required.issubset(actual):
            raise ValueError(
                f"{site}: missing source columns "
                f"{required - set(actual)}"
            )

        output[site] = (
            source,
            time_column,
        )

    return output


# ============================================================
# 7. CLASSIFY HISTORICAL RESISTANCE RECORDS
# ============================================================

def scan(
    site,
    path,
    timecol,
    baseline,
    strict=True,
):
    """
    Aggregate episode-level historical resistance flags.

    The outputs are audit/sensitivity candidates only.

    Same-day historical results are never classified as
    strictly prior.

    A qualifying record requires:
      - linked index culture
      - organism label
      - antibiotic label
      - valid positive offset
    """

    states = defaultdict(Counter)
    rows = Counter()

    with path.open(
        encoding="utf-8-sig",
        newline="",
    ) as handle:

        reader = csv.DictReader(handle)

        for line, row in enumerate(
            reader,
            2,
        ):

            rows["source_rows"] += 1

            key = (
                site,
                *(
                    (row[column] or "").strip()
                    for column in KEY
                ),
            )

            anchor = baseline.get(
                key
            )

            if anchor is None:
                continue

            rows["linked_rows"] += 1

            if timecol is not None:

                actual_time = canon(
                    row[timecol]
                )

                if actual_time != anchor[1]:
                    raise ValueError(
                        f"{site}: timestamp mismatch "
                        f"at {path.name}:{line}"
                    )

            state = states[key]
            state["linked"] = 1

            organism = norm(
                row["organism"]
            )

            antibiotic = norm(
                row["antibiotic"]
            )

            complete = (
                organism not in NULL
                and antibiotic not in NULL
            )

            day, category = day_parse(
                row["resistant_time_to_culturetime"]
            )

            # --------------------------------------------
            # Incomplete historical organism-drug pairs.
            # --------------------------------------------

            if not complete:

                state[
                    "incomplete_pair"
                ] = 1

                rows[
                    "incomplete_pair_rows"
                ] += 1

                if category == "same_day":
                    state[
                        "incomplete_same_day"
                    ] = 1

                if category == "prior":
                    state[
                        "incomplete_prior"
                    ] = 1

                continue

            # --------------------------------------------
            # Unknown or invalid offsets.
            # --------------------------------------------

            if category in (
                "unknown",
                "invalid",
            ):

                state[
                    f"{category}_offset"
                ] = 1

                rows[
                    f"{category}_offset_rows"
                ] += 1

                continue

            state[category] = 1

            rows[
                f"complete_{category}_rows"
            ] += 1

            # --------------------------------------------
            # Strictly prior history.
            # --------------------------------------------

            if category == "prior":

                if day <= 90:
                    state[
                        "prior_90"
                    ] = 1

                if day <= 365:
                    state[
                        "prior_365"
                    ] = 1

                if organism in (
                    "escherichia coli",
                    "e. coli",
                    "e coli",
                ):

                    state[
                        "prior_ecoli"
                    ] = 1

                    if day <= 365:
                        state[
                            "prior_ecoli_365"
                        ] = 1

            # --------------------------------------------
            # Same-day E. coli history.
            # --------------------------------------------

            if (
                category == "same_day"
                and organism in (
                    "escherichia coli",
                    "e. coli",
                    "e coli",
                )
            ):
                state[
                    "same_day_ecoli"
                ] = 1

    # ========================================================
    # 8. EPISODE-LEVEL FEATURE CONSTRUCTION
    # ========================================================

    features = {}
    totals = Counter()

    site_keys = [
        key
        for key in baseline
        if key[0] == site
    ]

    flag_names = (
        "linked",
        "prior",
        "prior_90",
        "prior_365",
        "prior_ecoli",
        "prior_ecoli_365",
        "same_day",
        "same_day_ecoli",
        "post",
        "incomplete_pair",
        "incomplete_prior",
        "incomplete_same_day",
        "unknown_offset",
        "invalid_offset",
    )

    for key in site_keys:

        state = states[key]

        if state["prior"]:
            status = (
                "documented_prior_resistance_record"
            )

        elif state["same_day"]:
            status = "same_day_only"

        elif (
            state["incomplete_pair"]
            or state["unknown_offset"]
            or state["invalid_offset"]
        ):
            status = (
                "insufficient_historical_information"
            )

        elif state["post"]:
            status = "post_only"

        else:
            status = (
                "no_qualifying_complete_prior_record"
            )

        result = {
            name: int(bool(state[name]))
            for name in flag_names
        }

        result["status"] = status

        features[key] = result

        for name, value in result.items():

            if name != "status":
                totals[name] += value

        totals[
            f"status_{status}"
        ] += 1

    # ========================================================
    # 9. INTERNAL CONSISTENCY CHECKS
    # ========================================================

    if not (
        totals["prior_90"]
        <= totals["prior_365"]
        <= totals["prior"]
    ):
        raise AssertionError(
            "Historical lookback monotonicity failed"
        )

    status_count = sum(
        value
        for name, value in totals.items()
        if name.startswith("status_")
    )

    if status_count != len(site_keys):
        raise AssertionError(
            "Historical status partition failed"
        )

    report = {
        "site": site,
        "source_file": str(path),
        "source_sha256": sha(path),
        "timestamp_linkage": bool(timecol),
        "eligible_episodes": len(site_keys),
        **dict(rows),
        **{
            f"episodes_{name}": value
            for name, value in totals.items()
        },
    }

    # ========================================================
    # 10. INDEPENDENT STAGE 4B RECONCILIATION
    # ========================================================

    if strict:

        for name, expected in REFERENCE[
            site
        ].items():

            actual = totals[name]

            if actual != expected:
                raise ValueError(
                    f"{site}/{name}: "
                    f"observed={actual}, "
                    f"expected={expected}. "
                    "Review source or history definitions "
                    "before producing an output."
                )

    return features, report


# ============================================================
# 11. BUILD THE THREE-SITE AUDIT DATASET
# ============================================================

def build(args, roots):

    mapping = mapping_read(
        args.mapping,
        roots,
    )

    baseline = baseline_index(
        args.baseline
    )

    outputs = {}
    reports = []

    for site in SITES:

        path, time_column = mapping[
            site
        ]

        features, report = scan(
            site=site,
            path=path,
            timecol=time_column,
            baseline=baseline,
        )

        outputs[site] = features
        reports.append(report)

        print(
            f"{site}: "
            f"prior={report.get('episodes_prior', 0):,}, "
            f"90d={report.get('episodes_prior_90', 0):,}, "
            f"365d={report.get('episodes_prior_365', 0):,}, "
            f"same-day={report.get('episodes_same_day', 0):,}, "
            f"incomplete-pair="
            f"{report.get('episodes_incomplete_pair', 0):,}",
            flush=True,
        )

    args.out.mkdir(
        parents=True,
        exist_ok=True,
    )

    output = (
        args.out
        / "historical_resistance_audit_features.csv"
    )

    audit = (
        args.out
        / "historical_resistance_audit.json"
    )

    if output.exists() or audit.exists():
        raise FileExistsError(
            f"Output already exists in {args.out}"
        )

    flag_names = (
        "linked",
        "prior",
        "prior_90",
        "prior_365",
        "prior_ecoli",
        "prior_ecoli_365",
        "same_day",
        "same_day_ecoli",
        "post",
        "incomplete_pair",
        "incomplete_prior",
        "incomplete_same_day",
        "unknown_offset",
        "invalid_offset",
    )

    output_fields = [
        "source_site",
        *KEY,
        "order_time_jittered",
        "historical_resistance_status",
        *[
            f"historical_resistance_{name}"
            for name in flag_names
        ],
    ]

    temporary_path = None

    try:

        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=args.out,
            prefix=".histres_",
            suffix=".csv",
            delete=False,
        ) as handle:

            temporary_path = Path(
                handle.name
            )

            writer = csv.DictWriter(
                handle,
                fieldnames=output_fields,
            )

            writer.writeheader()

            written = Counter()

            for key, (
                raw_time,
                _,
            ) in baseline.items():

                site = key[0]

                state = outputs[
                    site
                ][key]

                row = {
                    "source_site": site,
                    **dict(zip(KEY, key[1:])),
                    "order_time_jittered": raw_time,
                    "historical_resistance_status": (
                        state["status"]
                    ),
                    **{
                        f"historical_resistance_{name}": (
                            state[name]
                        )
                        for name in flag_names
                    },
                }

                writer.writerow(row)
                written[site] += 1

        if dict(written) != SITES:
            raise AssertionError(
                f"Output population gate failed: {dict(written)}"
            )

        audit_data = {
            "stage": "5B.5",
            "status": (
                "reconciled_audit_only_not_approved_predictors"
            ),
            "episodes": sum(written.values()),
            "site_episodes": dict(written),
            "baseline_sha256": sha(args.baseline),
            "mapping_sha256": sha(args.mapping),
            "source_reports": reports,
            "limitations": [
                (
                    "Same-day offsets are never treated "
                    "as strictly prior history."
                ),
                (
                    "Both organism and antibiotic are required "
                    "for a complete historical pair."
                ),
                (
                    "Matching historical source cultures by "
                    "timestamp proximity does not prove "
                    "record identity."
                ),
                (
                    "The source records historical resistance, "
                    "not a complete tested/susceptible history."
                ),
                (
                    "Positive offsets do not establish that "
                    "historical results were available before "
                    "the relevant AST decision."
                ),
                (
                    "All historical-resistance columns remain "
                    "audit or sensitivity-analysis candidates."
                ),
            ],
        }

        with audit.open(
            "x",
            encoding="utf-8",
        ) as handle:

            json.dump(
                audit_data,
                handle,
                indent=2,
            )

            handle.write("\n")

        os.replace(
            temporary_path,
            output,
        )

        temporary_path = None

    finally:

        if temporary_path is not None:
            temporary_path.unlink(
                missing_ok=True
            )

    print(
        "STAGE 5B.5 RECONCILIATION PASSED:",
        sum(written.values()),
        "episodes",
    )

    print("DATA:", output)
    print("AUDIT:", audit)


# ============================================================
# 12. SYNTHETIC SELF-TESTS
# ============================================================

def self_test():

    assert day_parse("90.0") == (
        90,
        "prior",
    )

    assert day_parse("0") == (
        0,
        "same_day",
    )

    assert day_parse("-2") == (
        -2,
        "post",
    )

    assert day_parse("NULL") == (
        None,
        "unknown",
    )

    assert day_parse("1.5") == (
        None,
        "invalid",
    )

    assert canon(
        "2020-01-01T10:00:00Z"
    ) == canon(
        "2020-01-01T11:00:00+01:00"
    )

    assert canon(
        "2020-01-01 10:00:00"
    ) != canon(
        "2020-01-01T10:00:00Z"
    )

    with tempfile.TemporaryDirectory() as directory:

        path = (
            Path(directory)
            / "historical_resistance.csv"
        )

        path.write_text(
            (
                "anon_id,pat_enc_csn_id_coded,"
                "order_proc_id_coded,"
                "organism,antibiotic,"
                "resistant_time_to_culturetime\n"
                "a,b,c,Escherichia coli,ceftriaxone,45\n"
                "a,b,c,Escherichia coli,ceftriaxone,0\n"
                "a,b,c,Escherichia coli,,12\n"
                "a,b,d,Escherichia coli,ceftriaxone,45\n"
            ),
            encoding="utf-8",
        )

        key = (
            "stanford",
            "a",
            "b",
            "c",
        )

        baseline = {
            key: (
                "2020-01-01 10:00:00",
                canon(
                    "2020-01-01 10:00:00"
                ),
            )
        }

        features, report = scan(
            site="stanford",
            path=path,
            timecol=None,
            baseline=baseline,
            strict=False,
        )

        state = features[key]

        actual = (
            state["prior"],
            state["prior_90"],
            state["prior_365"],
            state["same_day"],
            state["incomplete_pair"],
        )

        assert actual == (
            1,
            1,
            1,
            1,
            1,
        )

        assert report["linked_rows"] == 3

    print(
        "STAGE 5B.5 SELF-TESTS: PASSED"
    )


# ============================================================
# 13. COMMAND-LINE INTERFACE
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Stage 5B.5 historical resistance "
            "and leakage audit"
        )
    )

    modes = parser.add_mutually_exclusive_group(
        required=True
    )

    for name in (
        "self-test",
        "discover",
        "make-mapping",
        "build",
    ):

        modes.add_argument(
            f"--{name}",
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
            "reports/audit/step05b5/"
            "historical_resistance_mapping.json"
        ),
    )

    parser.add_argument(
        "--out",
        type=Path,
        default=Path(
            "reports/audit/step05b5_v1"
        ),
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
        root is None
        or not root.is_dir()
        for root in roots.values()
    ):
        parser.error(
            "Provide --stanford, --ecuh and --utsw "
            "raw source directories."
        )

    if args.discover:

        for site, items in discovery(
            roots
        ).items():

            print(
                f"{site}: {len(items)} candidate(s)"
            )

            for item in items:
                print(" ", item)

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
