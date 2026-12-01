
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
# 1. VALIDATED STUDY CONTRACT
# ============================================================

SITES = {
    "stanford": 61364,
    "ecuh": 56136,
    "utsw": 39294,
}

BASELINE = (
    4850020,
    2475967,
    42,
)

KEY = (
    "anon_id",
    "pat_enc_csn_id_coded",
    "order_proc_id_coded",
)

TIME = (
    "order_time_jittered_utc",
    "order_time_jittered",
)

FEATURES = (
    "age_category",
    "gender_source_code",
    "care_setting",
    "adi_raw",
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
# 2. VERIFIED THREE-SITE SOURCE FILES
# ============================================================

FILES = {
    "stanford": {
        "demographics": (
            "microbiology_cultures_demographics.csv"
        ),
        "cohort": (
            "microbiology_cultures_cohort.csv"
        ),
        "adi": (
            "microbiology_cultures_adi_scores.csv"
        ),
    },
    "ecuh": {
        "demographics": (
            "05_microbiology_cultures_demographics.csv"
        ),
        "cohort": (
            "00_microbiology_cultures_cohort.csv"
        ),
        "adi": (
            "01_microbiology_cultures_adi_scores.csv"
        ),
    },
    "utsw": {
        "demographics": (
            "microbiology_cultures_demographics.csv"
        ),
        "cohort": (
            "microbiology_cultures_cohort.csv"
        ),
        "adi": (
            "microbiology_cultures_adi_scores.csv"
        ),
    },
}

FIELDS = {
    "age_category": (
        "demographics",
        "age",
    ),
    "gender_source_code": (
        "demographics",
        "gender",
    ),
    "care_setting": (
        "cohort",
        "ordering_mode",
    ),
    "adi_raw": (
        "adi",
        "adi_score",
    ),
}


# ============================================================
# 3. NORMALISATION HELPERS
# ============================================================

def norm(value):
    return " ".join(
        str(value)
        .strip()
        .casefold()
        .split()
    )


def header(path):
    with path.open(
        encoding="utf-8-sig",
        newline="",
    ) as handle:
        return next(
            csv.reader(handle),
            [],
        )


def canon(value):
    """Parse timestamps without inventing missing timezone data."""

    raw = str(value).strip()

    if norm(raw) in NULL:
        raise ValueError(
            "Empty episode timestamp"
        )

    try:
        dt = datetime.fromisoformat(
            raw.replace(
                "Z",
                "+00:00",
            )
        )

    except ValueError as exc:
        raise ValueError(
            f"Invalid timestamp {raw!r}"
        ) from exc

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


def digest(path):
    checksum = hashlib.sha256()

    with path.open("rb") as handle:

        for block in iter(
            lambda: handle.read(
                1024 * 1024
            ),
            b"",
        ):
            checksum.update(block)

    return checksum.hexdigest()


# ============================================================
# 4. LOAD AND VERIFY ELIGIBLE CULTURE POPULATION
# ============================================================

def index_load(
    path,
    strict=True,
):

    required = {
        "source_site",
        *KEY,
        "order_time_jittered",
        "antibiotic",
        "is_eligible",
        "ast_observed",
    }

    index = {
        site: {}
        for site in SITES
    }

    opportunities = 0
    observed = 0
    drugs = set()

    with path.open(
        encoding="utf-8-sig",
        newline="",
    ) as handle:

        reader = csv.DictReader(
            handle
        )

        if not required.issubset(
            reader.fieldnames or []
        ):
            raise ValueError(
                "Missing index columns: "
                f"{required - set(reader.fieldnames or [])}"
            )

        for line, row in enumerate(
            reader,
            2,
        ):

            site = row[
                "source_site"
            ].strip()

            if site not in index:
                raise ValueError(
                    f"Line {line}: unknown site {site}"
                )

            eligible = row[
                "is_eligible"
            ].strip()

            ast = row[
                "ast_observed"
            ].strip()

            if (
                eligible != "1"
                or ast not in ("0", "1")
            ):
                raise ValueError(
                    f"Line {line}: invalid opportunity flags"
                )

            key = tuple(
                row[column].strip()
                for column in KEY
            )

            if any(
                norm(value) in NULL
                for value in key
            ):
                raise ValueError(
                    f"Line {line}: missing episode identifier"
                )

            stamp = row[
                "order_time_jittered"
            ].strip()

            canonical = canon(
                stamp
            )

            previous = index[
                site
            ].setdefault(
                key,
                (
                    stamp,
                    canonical,
                ),
            )

            if previous[1] != canonical:
                raise ValueError(
                    f"Line {line}: conflicting episode timestamp"
                )

            antibiotic = norm(
                row["antibiotic"]
            )

            if antibiotic in NULL:
                raise ValueError(
                    f"Line {line}: blank antibiotic"
                )

            drugs.add(
                antibiotic
            )

            opportunities += 1

            observed += int(
                ast
            )

    counts = {
        "opportunities": opportunities,
        "observed_ast": observed,
        "antibiotics": len(drugs),
        "site_episodes": {
            site: len(records)
            for site, records in index.items()
        },
        "episodes": sum(
            len(records)
            for records in index.values()
        ),
    }

    if strict:

        actual = (
            opportunities,
            observed,
            len(drugs),
        )

        if (
            actual != BASELINE
            or counts["site_episodes"] != SITES
        ):
            raise ValueError(
                "Population gate failed: "
                f"{counts}"
            )

    return index, counts


# ============================================================
# 5. CREATE REVIEWED SOURCE MAPPING
# ============================================================

def make_mapping(roots):
    """Create mappings using verified source filenames.

    Timestamp linkage is optional.

    None means the source table lacks a timestamp and must
    be linked using the validated three-field episode key.
    """

    mapping = {
        "version": "stage5b1-2",
        "sites": {},
    }

    for site, root in roots.items():

        mapping["sites"][site] = {}

        for feature, (
            family,
            column,
        ) in FIELDS.items():

            filename = FILES[
                site
            ][family]

            path = root / filename

            if not path.is_file():
                raise FileNotFoundError(
                    path
                )

            columns = header(
                path
            )

            required = {
                *KEY,
                column,
            }

            if not required.issubset(
                columns
            ):
                raise ValueError(
                    f"{site}/{feature}: "
                    "missing required source columns"
                )

            present_times = [
                candidate
                for candidate in TIME
                if candidate in columns
            ]

            if len(present_times) > 1:
                raise ValueError(
                    f"{site}/{feature}: "
                    "two possible timestamp columns; "
                    "manual review required"
                )

            time_column = (
                present_times[0]
                if present_times
                else None
            )

            mapping[
                "sites"
            ][site][feature] = {
                "file": filename,
                "column": column,
                "time_column": time_column,
            }

    return mapping


# ============================================================
# 6. VALIDATE SOURCE MAPPING
# ============================================================

def read_mapping(
    path,
    roots,
):

    mapping = json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )

    if (
        mapping.get("version") != "stage5b1-2"
        or set(
            mapping.get(
                "sites",
                {},
            )
        ) != set(SITES)
    ):
        raise ValueError(
            "Invalid mapping version or sites"
        )

    approved = {}

    for site, features in mapping[
        "sites"
    ].items():

        if set(features) != set(
            FEATURES
        ):
            raise ValueError(
                f"{site}: feature set mismatch"
            )

        approved[site] = {}

        root = roots[
            site
        ].resolve()

        for feature, spec in features.items():

            filename = spec.get(
                "file"
            )

            column = spec.get(
                "column"
            )

            time_column = spec.get(
                "time_column"
            )

            if (
                not isinstance(
                    filename,
                    str,
                )
                or not filename
                or not isinstance(
                    column,
                    str,
                )
                or not column
            ):
                raise ValueError(
                    f"Unreviewed mapping: {site}/{feature}"
                )

            if (
                time_column is not None
                and time_column not in TIME
            ):
                raise ValueError(
                    f"Invalid timestamp mapping: "
                    f"{site}/{feature}"
                )

            source_path = (
                root / filename
            ).resolve()

            if (
                not source_path.is_relative_to(
                    root
                )
                or not source_path.is_file()
            ):
                raise ValueError(
                    f"Invalid source path: {source_path}"
                )

            columns = set(
                header(
                    source_path
                )
            )

            required = {
                *KEY,
                column,
            }

            if time_column:
                required.add(
                    time_column
                )

            if not required.issubset(
                columns
            ):
                raise ValueError(
                    f"{site}/{feature}: missing "
                    f"{required - columns}"
                )

            if (
                feature == "care_setting"
                and column != "ordering_mode"
            ):
                raise ValueError(
                    "Only audited ordering_mode "
                    "is supported for care_setting"
                )

            if (
                feature == "adi_raw"
                and column != "adi_score"
            ):
                raise ValueError(
                    "adi_state_rank cannot be "
                    "substituted for adi_score"
                )

            approved[
                site
            ][feature] = {
                "path": source_path,
                "column": column,
                "time_column": time_column,
            }

    return approved


# ============================================================
# 7. CLINICAL VALUE VALIDATION
# ============================================================

def clean(
    feature,
    value,
):
    raw = str(value).strip()
    normalized = norm(raw)

    if normalized in NULL:
        return None

    if feature == "age_category":
        # Preserve the reported category rather than infer exact age.
        return normalized

    if feature == "gender_source_code":

        if normalized not in (
            "0",
            "1",
        ):
            raise ValueError(
                f"Unexpected gender code: {raw!r}"
            )

        return normalized

    if feature == "adi_raw":

        try:
            value = float(
                raw
            )

        except ValueError as exc:
            raise ValueError(
                f"Non-numeric adi_score: {raw!r}"
            ) from exc

        if (
            not math.isfinite(value)
            or not 1 <= value <= 100
        ):
            raise ValueError(
                f"ADI outside 1..100: {raw!r}"
            )

        return f"{value:g}"

    if feature == "care_setting":

        mode = normalized.replace(
            "_",
            " ",
        )

        if mode in (
            "inpatient",
            "in patient",
        ):
            return "inpatient"

        if mode in (
            "outpatient",
            "out patient",
        ):
            return "outpatient"

        if mode == "unknown":
            return None

        raise ValueError(
            f"Unknown ordering_mode: {raw!r}"
        )

    raise ValueError(
        f"Unknown feature: {feature}"
    )


# ============================================================
# 8. SCAN INDIVIDUAL CLINICAL SOURCE
# ============================================================

def feature_scan(
    site,
    feature,
    spec,
    index,
    chunksize,
):

    path = spec["path"]

    column = spec[
        "column"
    ]

    time_column = spec[
        "time_column"
    ]

    usecols = list(
        dict.fromkeys(
            [
                *KEY,
                *(
                    [time_column]
                    if time_column
                    else []
                ),
                column,
            ]
        )
    )

    values = defaultdict(
        set
    )

    linked = set()

    counts = Counter()

    invalid_examples = []

    for chunk in pd.read_csv(
        path,
        usecols=usecols,
        dtype=str,
        keep_default_na=False,
        na_filter=False,
        chunksize=chunksize,
    ):

        counts[
            "raw_rows"
        ] += len(chunk)

        for row_values in chunk.itertuples(
            index=False,
            name=None,
        ):

            record = dict(
                zip(
                    usecols,
                    row_values,
                )
            )

            key = tuple(
                record[field].strip()
                for field in KEY
            )

            expected = index.get(
                key
            )

            if expected is None:
                continue

            counts[
                "linked_rows"
            ] += 1

            # Timestamp verification is performed only when
            # the source provides an index-culture timestamp.
            if time_column is not None:

                actual = canon(
                    record[time_column]
                )

                if actual != expected[1]:
                    raise ValueError(
                        f"{site}/{feature}: "
                        "linked source timestamp differs "
                        "from eligible index culture"
                    )

            linked.add(
                key
            )

            try:
                value = clean(
                    feature,
                    record[column],
                )

            except ValueError as exc:

                counts[
                    "invalid_source_values"
                ] += 1

                if len(invalid_examples) < 5:
                    invalid_examples.append(
                        str(exc)
                    )

                continue

            if value is not None:
                values[
                    key
                ].add(value)

    # Fail on unexpected raw clinical categories instead
    # of silently converting them to missing.
    if counts[
        "invalid_source_values"
    ]:
        raise ValueError(
            f"{site}/{feature}: "
            f"{counts['invalid_source_values']} "
            "invalid clinical values. "
            f"Examples: {invalid_examples}"
        )

    output = {}

    for key in index:

        candidates = values.get(
            key,
            set(),
        )

        if len(candidates) > 1:
            status = "conflict"
            value = ""

        elif len(candidates) == 1:
            status = "observed"
            value = next(
                iter(candidates)
            )

        elif key in linked:
            status = "source_value_missing"
            value = ""

        else:
            status = "no_linked_source_record"
            value = ""

        output[key] = (
            value,
            status,
        )

        counts[
            status
        ] += 1

    states = (
        "observed",
        "conflict",
        "source_value_missing",
        "no_linked_source_record",
    )

    if sum(
        counts[state]
        for state in states
    ) != len(index):
        raise AssertionError(
            f"{site}/{feature}: "
            "episode denominator mismatch"
        )

    report = {
        "site": site,
        "feature": feature,
        "source_file": str(path),
        "source_column": column,
        "linkage_method": (
            "episode_key_plus_timestamp"
            if time_column
            else "episode_key_only"
        ),
        "sha256": digest(path),
        "eligible_episodes": len(index),
        **{
            state: int(
                counts[state]
            )
            for state in (
                *states,
                "raw_rows",
                "linked_rows",
                "invalid_source_values",
            )
        },
    }

    return output, report


# ============================================================
# 9. BUILD FINAL BASELINE CLINICAL TABLE
# ============================================================

def build(
    roots,
    opportunities,
    mapping_path,
    out,
    chunksize,
    strict=True,
):

    approved = read_mapping(
        mapping_path,
        roots,
    )

    index, baseline = index_load(
        opportunities,
        strict=strict,
    )

    out.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        out / "baseline_clinical_features.csv"
    )

    audit_path = (
        out / "baseline_feature_audit.json"
    )

    if (
        output_path.exists()
        or audit_path.exists()
    ):
        raise FileExistsError(
            "Stage 5B.1 output already exists. "
            "Use a new --out directory."
        )

    results = {
        site: {}
        for site in SITES
    }

    reports = []

    for site in SITES:

        for feature in FEATURES:

            values, report = feature_scan(
                site=site,
                feature=feature,
                spec=approved[site][feature],
                index=index[site],
                chunksize=chunksize,
            )

            results[
                site
            ][feature] = values

            reports.append(
                report
            )

            print(
                f"{site}/{feature}: "
                f"observed={report['observed']:,}, "
                f"conflict={report['conflict']:,}, "
                f"missing={report['source_value_missing']:,}, "
                f"no_link={report['no_linked_source_record']:,}",
                flush=True,
            )

    columns = [
        "source_site",
        *KEY,
        "order_time_jittered",
    ]

    for feature in FEATURES:

        columns.extend(
            (
                feature,
                f"{feature}_status",
            )
        )

    temporary_path = None

    try:

        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=out,
            prefix=".stage5b1_",
            suffix=".csv",
            delete=False,
        ) as handle:

            temporary_path = Path(
                handle.name
            )

            writer = csv.DictWriter(
                handle,
                fieldnames=columns,
            )

            writer.writeheader()

            written = Counter()

            for site in SITES:

                for key, (
                    stamp,
                    canonical,
                ) in index[site].items():

                    row = {
                        "source_site": site,
                        **dict(
                            zip(
                                KEY,
                                key,
                            )
                        ),
                        "order_time_jittered": stamp,
                    }

                    for feature in FEATURES:

                        value, status = results[
                            site
                        ][feature][key]

                        row[feature] = value

                        row[
                            f"{feature}_status"
                        ] = status

                    writer.writerow(
                        row
                    )

                    written[
                        site
                    ] += 1

        if (
            strict
            and dict(written) != SITES
        ):
            raise ValueError(
                f"Output population mismatch: {written}"
            )

        os.replace(
            temporary_path,
            output_path,
        )

        temporary_path = None

        audit_path.write_text(
            json.dumps(
                {
                    "stage": "5B.1",
                    "status": (
                        "constructed_pending_scientific_review"
                    ),
                    "baseline": baseline,
                    "written_episodes": dict(written),
                    "features": reports,
                    "limitations": [
                        (
                            "Episode-key-only linkage is used "
                            "where source timestamps are unavailable."
                        ),
                        (
                            "Conflicting values are not "
                            "arbitrarily resolved."
                        ),
                        (
                            "ADI score is retained as a "
                            "site-specific raw variable."
                        ),
                        (
                            "Gender 0/1 source codes "
                            "are not decoded."
                        ),
                        (
                            "Index order time is not necessarily "
                            "the laboratory AST decision time."
                        ),
                    ],
                },
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )

    finally:

        if temporary_path is not None:
            temporary_path.unlink(
                missing_ok=True
            )

    print(
        "\nSTAGE 5B.1 CONSTRUCTION COMPLETE"
    )

    print(
        f"Feature file: {output_path}"
    )

    print(
        f"Audit report: {audit_path}"
    )


# ============================================================
# 10. SELF-TESTS
# ============================================================

def self_test():

    assert canon(
        "2009-09-03 08:51:00"
    ) == canon(
        "2009-09-03T08:51:00"
    )

    assert canon(
        "2009-09-03T08:51:00Z"
    ) == canon(
        "2009-09-03 10:51:00+02:00"
    )

    assert canon(
        "2009-09-03 08:51:00"
    ) != canon(
        "2009-09-03T08:51:00Z"
    )

    assert clean(
        "age_category",
        "above 90",
    ) == "above 90"

    assert clean(
        "gender_source_code",
        "0",
    ) == "0"

    assert clean(
        "care_setting",
        "outpatient",
    ) == "outpatient"

    assert clean(
        "adi_raw",
        "80.0",
    ) == "80"

    # Test key-only linkage and duplicate handling.
    with tempfile.TemporaryDirectory() as folder:

        root = Path(
            folder
        )

        source = (
            root / "demographics.csv"
        )

        source.write_text(
            "anon_id,pat_enc_csn_id_coded,"
            "order_proc_id_coded,age\n"
            "a,b,c,above 90\n"
            "a,b,c,above 90\n"
            "a,b,d,45\n",
            encoding="utf-8",
        )

        index = {
            ("a", "b", "c"): (
                "2009-09-03 08:51:00",
                canon(
                    "2009-09-03 08:51:00"
                ),
            ),
        }

        values, report = feature_scan(
            site="stanford",
            feature="age_category",
            spec={
                "path": source,
                "column": "age",
                "time_column": None,
            },
            index=index,
            chunksize=2,
        )

        assert values[
            ("a", "b", "c")
        ] == (
            "above 90",
            "observed",
        )

        assert report[
            "linked_rows"
        ] == 2

        # Two inconsistent values for one episode
        # must be flagged, never silently selected.
        source.write_text(
            "anon_id,pat_enc_csn_id_coded,"
            "order_proc_id_coded,age\n"
            "a,b,c,45\n"
            "a,b,c,above 90\n",
            encoding="utf-8",
        )

        values, report = feature_scan(
            site="stanford",
            feature="age_category",
            spec={
                "path": source,
                "column": "age",
                "time_column": None,
            },
            index=index,
            chunksize=2,
        )

        assert values[
            ("a", "b", "c")
        ] == (
            "",
            "conflict",
        )

    print(
        "STAGE 5B.1 SELF-TESTS: PASSED"
    )


# ============================================================
# 11. COMMAND-LINE INTERFACE
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Stage 5B.1 baseline clinical covariates"
        )
    )

    modes = parser.add_mutually_exclusive_group(
        required=True
    )

    modes.add_argument(
        "--self-test",
        action="store_true",
    )

    modes.add_argument(
        "--make-mapping",
        action="store_true",
    )

    modes.add_argument(
        "--build",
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
        "--mapping",
        type=Path,
        default=Path(
            "reports/audit/step05b1/"
            "source_mapping_reviewed.json"
        ),
    )

    parser.add_argument(
        "--out",
        type=Path,
        default=Path(
            "reports/audit/step05b1"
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

    if args.chunk_size <= 0:
        parser.error(
            "--chunk-size must be positive"
        )

    roots = {
        site: getattr(
            args,
            site,
        )
        for site in SITES
    }

    if any(
        value is None
        for value in roots.values()
    ):
        parser.error(
            "Provide --stanford, --ecuh and --utsw"
        )

    if args.make_mapping:

        mapping = make_mapping(
            roots
        )

        args.mapping.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        if args.mapping.exists():
            raise FileExistsError(
                f"Mapping exists: {args.mapping}"
            )

        args.mapping.write_text(
            json.dumps(
                mapping,
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )

        print(
            f"MAPPING CREATED: {args.mapping}"
        )

        for site in SITES:
            for feature, spec in mapping[
                "sites"
            ][site].items():
                print(
                    site,
                    feature,
                    spec,
                )

        return

    build(
        roots=roots,
        opportunities=args.opportunities,
        mapping_path=args.mapping,
        out=args.out,
        chunksize=args.chunk_size,
    )


if __name__ == "__main__":
    main()
