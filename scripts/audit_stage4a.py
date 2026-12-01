
"""Stage 4A: ARMD procedure, nursing-home and resistance audit."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


KEY = (
    "anon_id",
    "pat_enc_csn_id_coded",
    "order_proc_id_coded",
)

EXPECTED = {
    "stanford": 61364,
    "ecuh": 56136,
    "utsw": 39294,
}

NULL = {
    "", "null", "none", "nan",
    "n/a", "na", "<na>", "<null>",
}

SCHEMAS = {
    "prior_procedures": (
        "procedure_description",
        "procedure_time_to_culturetime",
    ),
    "nursing_home_visits": (
        "nursing_home_visit_culture",
        None,
    ),
    "microbial_resistance": (
        "organism",
        "resistant_time_to_culturetime",
    ),
}


def normalise(value):
    return str(value).strip().casefold()


def classify_numeric(series):
    raw = (
        series.astype(str)
        .str.strip()
        .str.casefold()
    )

    missing = raw.isin(NULL).to_numpy()

    values = pd.to_numeric(
        raw, errors="coerce"
    ).to_numpy(dtype=float)

    finite = np.isfinite(values)

    integer = (
        finite
        & (
            values == np.floor(
                np.where(finite, values, 0)
            )
        )
    )

    return values, {
        "missing": missing,
        "invalid": ~missing & ~integer,
        "positive": integer & (values > 0),
        "zero": integer & (values == 0),
        "negative": integer & (values < 0),
    }


def resolve_source(root, site, name):
    # Stanford uses 'priorprocedures'.
    suffix = (
        "priorprocedures"
        if site == "stanford"
        and name == "prior_procedures"
        else name
    )

    matches = [
        path
        for path in root.rglob(
            f"*{suffix}.csv"
        )
        if path.is_file()
        and "microbiology_culture" in path.name
    ]

    if len(matches) != 1:
        raise ValueError(
            f"{site}/{name}: expected one "
            f"source file; found {matches}"
        )

    return matches[0]


def matching_times(source, expected):
    result = np.asarray(
        source == expected,
        dtype=bool,
    ).copy()

    idx = np.flatnonzero(~result)

    if len(idx):
        a = pd.to_datetime(
            source[idx],
            utc=True,
            errors="coerce",
            format="mixed",
        )

        b = pd.to_datetime(
            expected[idx],
            utc=True,
            errors="coerce",
            format="mixed",
        )

        result[idx] = np.asarray(
            a.notna()
            & b.notna()
            & (a == b),
            dtype=bool,
        )

    return result


def load_population(path, chunk_size):
    records = {
        site: {}
        for site in EXPECTED
    }

    row_count = 0
    observed = 0
    drugs = set()

    required = [
        "source_site",
        *KEY,
        "order_time_jittered",
        "antibiotic",
        "is_eligible",
        "ast_observed",
    ]

    for chunk in pd.read_csv(
        path,
        usecols=required,
        dtype=str,
        keep_default_na=False,
        na_filter=False,
        chunksize=chunk_size,
    ):
        row_count += len(chunk)

        if not chunk[
            "is_eligible"
        ].eq("1").all():
            raise ValueError(
                "Unexpected noneligible opportunity"
            )

        if not chunk[
            "ast_observed"
        ].isin(["0", "1"]).all():
            raise ValueError(
                "Invalid AST observation indicator"
            )

        observed += int(
            chunk["ast_observed"].eq("1").sum()
        )

        drugs.update(
            chunk["antibiotic"]
            .str.strip()
            .str.casefold()
        )

        for row in chunk[
            [
                "source_site",
                *KEY,
                "order_time_jittered",
            ]
        ].drop_duplicates().itertuples(
            index=False, name=None
        ):
            site = row[0]

            if site not in records:
                raise ValueError(
                    f"Unknown site: {site}"
                )

            key = tuple(
                value.strip()
                for value in row[1:4]
            )

            stamp = row[4].strip()

            if any(
                normalise(x) in NULL
                for x in (*key, stamp)
            ):
                raise ValueError(
                    "Missing episode identifier/time"
                )

            previous = records[
                site
            ].setdefault(key, stamp)

            if previous != stamp:
                raise ValueError(
                    "Episode key timestamp conflict"
                )

    if (
        row_count,
        observed,
        len(drugs),
    ) != (
        4850020,
        2475967,
        42,
    ):
        raise ValueError(
            "Eligible opportunity baseline mismatch"
        )

    if {
        site: len(data)
        for site, data in records.items()
    } != EXPECTED:
        raise ValueError(
            "Episode counts changed"
        )

    return records


def audit_source(
    site,
    root,
    name,
    episodes,
    chunk_size,
):
    path = resolve_source(
        root, site, name
    )

    columns = pd.read_csv(
        path, nrows=0
    ).columns.tolist()

    time_column = next(
        (
            col
            for col in (
                "order_time_jittered_utc",
                "order_time_jittered",
            )
            if col in columns
        ),
        None,
    )

    label, offset = SCHEMAS[name]

    required = [
        *KEY,
        time_column,
        label,
    ]

    if offset:
        required.append(offset)

    if name == "microbial_resistance":
        required.append("antibiotic")

    if (
        time_column is None
        or not set(required).issubset(columns)
    ):
        raise ValueError(
            f"Invalid schema: {site}/{name}"
        )

    keys = list(episodes)

    lookup = pd.MultiIndex.from_tuples(
        keys, names=KEY
    )

    times = np.array(
        [episodes[key] for key in keys],
        dtype=object,
    )

    states = (
        "row",
        "named",
        "pre",
        "pre_90",
        "pre_365",
        "same_day",
        "post",
        "missing_numeric",
        "invalid_numeric",
        "count_zero",
        "count_positive",
        "count_negative",
        "count_conflict",
        "pair_complete_pre",
        "pair_incomplete",
    )

    flags = {
        name: np.zeros(
            len(keys), dtype=bool
        )
        for name in states
    }

    first_count = np.full(
        len(keys), np.nan
    )

    counts = Counter()
    labels = Counter()

    for chunk in pd.read_csv(
        path,
        usecols=required,
        dtype=str,
        keep_default_na=False,
        na_filter=False,
        chunksize=chunk_size,
    ):
        counts["raw_rows"] += len(chunk)

        for col in KEY:
            chunk[col] = (
                chunk[col].str.strip()
            )

        index = pd.MultiIndex.from_frame(
            chunk[list(KEY)]
        )

        positions = lookup.get_indexer(
            index
        )

        linked = positions >= 0

        counts["key_matched_rows"] += int(
            linked.sum()
        )

        if not linked.any():
            continue

        matched = chunk.loc[linked]
        ids = positions[linked]

        matches = matching_times(
            matched[time_column]
            .str.strip()
            .to_numpy(),
            times[ids],
        )

        if not matches.all():
            raise ValueError(
                f"Timestamp mismatch in {site}/{name}"
            )

        flags["row"][ids] = True
        counts["linked_rows"] += len(ids)

        raw_label = (
            matched[label]
            .str.strip()
            .str.casefold()
        )

        named = ~raw_label.isin(
            NULL
        ).to_numpy()

        flags["named"][
            ids[named]
        ] = True

        labels.update(
            raw_label[named]
            .value_counts()
            .to_dict()
        )

        if name == "nursing_home_visits":
            values, groups = classify_numeric(
                matched[label]
            )

            for kind, target in (
                ("zero", "count_zero"),
                ("positive", "count_positive"),
                ("negative", "count_negative"),
                ("missing", "missing_numeric"),
                ("invalid", "invalid_numeric"),
            ):
                mask = groups[kind]
                flags[target][ids[mask]] = True

            valid = (
                groups["zero"]
                | groups["positive"]
            )

            for idx, value in zip(
                ids[valid],
                values[valid],
            ):
                if np.isnan(first_count[idx]):
                    first_count[idx] = value

                elif first_count[idx] != value:
                    flags[
                        "count_conflict"
                    ][idx] = True

            continue

        values, groups = classify_numeric(
            matched[offset]
        )

        for kind, target in (
            ("positive", "pre"),
            ("zero", "same_day"),
            ("negative", "post"),
            ("missing", "missing_numeric"),
            ("invalid", "invalid_numeric"),
        ):
            mask = named & groups[kind]
            flags[target][ids[mask]] = True
            counts[
                f"named_rows_{target}"
            ] += int(mask.sum())

        for days in (90, 365):
            mask = (
                named
                & groups["positive"]
                & (values <= days)
            )
            flags[
                f"pre_{days}"
            ][ids[mask]] = True

        if name == "microbial_resistance":
            drug_named = ~(
                matched["antibiotic"]
                .str.strip()
                .str.casefold()
                .isin(NULL)
                .to_numpy()
            )

            complete = named & drug_named

            flags[
                "pair_incomplete"
            ][ids[~complete]] = True

            flags[
                "pair_complete_pre"
            ][
                ids[
                    complete
                    & groups["positive"]
                ]
            ] = True

    report = {
        "site": site,
        "table": name,
        "source_file": str(path),
        "eligible_episodes": len(keys),
        **{
            f"episodes_{name}": int(
                value.sum()
            )
            for name, value in flags.items()
        },
        **dict(counts),
    }

    report[
        "episodes_without_source_row"
    ] = len(keys) - report["episodes_row"]

    profile = [
        {
            "site": site,
            "table": name,
            "raw_label": value,
            "matched_rows": count,
        }
        for value, count
        in labels.most_common(30)
    ]

    return report, profile


def self_test():
    values, classes = classify_numeric(
        pd.Series([
            "NULL",
            "0",
            "2",
            "-1",
            "3.0",
            "2.4",
            "bad",
        ])
    )

    expected = {
        "missing": 1,
        "zero": 1,
        "positive": 2,
        "negative": 1,
        "invalid": 2,
    }

    for name, count in expected.items():
        assert int(
            classes[name].sum()
        ) == count

    a = np.array([
        "2020-01-01T00:00:00Z"
    ])

    b = np.array([
        "2020-01-01 00:00:00+00:00"
    ])

    assert matching_times(a, b).all()

    print("STAGE 4A PARSER TESTS: PASSED")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__
    )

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

    for site in EXPECTED:
        parser.add_argument(
            f"--{site}",
            type=Path,
        )

    parser.add_argument(
        "--tables",
        default=",".join(SCHEMAS),
    )

    parser.add_argument(
        "--out",
        type=Path,
        default=Path(
            "reports/audit/step04a"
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
        for site in EXPECTED
    }

    if any(
        value is None
        for value in roots.values()
    ):
        parser.error(
            "All three source roots are required"
        )

    if args.chunk_size < 1:
        parser.error(
            "chunk-size must be positive"
        )

    tables = tuple(
        item.strip()
        for item in args.tables.split(",")
    )

    if (
        not tables
        or len(set(tables)) != len(tables)
        or not set(tables).issubset(SCHEMAS)
    ):
        parser.error(
            "Invalid --tables selection"
        )

    population = load_population(
        args.opportunities,
        args.chunk_size,
    )

    reports = []
    profiles = []

    for site, root in roots.items():
        for name in tables:
            report, profile = audit_source(
                site,
                root,
                name,
                population[site],
                args.chunk_size,
            )

            reports.append(report)
            profiles.extend(profile)

            print(
                f"{site:9} {name:24} "
                f"{report['episodes_row']:,}/"
                f"{report['eligible_episodes']:,} linked; "
                f"pre={report['episodes_pre']:,}; "
                f"same-day={report['episodes_same_day']:,}; "
                f"post={report['episodes_post']:,}; "
                f"count conflicts="
                f"{report['episodes_count_conflict']:,}",
                flush=True,
            )

    args.out.mkdir(
        parents=True,
        exist_ok=True,
    )

    pd.DataFrame(reports).to_csv(
        args.out / "history_audit.csv",
        index=False,
    )

    pd.DataFrame(profiles).to_csv(
        args.out / "history_label_profiles.csv",
        index=False,
    )

    manifest = {
        "episodes": EXPECTED,
        "eligible_opportunities": 4850020,
        "observed_ast": 2475967,
        "tables": list(tables),
        "limitations": [
            "No source row is not clinical absence.",
            "Positive offsets are historical candidates.",
            "Zero-day timing is unresolved.",
            "Nursing-home values are counts, not offsets.",
            "Historical resistance is not yet cleared "
            "for outcome leakage.",
        ],
    }

    (
        args.out / "manifest.json"
    ).write_text(
        json.dumps(
            manifest, indent=2
        ) + "\n",
        encoding="utf-8",
    )

    print(
        "STAGE 4A COMPLETE:",
        args.out,
    )


if __name__ == "__main__":
    main()
