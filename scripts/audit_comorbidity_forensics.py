
"""Stage 3B: comorbidity interval forensic audit.

Read-only. Preserves all validated culture episodes.
Reports no patient identifiers or culture identifiers.
"""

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

SITES = {
    "stanford": 61364,
    "ecuh": 56136,
    "utsw": 39294,
}

LINKED = {
    "stanford": 60096,
    "ecuh": 52866,
    "utsw": 36817,
}

PRE_EXPECTED = {
    "stanford": 54862,
    "ecuh": 48151,
    "utsw": 31429,
}

MISSING_EXPECTED = {
    "stanford": 0,
    "ecuh": 0,
    "utsw": 14891,
}

INVERTED_PRE_PRE_EXPECTED = {
    "stanford": 297,
    "ecuh": 4,
    "utsw": 0,
}

NULLS = {
    "",
    "null",
    "none",
    "nan",
    "na",
    "n/a",
    "<na>",
    "<null>",
}

START = "comorbidity_component_start_days_culture"
END = "comorbidity_component_end_days_culture"
LABEL = "comorbidity_component"


def offset(series: pd.Series):
    raw = (
        series.astype(str)
        .str.strip()
        .str.casefold()
    )

    missing = raw.isin(NULLS).to_numpy(
        dtype=bool
    )

    values = pd.to_numeric(
        raw,
        errors="coerce",
    ).to_numpy(dtype=float)

    finite = np.isfinite(values)

    integer = (
        finite
        & (
            values
            == np.floor(
                np.where(finite, values, 0)
            )
        )
    )

    invalid = ~missing & ~integer

    return values, missing, invalid, integer


def interval_flags(
    start: pd.Series,
    end: pd.Series,
    labels: pd.Series,
):
    a, amiss, abad, aok = offset(start)
    b, bmiss, bbad, bok = offset(end)

    named = ~(
        labels.astype(str)
        .str.strip()
        .str.casefold()
        .isin(NULLS)
        .to_numpy(dtype=bool)
    )

    # For offsets measured as days BEFORE culture,
    # an end more distant in the past than its start
    # is temporally inverted.
    inverted = (
        named
        & aok
        & bok
        & (b > a)
    )

    return {
        "named": named,
        "start_pre": named & aok & (a > 0),
        "start_same_day": named & aok & (a == 0),
        "start_future": named & aok & (a < 0),
        "start_missing": named & amiss,
        "start_invalid": named & abad,
        "end_null": named & bmiss,
        "end_before": named & bok & (b > 0),
        "end_same_day": named & bok & (b == 0),
        "end_after": named & bok & (b < 0),
        "end_invalid": named & bbad,
        "inverted_any_numeric": inverted,
        "inverted_pre_pre": (
            inverted & (a > 0) & (b > 0)
        ),
        "start_pre_end_null": (
            named & aok & (a > 0) & bmiss
        ),
        "start_pre_end_after": (
            named & aok & (a > 0)
            & bok & (b < 0)
        ),
        "start_pre_end_before": (
            named & aok & (a > 0)
            & bok & (b > 0)
        ),
    }


def load_population(
    path: Path,
    chunksize: int,
):
    data = {site: {} for site in SITES}

    rows = 0
    observed = 0
    drugs = set()

    cols = [
        "source_site",
        *KEY,
        "order_time_jittered",
        "antibiotic",
        "is_eligible",
        "ast_observed",
    ]

    for chunk in pd.read_csv(
        path,
        usecols=cols,
        dtype=str,
        keep_default_na=False,
        na_filter=False,
        chunksize=chunksize,
    ):
        rows += len(chunk)

        if (
            not chunk["is_eligible"].eq("1").all()
            or not chunk["ast_observed"]
            .isin(["0", "1"]).all()
        ):
            raise ValueError(
                "Invalid eligibility/AST flags"
            )

        observed += int(
            chunk["ast_observed"].eq("1").sum()
        )

        drugs.update(
            chunk["antibiotic"]
            .str.strip()
            .str.casefold()
            .unique()
        )

        for site, group in chunk.groupby(
            "source_site",
            sort=False,
        ):
            if site not in data:
                raise ValueError(
                    f"Unknown site: {site}"
                )

            subset = group[
                [*KEY, "order_time_jittered"]
            ].drop_duplicates()

            for record in subset.itertuples(
                index=False,
                name=None,
            ):
                key = tuple(
                    str(x).strip()
                    for x in record[:3]
                )

                stamp = str(record[3]).strip()

                if any(
                    value.casefold() in NULLS
                    for value in (*key, stamp)
                ):
                    raise ValueError(
                        "Null episode identifier or time"
                    )

                old = data[site].setdefault(
                    key,
                    stamp,
                )

                if old != stamp:
                    raise ValueError(
                        "Episode timestamp collision"
                    )

    if (
        rows,
        observed,
        len(drugs),
    ) != (
        4850020,
        2475967,
        42,
    ):
        raise ValueError(
            "Eligible opportunity baseline changed"
        )

    if {
        site: len(records)
        for site, records in data.items()
    } != SITES:
        raise ValueError(
            "Episode baseline changed"
        )

    return data


def matched_timestamps(
    source: np.ndarray,
    expected: np.ndarray,
):
    same = np.asarray(
        source == expected,
        dtype=bool,
    ).copy()

    if (~same).any():
        ix = np.flatnonzero(~same)

        a = pd.to_datetime(
            source[ix],
            utc=True,
            errors="coerce",
            format="mixed",
        )

        b = pd.to_datetime(
            expected[ix],
            utc=True,
            errors="coerce",
            format="mixed",
        )

        same[ix] = np.asarray(
            a.notna()
            & b.notna()
            & (a == b),
            dtype=bool,
        )

    return same


def inspect_site(
    site: str,
    root: Path,
    episodes: dict,
    chunksize: int,
):
    paths = list(
        root.rglob(
            "*microbiology_cultures_comorbidity.csv"
        )
    )

    if len(paths) != 1:
        raise ValueError(
            f"{site}: expected one comorbidity CSV; "
            f"found {paths}"
        )

    path = paths[0]

    columns = pd.read_csv(
        path,
        nrows=0,
    ).columns.tolist()

    time_col = next(
        (
            col for col in (
                "order_time_jittered_utc",
                "order_time_jittered",
            )
            if col in columns
        ),
        None,
    )

    selected = [
        *KEY,
        time_col,
        LABEL,
        START,
        END,
    ]

    if (
        time_col is None
        or not set(selected).issubset(columns)
    ):
        raise ValueError(
            f"Missing comorbidity schema at {site}"
        )

    keys = list(episodes)

    lookup = pd.MultiIndex.from_tuples(
        keys,
        names=KEY,
    )

    times = np.array(
        [episodes[key] for key in keys],
        dtype=object,
    )

    names = [
        "linked",
        *interval_flags(
            pd.Series(["10"]),
            pd.Series(["NULL"]),
            pd.Series(["Diabetes"]),
        ),
    ]

    state = {
        name: np.zeros(
            len(keys),
            dtype=bool,
        )
        for name in names
    }

    counts = Counter()
    inverted_labels = Counter()
    examples = []

    for chunk in pd.read_csv(
        path,
        usecols=selected,
        dtype=str,
        keep_default_na=False,
        na_filter=False,
        chunksize=chunksize,
    ):
        counts["raw_rows"] += len(chunk)

        chunk.loc[:, list(KEY)] = (
            chunk[list(KEY)].apply(
                lambda col: col.str.strip()
            )
        )

        source_keys = pd.MultiIndex.from_frame(
            chunk[list(KEY)]
        )

        ids = lookup.get_indexer(
            source_keys
        )

        mask = ids >= 0

        if not mask.any():
            continue

        matched = chunk.loc[mask]
        ids = ids[mask]

        same = matched_timestamps(
            matched[time_col]
            .str.strip()
            .to_numpy(),
            times[ids],
        )

        if not same.all():
            raise ValueError(
                f"{site}: timestamp mismatch "
                "in linked comorbidity rows"
            )

        np.logical_or.at(
            state["linked"],
            ids,
            True,
        )

        counts["matched_rows"] += len(ids)

        flags = interval_flags(
            matched[START],
            matched[END],
            matched[LABEL],
        )

        for name, flag in flags.items():
            np.logical_or.at(
                state[name],
                ids[flag],
                True,
            )

            counts[f"rows_{name}"] += int(
                flag.sum()
            )

        # No identifiers are exported.
        inverted_rows = matched.loc[
            flags["inverted_any_numeric"],
            [LABEL, START, END],
        ]

        inverted_labels.update(
            inverted_rows[LABEL]
            .str.strip()
            .str.casefold()
        )

        remaining = max(
            0,
            15 - len(examples),
        )

        if remaining:
            examples.extend(
                inverted_rows.head(remaining)
                .to_dict("records")
            )

    if int(state["linked"].sum()) != LINKED[site]:
        raise ValueError(
            f"{site}: comorbidity linkage changed"
        )

    report = {
        "site": site,
        "eligible_episodes": len(keys),
        "episodes_without_row": int(
            (~state["linked"]).sum()
        ),
        **{
            f"episodes_{name}": int(
                values.sum()
            )
            for name, values in state.items()
        },
        **dict(counts),
    }

    report["episodes_named_without_pre"] = int(
        (
            state["named"]
            & ~state["start_pre"]
        ).sum()
    )

    report["episodes_missing_start_without_pre"] = int(
        (
            state["start_missing"]
            & ~state["start_pre"]
        ).sum()
    )

    report["episodes_missing_start_also_pre"] = int(
        (
            state["start_missing"]
            & state["start_pre"]
        ).sum()
    )

    for row in examples:
        row["site"] = site

    label_rows = [
        {
            "site": site,
            "comorbidity_label": label,
            "inverted_raw_rows": count,
        }
        for label, count
        in inverted_labels.most_common()
    ]

    return report, examples, label_rows


def self_test():
    start = pd.Series([
        "10", "0", "10", "0",
        "-1", "10", "NULL",
    ])

    end = pd.Series([
        "15", "5", "-5", "-1",
        "0", "NULL", "NULL",
    ])

    flags = interval_flags(
        start,
        end,
        pd.Series(["diabetes"] * 7),
    )

    assert flags[
        "inverted_any_numeric"
    ].tolist() == [
        True, True, False, False,
        True, False, False,
    ]

    assert flags[
        "inverted_pre_pre"
    ].tolist() == [
        True, False, False, False,
        False, False, False,
    ]

    assert flags["start_pre_end_null"][5]
    assert flags["start_missing"][6]

    assert int(
        flags["start_same_day"].sum()
    ) == 2

    assert int(
        flags["start_future"].sum()
    ) == 1

    print(
        "Interval sign and missingness tests passed"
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
        "--opportunities",
        type=Path,
        default=Path(
            "reports/audit/step02/"
            "eligible_opportunities.csv"
        ),
    )

    for site in SITES:
        parser.add_argument(
            f"--{site}",
            type=Path,
        )

    parser.add_argument(
        "--out",
        type=Path,
        default=Path(
            "reports/audit/step03/"
            "comorbidity_forensics"
        ),
    )

    parser.add_argument(
        "--chunk-size",
        type=int,
        default=100_000,
    )

    args = parser.parse_args()

    if args.self_test:
        self_test()
        return

    if args.chunk_size <= 0:
        parser.error(
            "chunk-size must be positive"
        )

    if any(
        getattr(args, site) is None
        for site in SITES
    ):
        parser.error(
            "All three source roots are required"
        )

    populations = load_population(
        args.opportunities,
        args.chunk_size,
    )

    reports = []
    examples = []
    labels = []

    for site in SITES:
        report, sample, label_counts = (
            inspect_site(
                site,
                getattr(args, site),
                populations[site],
                args.chunk_size,
            )
        )

        # Reconcile the forensic audit against
        # the previous Stage 3 results.
        assert (
            report["episodes_start_pre"]
            == PRE_EXPECTED[site]
        )

        assert (
            report["episodes_start_missing"]
            == MISSING_EXPECTED[site]
        )

        assert (
            report["episodes_inverted_pre_pre"]
            == INVERTED_PRE_PRE_EXPECTED[site]
        )

        reports.append(report)
        examples.extend(sample)
        labels.extend(label_counts)

        print(
            f"{site}: "
            f"all-numeric inverted episodes "
            f"{report['episodes_inverted_any_numeric']:,}; "
            f"inverted raw rows "
            f"{report['rows_inverted_any_numeric']:,}; "
            f"missing-start without prior evidence "
            f"{report['episodes_missing_start_without_pre']:,}",
            flush=True,
        )

    args.out.mkdir(
        parents=True,
        exist_ok=True,
    )

    pd.DataFrame(reports).to_csv(
        args.out / "comorbidity_forensic_summary.csv",
        index=False,
    )

    pd.DataFrame(examples).to_csv(
        args.out / "inverted_interval_examples.csv",
        index=False,
    )

    pd.DataFrame(labels).to_csv(
        args.out / "inverted_interval_labels.csv",
        index=False,
    )

    manifest = {
        "population": SITES,
        "aggregate_baseline_reconciled": True,
        "notes": [
            "No episode identifiers are exported.",
            "Numeric end offset greater than start "
            "offset indicates temporal inversion.",
            "A future end date cannot be used as "
            "an index-time predictor.",
            "Missing source rows do not establish "
            "absence of comorbidity.",
        ],
    }

    (
        args.out / "manifest.json"
    ).write_text(
        json.dumps(
            manifest,
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )

    print(
        f"Forensic reports written: {args.out}"
    )


if __name__ == "__main__":
    main()
