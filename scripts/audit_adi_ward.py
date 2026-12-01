
"""Stage 2D: episode-level ADI and ward integrity checks.

Reads the validated eligible-opportunity population and original
ADI/ward CSVs for all three ARMD sites.

Does not modify the source data or eligibility denominator.
"""

from __future__ import annotations

import argparse
import json
import math

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


SITES = ("stanford", "ecuh", "utsw")

KEY = (
    "anon_id",
    "pat_enc_csn_id_coded",
    "order_proc_id_coded",
)

WARD = (
    "hosp_ward_ER",
    "hosp_ward_ICU",
    "hosp_ward_IP",
    "hosp_ward_OP",
)

EXPECTED_EPISODES = {
    "stanford": 61_364,
    "ecuh": 56_136,
    "utsw": 39_294,
}

EXPECTED_OPPORTUNITIES = 4_850_020
EXPECTED_OBSERVED = 2_475_967

NULL = {
    "",
    "null",
    "none",
    "nan",
    "n/a",
    "na",
    "<na>",
    "<null>",
}


def canonical(value: object) -> str:
    return " ".join(
        str(value).strip().casefold().split()
    )


def parse_score(
    value: object,
) -> tuple[str, float | None]:

    token = canonical(value)

    if token in NULL:
        return "null", None

    try:
        score = float(token)
    except ValueError:
        return "nonnumeric", None

    if not math.isfinite(score):
        return "nonnumeric", None

    # Provisional percentile-domain check.
    # This is not proof of cross-site scale equivalence.
    if not 1 <= score <= 100:
        return "outside_provisional_1_100", score

    return "valid", score


def parse_ward(
    row: tuple[str, ...],
) -> tuple[str, int | None]:

    labels = [
        canonical(value)
        for value in row
    ]

    if any(
        value not in {"0", "1"}
        for value in labels
    ):
        return "invalid_or_null", None

    # Binary order: ER, ICU, IP, OP.
    return "valid", int(
        "".join(labels),
        2,
    )


def source_file(
    root: Path,
    tail: str,
) -> Path:

    candidates = list(
        root.rglob(
            f"*microbiology_cultures_{tail}.csv"
        )
    )

    if len(candidates) != 1:
        raise RuntimeError(
            f"Expected one source for {root}/{tail}; "
            f"found {candidates}"
        )

    return candidates[0]


def source_chunks(
    path: Path,
    selected: list[str],
    chunk_size: int,
):

    columns = pd.read_csv(
        path,
        nrows=0,
    ).columns.tolist()

    missing = set(selected) - set(columns)

    if missing:
        raise ValueError(
            f"{path} missing columns {sorted(missing)}"
        )

    return pd.read_csv(
        path,
        dtype=str,
        usecols=selected,
        keep_default_na=False,
        na_filter=False,
        chunksize=chunk_size,
    )


# ==========================================================
# 1. RECONSTRUCT VALIDATED EPISODE INDEX
# ==========================================================

def load_population(
    path: Path,
    chunk_size: int,
):

    time_col = "order_time_jittered"

    selected = [
        "source_site",
        *KEY,
        time_col,
        "ast_observed",
        "is_eligible",
        "antibiotic",
    ]

    episodes = {
        site: {}
        for site in SITES
    }

    n_rows = 0
    n_observed = 0
    drug_set = set()

    for chunk in source_chunks(
        path,
        selected,
        chunk_size,
    ):

        n_rows += len(chunk)

        if not chunk[
            "is_eligible"
        ].isin(["1"]).all():
            raise ValueError(
                "Non-eligible row in eligible-only CSV"
            )

        if not chunk[
            "ast_observed"
        ].isin(["0", "1"]).all():
            raise ValueError(
                "Unexpected ast_observed values"
            )

        n_observed += int(
            (chunk["ast_observed"] == "1").sum()
        )

        drug_set.update(
            chunk["antibiotic"]
            .str.strip()
            .str.lower()
        )

        for site, grp in chunk.groupby(
            "source_site",
            sort=False,
        ):

            if site not in SITES:
                raise ValueError(
                    f"Unrecognised site {site}"
                )

            unique = grp[
                [*KEY, time_col]
            ].drop_duplicates()

            for row in unique.itertuples(
                index=False,
                name=None,
            ):

                key = tuple(
                    str(value).strip()
                    for value in row[:3]
                )

                stamp = str(
                    row[3]
                ).strip()

                if any(
                    canonical(value) in NULL
                    for value in (*key, stamp)
                ):
                    raise ValueError(
                        "Missing culture identifier/time: "
                        f"{site}/{key}"
                    )

                previous = (
                    episodes[site].setdefault(
                        key,
                        stamp,
                    )
                )

                if previous != stamp:
                    raise ValueError(
                        "Order key/time collision: "
                        f"{site}/{key}"
                    )

    counts = {
        site: len(episodes[site])
        for site in SITES
    }

    if (
        counts != EXPECTED_EPISODES
        or n_rows != EXPECTED_OPPORTUNITIES
        or n_observed != EXPECTED_OBSERVED
        or len(drug_set) != 42
    ):
        raise ValueError(
            "Baseline mismatch: "
            f"{counts}; opportunities={n_rows}; "
            f"observed={n_observed}; "
            f"drugs={len(drug_set)}"
        )

    baseline = {
        "episodes_by_site": counts,
        "opportunities": n_rows,
        "observed_ast": n_observed,
        "eligible_antibiotics": len(drug_set),
    }

    return episodes, baseline


# ==========================================================
# 2. MATCH SOURCE ROWS TO EPISODES
# ==========================================================

def filtered_rows(
    chunk: pd.DataFrame,
    lookup: pd.MultiIndex,
    expected_times: np.ndarray,
):

    source_keys = pd.MultiIndex.from_frame(
        chunk[list(KEY)].apply(
            lambda column: column.str.strip()
        )
    )

    indices = lookup.get_indexer(
        source_keys
    )

    has_key = indices >= 0

    if not has_key.any():
        return (
            chunk.iloc[:0],
            np.array([], dtype=int),
            0,
            0,
        )

    matched = chunk.loc[
        has_key
    ]

    ids = indices[
        has_key
    ]

    time_col = (
        "order_time_jittered_utc"
        if "order_time_jittered_utc" in chunk
        else "order_time_jittered"
    )

    raw_time = (
        matched[time_col]
        .str.strip()
        .to_numpy()
    )

    target = expected_times[
        ids
    ]

    same = np.asarray(
        raw_time == target,
        dtype=bool,
    ).copy()

    # Parse only timestamps represented differently.
    if (~same).any():

        pos = np.flatnonzero(
            ~same
        )

        a = pd.to_datetime(
            raw_time[pos],
            errors="coerce",
            utc=True,
            format="mixed",
        )

        b = pd.to_datetime(
            target[pos],
            errors="coerce",
            utc=True,
            format="mixed",
        )

        same[pos] = np.asarray(
            a.notna()
            & b.notna()
            & (a == b),
            dtype=bool,
        )

    return (
        matched.iloc[
            np.flatnonzero(same)
        ],
        ids[same],
        int(has_key.sum()),
        int((~same).sum()),
    )


# ==========================================================
# 3. AUDIT ADI SCORE
# ==========================================================

def scan_adi(
    path: Path,
    lookup: pd.MultiIndex,
    expected_times: np.ndarray,
    chunk_size: int,
):

    n = len(lookup)

    seen = np.zeros(n, bool)
    null = np.zeros(n, bool)
    nonnumeric = np.zeros(n, bool)
    outside = np.zeros(n, bool)
    conflict = np.zeros(n, bool)

    first = np.full(
        n,
        np.nan,
    )

    raw_tokens = Counter()
    counts = Counter()

    header = pd.read_csv(
        path,
        nrows=0,
    ).columns

    time_col = (
        "order_time_jittered_utc"
        if "order_time_jittered_utc" in header
        else "order_time_jittered"
    )

    selected = [
        *KEY,
        time_col,
        "adi_score",
    ]

    for chunk in source_chunks(
        path,
        selected,
        chunk_size,
    ):

        counts["raw_rows"] += len(chunk)

        matched, ids, nkey, mismatch = (
            filtered_rows(
                chunk,
                lookup,
                expected_times,
            )
        )

        counts["matched_key_rows"] += nkey
        counts["timestamp_mismatch_rows"] += mismatch

        for idx, raw in zip(
            ids,
            matched["adi_score"].to_numpy(),
        ):

            idx = int(idx)
            seen[idx] = True

            kind, value = parse_score(
                raw
            )

            counts["matched_rows"] += 1

            raw_tokens[
                canonical(raw)
            ] += 1

            if kind == "null":
                null[idx] = True

            elif kind == "nonnumeric":
                nonnumeric[idx] = True

            elif kind == "outside_provisional_1_100":
                outside[idx] = True

            elif kind == "valid":

                if np.isnan(
                    first[idx]
                ):
                    first[idx] = float(value)

                elif not np.isclose(
                    first[idx],
                    float(value),
                    rtol=0,
                    atol=1e-10,
                ):
                    conflict[idx] = True

    valid = np.isfinite(
        first
    )

    clean = (
        valid
        & ~conflict
        & ~null
        & ~nonnumeric
        & ~outside
    )

    scores = first[
        valid
    ]

    summary = {
        "episodes": n,

        "episodes_with_row": int(
            seen.sum()
        ),

        "valid_numeric_any": int(
            valid.sum()
        ),

        "valid_clean": int(
            clean.sum()
        ),

        "no_valid_numeric": int(
            (~valid).sum()
        ),

        "literal_null_any": int(
            null.sum()
        ),

        "nonnumeric_any": int(
            nonnumeric.sum()
        ),

        "outside_1_100_any": int(
            outside.sum()
        ),

        "conflicting_valid_scores": int(
            conflict.sum()
        ),

        "valid_and_null": int(
            (valid & null).sum()
        ),

        "min": (
            float(scores.min())
            if len(scores)
            else None
        ),

        "median": (
            float(np.median(scores))
            if len(scores)
            else None
        ),

        "p10": (
            float(
                np.percentile(scores, 10)
            )
            if len(scores)
            else None
        ),

        "p90": (
            float(
                np.percentile(scores, 90)
            )
            if len(scores)
            else None
        ),

        "max": (
            float(scores.max())
            if len(scores)
            else None
        ),

        "score_equal_1": int(
            np.isclose(scores, 1).sum()
        ),

        **counts,
    }

    return summary, raw_tokens


# ==========================================================
# 4. AUDIT WARD INDICATORS
# ==========================================================

def scan_ward(
    path: Path,
    lookup: pd.MultiIndex,
    expected_times: np.ndarray,
    chunk_size: int,
):

    n = len(lookup)

    seen = np.zeros(n, bool)

    # Each of the 16 possible ward patterns is assigned
    # one bit. Multiple bits indicate disagreement
    # between repeated rows for the same episode.
    observed_patterns = np.zeros(
        n,
        np.uint32,
    )

    invalid = np.zeros(
        n,
        bool,
    )

    raw_tokens = {
        column: Counter()
        for column in WARD
    }

    counts = Counter()

    header = pd.read_csv(
        path,
        nrows=0,
    ).columns

    time_col = (
        "order_time_jittered_utc"
        if "order_time_jittered_utc" in header
        else "order_time_jittered"
    )

    selected = [
        *KEY,
        time_col,
        *WARD,
    ]

    for chunk in source_chunks(
        path,
        selected,
        chunk_size,
    ):

        counts["raw_rows"] += len(chunk)

        matched, ids, nkey, mismatch = (
            filtered_rows(
                chunk,
                lookup,
                expected_times,
            )
        )

        counts["matched_key_rows"] += nkey
        counts["timestamp_mismatch_rows"] += mismatch

        rows = matched[
            list(WARD)
        ].itertuples(
            index=False,
            name=None,
        )

        for idx, flags in zip(
            ids,
            rows,
        ):

            idx = int(idx)
            seen[idx] = True

            counts["matched_rows"] += 1

            for column, flag in zip(
                WARD,
                flags,
            ):
                raw_tokens[column][
                    canonical(flag)
                ] += 1

            kind, pattern = parse_ward(
                flags
            )

            if kind != "valid":
                invalid[idx] = True

            else:
                observed_patterns[idx] |= (
                    np.uint32(
                        1 << int(pattern)
                    )
                )

    pattern_rows = []

    accepted = 0
    multi = 0
    zero = 0

    for pattern in range(16):

        mask = np.uint32(
            1 << pattern
        )

        this = (
            (observed_patterns == mask)
            & ~invalid
        )

        number = int(
            this.sum()
        )

        count_flags = (
            int(pattern).bit_count()
        )

        accepted += number

        if count_flags >= 2:
            multi += number

        if count_flags == 0:
            zero += number

        pattern_rows.append({
            "pattern_ER_ICU_IP_OP": format(
                pattern,
                "04b",
            ),

            "positive_flags": count_flags,

            "episodes": number,
        })

    contradictions = sum(
        int(value).bit_count() > 1
        for value in observed_patterns
    )

    summary = {
        "episodes": n,

        "episodes_with_row": int(
            seen.sum()
        ),

        "episodes_with_valid_unambiguous_pattern": (
            accepted
        ),

        "episodes_with_2plus_positive_flags": multi,

        "episodes_with_0_positive_flags": zero,

        "episodes_with_conflicting_patterns": (
            contradictions
        ),

        "episodes_with_invalid_flag_row": int(
            invalid.sum()
        ),

        "episodes_without_accepted_pattern": (
            n - accepted
        ),

        **counts,
    }

    return summary, pattern_rows, raw_tokens


# ==========================================================
# 5. ORCHESTRATION AND REPORTING
# ==========================================================

def run(
    args: argparse.Namespace,
):

    episodes, baseline = load_population(
        args.opportunities,
        args.chunk_size,
    )

    args.out.mkdir(
        parents=True,
        exist_ok=True,
    )

    adi_rows = []
    ward_rows = []
    patterns_all = []
    raw_rows = []

    roots = (
        ("stanford", args.stanford),
        ("ecuh", args.ecuh),
        ("utsw", args.utsw),
    )

    for site, root in roots:

        keys = list(
            episodes[site]
        )

        lookup = pd.MultiIndex.from_tuples(
            keys,
            names=KEY,
        )

        times = np.array(
            [
                episodes[site][key]
                for key in keys
            ],
            dtype=object,
        )

        adi, adi_raw = scan_adi(
            source_file(
                root,
                "adi_scores",
            ),
            lookup,
            times,
            args.chunk_size,
        )

        adi_rows.append({
            "site": site,
            **adi,
        })

        for code, rows in sorted(
            adi_raw.items()
        ):
            raw_rows.append({
                "site": site,
                "table": "adi_scores",
                "field": "adi_score",
                "value": code or "<EMPTY>",
                "matched_rows": rows,
            })

        ward, patterns, ward_raw = scan_ward(
            source_file(
                root,
                "ward_info",
            ),
            lookup,
            times,
            args.chunk_size,
        )

        ward_rows.append({
            "site": site,
            **ward,
        })

        patterns_all.extend(
            {
                "site": site,
                **pattern,
            }
            for pattern in patterns
        )

        for field, counter in ward_raw.items():

            for code, rows in sorted(
                counter.items()
            ):
                raw_rows.append({
                    "site": site,
                    "table": "ward_info",
                    "field": field,
                    "value": code or "<EMPTY>",
                    "matched_rows": rows,
                })

        print(
            f"{site}: ADI valid "
            f"{adi['valid_numeric_any']:,}/"
            f"{adi['episodes']:,}; "
            f"ward multi-label "
            f"{ward['episodes_with_2plus_positive_flags']:,}; "
            f"ward conflicts "
            f"{ward['episodes_with_conflicting_patterns']:,}",
            flush=True,
        )

    reports = (
        (
            "adi_integrity.csv",
            adi_rows,
        ),

        (
            "ward_integrity.csv",
            ward_rows,
        ),

        (
            "ward_patterns.csv",
            patterns_all,
        ),

        (
            "raw_values.csv",
            raw_rows,
        ),
    )

    for name, rows in reports:

        pd.DataFrame(
            rows
        ).to_csv(
            args.out / name,
            index=False,
        )

    manifest = {
        "baseline": baseline,

        "note": (
            "ADI scale comparability and ward timing "
            "not established; results are descriptive"
        ),

        "adi_files": "original raw site CSVs",

        "ward_files": "original raw site CSVs",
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
        f"Audit written to {args.out}",
        flush=True,
    )


# ==========================================================
# 6. REGRESSION TESTS
# ==========================================================

def self_test():

    assert parse_score(
        " NULL "
    ) == ("null", None)

    assert parse_score(
        " 1.0 "
    ) == ("valid", 1.0)

    assert parse_score(
        "150"
    )[0] == "outside_provisional_1_100"

    assert parse_score(
        "inf"
    )[0] == "nonnumeric"

    assert parse_ward(
        ("0", "1", "1", "0")
    ) == ("valid", 6)

    assert parse_ward(
        ("1", "NULL", "0", "0")
    )[0] == "invalid_or_null"

    print(
        "Six parser regression tests passed"
    )


# ==========================================================
# 7. CLI
# ==========================================================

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
    )

    parser.add_argument(
        "--stanford",
        type=Path,
    )

    parser.add_argument(
        "--ecuh",
        type=Path,
    )

    parser.add_argument(
        "--utsw",
        type=Path,
    )

    parser.add_argument(
        "--out",
        type=Path,
        default=Path(
            "reports/audit/step02/adi_ward"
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

    for param in (
        "opportunities",
        "stanford",
        "ecuh",
        "utsw",
    ):

        if getattr(args, param) is None:
            parser.error(
                f"--{param.replace('_', '-')} is required"
            )

    if args.chunk_size <= 0:
        parser.error(
            "chunk-size must be positive"
        )

    run(args)


if __name__ == "__main__":
    main()
