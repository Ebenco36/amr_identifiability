
"""Stage 3: audited pre-culture history from ARMD (read-only).

No missing source record is recoded as a negative clinical history.
No direct AST observation or eligible denominator is reconstructed.
"""

from __future__ import annotations

import argparse
import csv
import json
import tempfile

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


# ==========================================================
# 1. VALIDATED DATA CONTRACT
# ==========================================================

KEY = (
    "anon_id",
    "pat_enc_csn_id_coded",
    "order_proc_id_coded",
)

SITES = ("stanford", "ecuh", "utsw")

EXPECTED = {
    "stanford": 61364,
    "ecuh": 56136,
    "utsw": 39294,
}

OPPORTUNITIES = 4850020
OBSERVED_AST = 2475967
ELIGIBLE_DRUGS = 42

NULL = frozenset({
    "",
    "null",
    "none",
    "nan",
    "na",
    "n/a",
    "<na>",
    "<null>",
})

TIMES = (
    "order_time_jittered_utc",
    "order_time_jittered",
)


# ==========================================================
# 2. SOURCE-SPECIFIC SCHEMAS
# ==========================================================

@dataclass(frozen=True)
class SourceSpec:
    tail: str
    label: str
    days: tuple[str, ...]
    end: str | None = None


SPECS = {
    "prior_med": SourceSpec(
        "prior_med",
        "medication_name",
        ("medication_time_to_culturetime",),
    ),

    "antibiotic_class_exposure": SourceSpec(
        "antibiotic_class_exposure",
        "antibiotic_class",
        ("time_to_culturetime",),
    ),

    "antibiotic_subtype_exposure": SourceSpec(
        "antibiotic_subtype_exposure",
        "antibiotic_subtype",
        (
            "medication_time_to_culturetime",
            "medication_time_to_cultureTime",
        ),
    ),

    "prior_infecting_organism": SourceSpec(
        "prior_infecting_organism",
        "prior_organism",
        (
            "prior_infecting_organism_days_to_culture",
            "prior_infecting_organism_days_to_culutre",
        ),
    ),

    "comorbidity": SourceSpec(
        "comorbidity",
        "comorbidity_component",
        ("comorbidity_component_start_days_culture",),
        "comorbidity_component_end_days_culture",
    ),
}

DEFAULT_TABLES = (
    "prior_med",
    "antibiotic_class_exposure",
    "antibiotic_subtype_exposure",
    "prior_infecting_organism",
)


# ==========================================================
# 3. UTILITY FUNCTIONS
# ==========================================================

def norm(s: object) -> str:
    return " ".join(
        str(s).strip().casefold().split()
    )


def header(path: Path) -> list[str]:
    with path.open(
        encoding="utf-8-sig",
        newline="",
    ) as f:
        names = next(csv.reader(f), [])

    if (
        not names
        or any(not c for c in names)
        or len(names) != len(set(names))
    ):
        raise ValueError(f"Bad CSV header: {path}")

    return names


def read_chunks(
    path: Path,
    selected: list[str],
    chunk_size: int,
):
    return pd.read_csv(
        path,
        usecols=selected,
        dtype=str,
        keep_default_na=False,
        na_filter=False,
        encoding="utf-8-sig",
        on_bad_lines="error",
        chunksize=chunk_size,
    )


def get_source(
    root: Path,
    tail: str,
) -> Path:
    """Resolve exactly one matching raw ARMD source.

    Supports Stanford's singular
    microbiology_culture_prior_infecting_organism.csv.
    """

    paths = sorted(
        p
        for p in root.rglob(f"*{tail}.csv")
        if p.is_file()
    )

    paths = [
        p
        for p in paths
        if "microbiology_culture" in p.name
    ]

    if len(paths) != 1:
        raise ValueError(
            f"Expected one {tail} source under "
            f"{root}, found {paths}"
        )

    return paths[0]


# ==========================================================
# 4. TEMPORAL OFFSET CLASSIFICATION
# ==========================================================

def number_classes(
    series: pd.Series,
):
    """Classify integer day offsets without assuming
    that zero-day events precede the culture.

    Disjoint categories:
    - missing
    - invalid
    - pre (strictly positive)
    - same_day (zero)
    - post (strictly negative)
    """

    raw = (
        series.astype(str)
        .str.strip()
        .str.casefold()
    )

    missing = raw.isin(
        NULL
    ).to_numpy(
        dtype=bool,
        copy=True,
    )

    numeric = pd.to_numeric(
        raw,
        errors="coerce",
    ).to_numpy(
        dtype=float,
    )

    finite = np.isfinite(numeric)

    integer = (
        finite
        & (
            np.floor(
                np.where(finite, numeric, 0)
            ) == numeric
        )
    )

    bad = ~missing & ~integer

    positive = integer & (numeric > 0)
    zero = integer & (numeric == 0)
    negative = integer & (numeric < 0)

    assert np.all(
        (
            missing.astype(int)
            + bad.astype(int)
            + positive.astype(int)
            + zero.astype(int)
            + negative.astype(int)
        ) == 1
    )

    return {
        "missing": missing,
        "invalid": bad,
        "pre": positive,
        "same_day": zero,
        "post": negative,
        "numeric": numeric,
    }


def timestamp_match(
    source: np.ndarray,
    target: np.ndarray,
) -> np.ndarray:
    """Accept equivalent textual timestamps, not
    genuinely different timestamps.
    """

    same = np.asarray(
        source == target,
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
            target[ix],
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


# ==========================================================
# 5. LOAD ELIGIBLE CULTURE POPULATION
# ==========================================================

def load_population(
    path: Path,
    chunk_size: int,
):
    needed = [
        "source_site",
        *KEY,
        "order_time_jittered",
        "antibiotic",
        "ast_observed",
        "is_eligible",
    ]

    if not set(needed).issubset(header(path)):
        raise ValueError(
            "Unexpected eligible-opportunity export schema"
        )

    data = {
        s: {}
        for s in SITES
    }

    n_rows = 0
    n_obs = 0
    drugs = set()

    for chunk in read_chunks(
        path,
        needed,
        chunk_size,
    ):
        n_rows += len(chunk)

        if (
            not chunk["is_eligible"].eq("1").all()
            or not chunk["ast_observed"]
            .isin(["0", "1"]).all()
        ):
            raise ValueError(
                "Invalid eligibility/AST flag"
            )

        n_obs += int(
            chunk["ast_observed"].eq("1").sum()
        )

        drugs.update(
            chunk["antibiotic"]
            .str.strip()
            .str.casefold()
            .unique()
        )

        for site, part in chunk.groupby(
            "source_site",
            sort=False,
        ):
            if site not in SITES:
                raise ValueError(
                    f"Unknown site {site!r}"
                )

            unique = part[
                [*KEY, "order_time_jittered"]
            ].drop_duplicates()

            for row in unique.itertuples(
                index=False,
                name=None,
            ):
                key = tuple(
                    str(x).strip()
                    for x in row[:3]
                )

                t = str(row[3]).strip()

                if any(
                    norm(x) in NULL
                    for x in (*key, t)
                ):
                    raise ValueError(
                        "Null episode identifier or time"
                    )

                prior = data[site].setdefault(
                    key,
                    t,
                )

                if prior != t:
                    raise ValueError(
                        "Ambiguous order ID with "
                        f"inconsistent time at {site}"
                    )

    counts = {
        s: len(data[s])
        for s in SITES
    }

    if (
        counts != EXPECTED
        or n_rows != OPPORTUNITIES
        or n_obs != OBSERVED_AST
        or len(drugs) != ELIGIBLE_DRUGS
    ):
        raise ValueError(
            "Cascade aggregate mismatch: "
            f"{counts}, {n_rows}, "
            f"{n_obs}, {len(drugs)}"
        )

    return data, {
        "episodes_by_site": counts,
        "eligible_opportunities": n_rows,
        "observed_eligible_ast": n_obs,
        "eligible_antibiotics": len(drugs),
    }


# ==========================================================
# 6. HISTORY AUDITOR
# ==========================================================

class HistoryAuditor:

    def __init__(
        self,
        path: Path,
        out: Path,
        roots: dict[str, Path],
        tables: tuple[str, ...],
        chunk_size: int,
    ):
        self.path = path
        self.out = out
        self.roots = roots
        self.tables = tables
        self.chunk_size = chunk_size

        self.reports: list[dict] = []
        self.labels: list[dict] = []

        self.status: dict[
            tuple[str, str],
            dict[str, np.ndarray],
        ] = {}

    # ======================================================
    # 7. SCAN ONE HISTORY SOURCE
    # ======================================================

    def scan(
        self,
        site: str,
        name: str,
        lookup: pd.MultiIndex,
        times: np.ndarray,
    ):
        spec = SPECS[name]

        path = get_source(
            self.roots[site],
            spec.tail,
        )

        cols = header(path)

        time_col = next(
            (x for x in TIMES if x in cols),
            None,
        )

        day_col = next(
            (x for x in spec.days if x in cols),
            None,
        )

        required = set(KEY) | {spec.label}

        if (
            time_col is None
            or day_col is None
            or not required.issubset(cols)
        ):
            raise ValueError(
                "Missing source join/time/label "
                f"columns {site}/{name}: {cols}"
            )

        if spec.end and spec.end not in cols:
            raise ValueError(
                f"Missing comorbidity end offset: {path}"
            )

        selected = [
            *KEY,
            time_col,
            spec.label,
            day_col,
        ]

        if spec.end:
            selected.append(spec.end)

        n = len(lookup)

        # One Boolean per eligible culture episode.
        # Source-table row count does not determine memory.
        bits = {
            kind: np.zeros(n, dtype=bool)
            for kind in (
                "row",
                "label",
                "pre",
                "same_day",
                "post",
                "missing_days",
                "invalid_days",
                "pre_90",
                "pre_365",
                "end_null",
                "ended_before",
                "ended_after",
                "end_same_day",
                "invalid_end",
                "inconsistent_interval",
                "pre_active_at_culture",
            )
        }

        counter = Counter()
        labels = Counter()

        # --------------------------------------------------
        # 7A. STREAM THE SOURCE
        # --------------------------------------------------

        for chunk in read_chunks(
            path,
            selected,
            self.chunk_size,
        ):
            counter["raw_source_rows"] += len(chunk)

            for col in KEY:
                chunk[col] = (
                    chunk[col].str.strip()
                )

            source_keys = pd.MultiIndex.from_frame(
                chunk[list(KEY)]
            )

            positions = lookup.get_indexer(
                source_keys
            )

            key_ok = positions >= 0

            counter["matched_order_key_rows"] += int(
                key_ok.sum()
            )

            if not key_ok.any():
                continue

            matched = chunk.loc[
                key_ok
            ]

            ix = positions[
                key_ok
            ]

            # ------------------------------------------------
            # 7B. VERIFY CULTURE TIMESTAMP
            # ------------------------------------------------

            good_time = timestamp_match(
                matched[time_col]
                .str.strip()
                .to_numpy(),
                times[ix],
            )

            counter["mismatched_timestamp_rows"] += int(
                (~good_time).sum()
            )

            matched = matched.iloc[
                np.flatnonzero(good_time)
            ]

            ix = ix[good_time]

            if len(ix) == 0:
                continue

            counter["linked_rows"] += len(ix)

            bits["row"][ix] = True

            # ------------------------------------------------
            # 7C. SEPARATE PLACEHOLDER LABELS
            # ------------------------------------------------

            label_series = (
                matched[spec.label]
                .astype(str)
                .map(norm)
            )

            label_valid = (
                ~label_series.isin(NULL)
            ).to_numpy(
                dtype=bool,
                copy=True,
            )

            bits["label"][
                ix[label_valid]
            ] = True

            label_counts = (
                label_series[label_valid]
                .value_counts()
            )

            labels.update({
                str(k): int(v)
                for k, v in label_counts.items()
            })

            # ------------------------------------------------
            # 7D. CLASSIFY EVENT TIME
            # ------------------------------------------------

            offsets = number_classes(
                matched[day_col]
            )

            for state in (
                "pre",
                "same_day",
                "post",
                "missing",
                "invalid",
            ):
                mask = (
                    offsets[state]
                    & label_valid
                )

                bitname = {
                    "missing": "missing_days",
                    "invalid": "invalid_days",
                }.get(state, state)

                bits[bitname][ix[mask]] = True

                counter[
                    f"named_rows_{bitname}"
                ] += int(mask.sum())

            # ------------------------------------------------
            # 7E. PRE-CULTURE HISTORY WINDOWS
            # ------------------------------------------------

            for window in (90, 365):
                mask = (
                    label_valid
                    & offsets["pre"]
                    & (
                        offsets["numeric"] <= window
                    )
                )

                bits[
                    f"pre_{window}"
                ][ix[mask]] = True

                counter[
                    f"named_rows_pre_{window}"
                ] += int(mask.sum())

            # ------------------------------------------------
            # 7F. SPECIAL COMORBIDITY END-DATE SEMANTICS
            # ------------------------------------------------

            if spec.end is not None:
                end = number_classes(
                    matched[spec.end]
                )

                mapping = (
                    ("missing", "end_null"),
                    ("pre", "ended_before"),
                    ("post", "ended_after"),
                    ("same_day", "end_same_day"),
                    ("invalid", "invalid_end"),
                )

                for state, bitname in mapping:
                    use = (
                        label_valid
                        & end[state]
                    )

                    bits[bitname][
                        ix[use]
                    ] = True

                    counter[
                        f"named_rows_{bitname}"
                    ] += int(use.sum())

                # Documented sign convention:
                # start > 0 => began before index culture.
                # end NULL => ongoing.
                # end < 0 => ended after index culture.
                #
                # Only classify an established pre-culture
                # start as active at culture.
                active = (
                    label_valid
                    & offsets["pre"]
                    & (
                        end["missing"]
                        | end["post"]
                    )
                )

                bits[
                    "pre_active_at_culture"
                ][ix[active]] = True

                # End cannot occur before the start.
                # Under "days before culture" coordinates,
                # end offset > start offset is inconsistent.
                inverted = (
                    label_valid
                    & offsets["pre"]
                    & end["pre"]
                    & (
                        end["numeric"]
                        > offsets["numeric"]
                    )
                )

                bits[
                    "inconsistent_interval"
                ][ix[inverted]] = True

                counter[
                    "named_rows_inconsistent_interval"
                ] += int(inverted.sum())

        # ====================================================
        # 8. FAIL BEFORE COMMITTING INVALID SCAN RESULTS
        # ====================================================

        if counter["mismatched_timestamp_rows"]:
            raise ValueError(
                "Timestamp mismatch in "
                f"{site}/{name}: "
                f"{counter['mismatched_timestamp_rows']}"
            )

        report = {
            "site": site,
            "table": name,
            "file": str(path),
            "eligible_episodes": n,

            **{
                f"episodes_{k}": int(v.sum())
                for k, v in bits.items()
            },

            **dict(counter),
        }

        report["episodes_without_row"] = (
            n - report["episodes_row"]
        )

        report["interpretation"] = (
            "No row means no linked record, "
            "not confirmed clinical absence"
        )

        self.reports.append(report)

        self.status[
            (site, name)
        ] = bits

        for val, count in labels.most_common(30):
            self.labels.append({
                "site": site,
                "table": name,
                "label": val,
                "matched_rows": count,
            })

        print(
            f"{site:9} "
            f"{name:30} "
            f"{report['episodes_row']:>7,}/{n:,} linked; "
            f"pre-culture evidence "
            f"{report['episodes_pre']:,}; "
            f"zero-day {report['episodes_same_day']:,}; "
            f"post-event {report['episodes_post']:,}",
            flush=True,
        )

    # ======================================================
    # 9. RUN ALL SELECTED HISTORY TABLES
    # ======================================================

    def run(self):
        population, contract = load_population(
            self.path,
            self.chunk_size,
        )

        self.out.mkdir(
            parents=True,
            exist_ok=True,
        )

        for site in SITES:
            keys = list(
                population[site]
            )

            lookup = (
                pd.MultiIndex.from_tuples(
                    keys,
                    names=KEY,
                )
            )

            if not lookup.is_unique:
                raise ValueError(
                    "Nonunique episode identifier: "
                    f"{site}"
                )

            times = np.asarray(
                [
                    population[site][k]
                    for k in keys
                ],
                dtype=object,
            )

            for name in self.tables:
                self.scan(
                    site,
                    name,
                    lookup,
                    times,
                )

        # --------------------------------------------------
        # 9A. EPISODE-LEVEL SOURCE REPORT
        # --------------------------------------------------

        pd.DataFrame(
            self.reports
        ).to_csv(
            self.out / "history_episode_integrity.csv",
            index=False,
        )

        pd.DataFrame(
            self.labels
        ).to_csv(
            self.out / "common_history_labels.csv",
            index=False,
        )

        # --------------------------------------------------
        # 9B. MEDICATION / CLASS OVERLAP
        # --------------------------------------------------

        comparisons = []

        for site in SITES:
            if (
                (site, "prior_med") in self.status
                and (
                    site,
                    "antibiotic_class_exposure",
                ) in self.status
            ):
                med = self.status[
                    (site, "prior_med")
                ]

                cls = self.status[
                    (
                        site,
                        "antibiotic_class_exposure",
                    )
                ]

                for col in (
                    "row",
                    "pre",
                    "pre_90",
                    "pre_365",
                ):
                    comparisons.append({
                        "site": site,
                        "basis": col,

                        "prior_med_only": int(
                            (
                                med[col]
                                & ~cls[col]
                            ).sum()
                        ),

                        "class_only": int(
                            (
                                cls[col]
                                & ~med[col]
                            ).sum()
                        ),

                        "both": int(
                            (
                                med[col]
                                & cls[col]
                            ).sum()
                        ),

                        "neither": int(
                            (
                                ~med[col]
                                & ~cls[col]
                            ).sum()
                        ),
                    })

        pd.DataFrame(
            comparisons
        ).to_csv(
            self.out / "medication_class_overlap.csv",
            index=False,
        )

        # --------------------------------------------------
        # 9C. AUDIT MANIFEST
        # --------------------------------------------------

        manifest = {
            "baseline": contract,

            "tables": list(self.tables),

            "time_rule": (
                "Positive integer offsets are earlier "
                "than culture; zero is same-day "
                "indeterminate; negative is after culture. "
                "Comorbidity NULL end may indicate ongoing."
            ),

            "limitations": [
                "No linked row is not equivalent to "
                "no prior condition or exposure.",

                "Same-day offsets are not certified "
                "pre-culture.",

                "Historical availability at the antibiotic "
                "testing decision is not established.",

                "Comorbidity NULL end has documented "
                "ongoing semantics, not missingness.",

                "Episode-level overlap does not prove "
                "prior_med and antibiotic_class_exposure "
                "are identical row-by-row.",
            ],
        }

        (
            self.out / "manifest.json"
        ).write_text(
            json.dumps(
                manifest,
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )

        return manifest


# ==========================================================
# 10. REGRESSION / SYNTHETIC TESTS
# ==========================================================

def self_test():

    x = number_classes(
        pd.Series([
            "NULL",
            "0",
            "1",
            "-2",
            "1.5",
            "xyz",
            " 365 ",
        ])
    )

    assert [
        int(x[k].sum())
        for k in (
            "missing",
            "same_day",
            "pre",
            "post",
            "invalid",
        )
    ] == [1, 1, 2, 1, 2]

    assert x["pre"][2]
    assert x["pre"][6]
    assert x["same_day"][1]

    same = timestamp_match(
        np.array([
            "2020-01-01T00:00:00Z",
            "bad",
        ]),
        np.array([
            "2020-01-01 00:00:00+00:00",
            "2020-01-01",
        ]),
    )

    assert same.tolist() == [
        True,
        False,
    ]

    assert (
        SPECS[
            "prior_infecting_organism"
        ].days[-1]
        == "prior_infecting_organism_days_to_culutre"
    )

    assert not bool(
        (
            x["pre"]
            & x["post"]
        ).any()
    )

    # ------------------------------------------------------
    # SYNTHETIC SOURCE-TABLE INTEGRATION
    # ------------------------------------------------------

    with tempfile.TemporaryDirectory() as d:
        root = Path(d)

        original = {
            "stanford": root
        }

        stamp = "2020-01-01T00:00:00Z"

        comorbidity_rows = [
            {
                "anon_id": "1",
                "pat_enc_csn_id_coded": "10",
                "order_proc_id_coded": "100",
                "order_time_jittered_utc": stamp,
                "comorbidity_component": "Diabetes",
                "comorbidity_component_start_days_culture": "90",
                "comorbidity_component_end_days_culture": "NULL",
            },
            {
                "anon_id": "1",
                "pat_enc_csn_id_coded": "10",
                "order_proc_id_coded": "100",
                "order_time_jittered_utc": stamp,
                "comorbidity_component": "Hypertension",
                "comorbidity_component_start_days_culture": "0",
                "comorbidity_component_end_days_culture": "-7",
            },
            {
                "anon_id": "2",
                "pat_enc_csn_id_coded": "20",
                "order_proc_id_coded": "200",
                "order_time_jittered_utc": stamp,
                "comorbidity_component": "NULL",
                "comorbidity_component_start_days_culture": "NULL",
                "comorbidity_component_end_days_culture": "NULL",
            },
        ]

        pd.DataFrame(
            comorbidity_rows
        ).to_csv(
            root / "microbiology_cultures_comorbidity.csv",
            index=False,
        )

        medication_rows = [
            {
                "anon_id": "1",
                "pat_enc_csn_id_coded": "10",
                "order_proc_id_coded": "100",
                "order_time_jittered_utc": stamp,
                "medication_name": "Amoxicillin",
                "medication_time_to_culturetime": "90",
            },
            {
                "anon_id": "1",
                "pat_enc_csn_id_coded": "10",
                "order_proc_id_coded": "100",
                "order_time_jittered_utc": stamp,
                "medication_name": "Ciprofloxacin",
                "medication_time_to_culturetime": "0",
            },
            {
                "anon_id": "2",
                "pat_enc_csn_id_coded": "20",
                "order_proc_id_coded": "200",
                "order_time_jittered_utc": stamp,
                "medication_name": "Metronidazole",
                "medication_time_to_culturetime": "-2",
            },
        ]

        pd.DataFrame(
            medication_rows
        ).to_csv(
            root / "microbiology_cultures_prior_med.csv",
            index=False,
        )

        auditor = HistoryAuditor(
            root / "unused.csv",
            root / "reports",
            original,
            ("comorbidity", "prior_med"),
            2,
        )

        lookup = pd.MultiIndex.from_tuples(
            [
                ("1", "10", "100"),
                ("2", "20", "200"),
            ],
            names=KEY,
        )

        times = np.array(
            [stamp, stamp],
            dtype=object,
        )

        auditor.scan(
            "stanford",
            "comorbidity",
            lookup,
            times,
        )

        auditor.scan(
            "stanford",
            "prior_med",
            lookup,
            times,
        )

        c = auditor.status[
            ("stanford", "comorbidity")
        ]

        m = auditor.status[
            ("stanford", "prior_med")
        ]

        assert c[
            "pre_active_at_culture"
        ].tolist() == [True, False]

        assert c[
            "same_day"
        ].tolist() == [True, False]

        assert m[
            "pre"
        ].tolist() == [True, False]

        assert m[
            "same_day"
        ].tolist() == [True, False]

        assert m[
            "post"
        ].tolist() == [False, True]

        # --------------------------------------------------
        # FAILURE-PATH REGRESSION:
        # TIMESTAMP MISMATCH MUST ABORT WITHOUT COMMITTING
        # --------------------------------------------------

        before = len(
            auditor.reports
        )

        wrong = times.copy()
        wrong[0] = "2021-01-01T00:00:00Z"

        try:
            auditor.scan(
                "stanford",
                "prior_med",
                lookup,
                wrong,
            )

        except ValueError as error:
            assert "Timestamp mismatch" in str(
                error
            )

        else:
            raise AssertionError(
                "Timestamp mismatch was not rejected"
            )

        assert len(
            auditor.reports
        ) == before

        # Stanford's singular filename must be supported.
        singular = (
            root
            / "microbiology_culture_prior_infecting_organism.csv"
        )

        singular.write_text(
            "test\n",
            encoding="utf8",
        )

        assert get_source(
            root,
            "prior_infecting_organism",
        ) == singular

    print(
        "Parser, temporal, timestamp and "
        "synthetic source-scan tests passed"
    )


# ==========================================================
# 11. COMMAND LINE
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
        "--tables",
        default=",".join(DEFAULT_TABLES),
        help=(
            "Comma-separated tables or 'all'. "
            "The full audit includes Stanford's "
            "approximately 206-million-row "
            "comorbidity source."
        ),
    )

    parser.add_argument(
        "--out",
        type=Path,
        default=Path(
            "reports/audit/step03/history"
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

    if args.chunk_size < 1:
        parser.error(
            "chunk-size must be positive"
        )

    roots = {}

    for site in SITES:
        value = getattr(args, site)

        if value is None:
            parser.error(
                f"--{site} is required"
            )

        roots[site] = value.resolve()

    if args.tables.strip().lower() == "all":
        tables = tuple(SPECS)

    else:
        tables = tuple(
            item.strip()
            for item in args.tables.split(",")
            if item.strip()
        )

    if (
        len(set(tables)) != len(tables)
        or not tables
        or any(
            item not in SPECS
            for item in tables
        )
    ):
        parser.error(
            "Invalid --tables. Available tables: "
            + ", ".join(SPECS)
        )

    result = HistoryAuditor(
        args.opportunities.resolve(),
        args.out.resolve(),
        roots,
        tables,
        args.chunk_size,
    ).run()

    print(
        "STAGE 3 AUDIT COMPLETED:",
        args.out,
    )

    print(
        json.dumps(
            result["baseline"],
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
