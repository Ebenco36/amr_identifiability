
#!/usr/bin/env python3
"""Stage 6E.5: assumption-indexed boundary sensitivity, patient-cluster bootstrap.

Assumptions: binary latent target for every eligible culture, accurate S/R source
values, fixed delta and stated beta-pseudocount anchor for each zero/all event
stratum. Anchors are analysis choices, NOT empirical resistance estimates.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random

from collections import Counter, defaultdict
from pathlib import Path


# ============================================================
# 1. STUDY CONTRACT
# ============================================================

SITES = {
    "stanford": (61364, 41775, 41332),
    "ecuh": (56136, 31200, 31072),
    "utsw": (39294, 34324, 30782),
}

GROUPS = (
    "A_S",
    "A_R",
    "A_unresolved",
    "A_not_eligible",
)

KEY = (
    "source_site",
    "anon_id",
    "pat_enc_csn_id_coded",
    "order_proc_id_coded",
)

REQUIRED = set(KEY) | {
    "e_a",
    "e_k",
    "r_a_sir",
    "r_a_rs",
    "r_k_sir",
    "r_k_rs",
    "y_a_star_rs",
    "y_k_star_rs",
    "a_outcome_class",
    "k_outcome_class",
    "upstream_antibiotic",
    "target_antibiotic",
}

CLASSES = {
    "s": ("1", "1", "0"),
    "r": ("1", "1", "1"),
    "i": ("1", "0", ""),
    "conflict": ("1", "0", ""),
    "absent_sir": ("0", "0", ""),
}


# ============================================================
# 2. FILE PROVENANCE
# ============================================================

def sha256(path):
    h = hashlib.sha256()

    with path.open("rb") as f:
        for block in iter(
            lambda: f.read(1 << 20),
            b"",
        ):
            h.update(block)

    return h.hexdigest()


# ============================================================
# 3. SENSITIVITY FUNCTIONS
# ============================================================

def shift(p, delta):
    """
    Apply an odds shift to the baseline resistance risk.

    logit(p_missing) = logit(p_observed) + delta

    Boundary values 0 and 1 remain unchanged unless
    the boundary anchor is modified beforehand.
    """

    if not (
        0 <= p <= 1
        and math.isfinite(delta)
    ):
        raise ValueError(
            "invalid probability/delta"
        )

    if p in (0.0, 1.0):
        return p

    z = math.log(
        p / (1 - p)
    ) + delta

    if z >= 0:
        return 1 / (
            1 + math.exp(-z)
        )

    ez = math.exp(z)

    return ez / (
        1 + ez
    )


def risk_anchor(n, r, strength):
    """
    Boundary-adjusted reference risk.

    For zero-event or all-event observed groups:

        p_alpha = (r + alpha) / (n + 2*alpha)

    Interior observed risks remain unchanged.

    This is a sensitivity assumption, not an
    empirical estimate of missing-outcome resistance.
    """

    if not (
        n > 0
        and 0 <= r <= n
        and strength >= 0
        and math.isfinite(strength)
    ):
        raise ValueError(
            "invalid risk-anchor parameters"
        )

    if r in (0, n) and strength:
        return (
            r + strength
        ) / (
            n + 2 * strength
        )

    return r / n


# ============================================================
# 4. INPUT CONTRACT VALIDATION
# ============================================================

def check(row, line):
    """
    Validate a Stage 6E.1 culture-pair record.

    Preserve separate eligibility and observation
    indicators for ceftriaxone and meropenem.
    """

    key = tuple(
        row[c].strip()
        for c in KEY
    )

    if (
        key[0] not in SITES
        or any(not v for v in key)
    ):
        raise ValueError(
            f"line {line}: invalid key"
        )

    if (
        row["e_k"] != "1"
        or row["e_a"] not in ("0", "1")
    ):
        raise ValueError(
            f"line {line}: invalid eligibility"
        )

    if (
        row["upstream_antibiotic"]
        .strip()
        .lower()
        != "ceftriaxone"
        or row["target_antibiotic"]
        .strip()
        .lower()
        != "meropenem"
    ):
        raise ValueError(
            f"line {line}: wrong antibiotic pair"
        )

    for ab in ("a", "k"):
        cls = row[
            f"{ab}_outcome_class"
        ]

        if (
            ab == "a"
            and row["e_a"] == "0"
        ):
            if (
                cls != "not_eligible"
                or any(
                    row[v].strip()
                    for v in (
                        "r_a_sir",
                        "r_a_rs",
                        "y_a_star_rs",
                    )
                )
            ):
                raise ValueError(
                    f"line {line}: "
                    "invalid upstream ineligibility"
                )

            continue

        actual = (
            row[f"r_{ab}_sir"],
            row[f"r_{ab}_rs"],
            row[f"y_{ab}_star_rs"],
        )

        if (
            cls not in CLASSES
            or actual != CLASSES[cls]
        ):
            raise ValueError(
                f"line {line}: "
                f"inconsistent {ab} outcome"
            )

    if row["e_a"] == "0":
        group = "A_not_eligible"

    else:
        group = {
            "s": "A_S",
            "r": "A_R",
        }.get(
            row["a_outcome_class"],
            "A_unresolved",
        )

    return (
        key,
        GROUPS.index(group),
        int(row["r_k_rs"]),
        int(
            row["y_k_star_rs"] == "1"
        ),
    )


# ============================================================
# 5. COUNTING HELPERS
# ============================================================

def accumulate(dst, src):
    for i, values in enumerate(src):
        for j, value in enumerate(values):
            dst[i][j] += value


def empty():
    """
    Each group stores:

        eligible n
        resolved meropenem S/R k
        resistant meropenem r
    """

    return [
        [0, 0, 0]
        for _ in GROUPS
    ]


# ============================================================
# 6. PATTERN-MIXTURE SENSITIVITY ESTIMATOR
# ============================================================

def calculate(groups, delta, strength):
    """
    Compute the conditional sensitivity estimate.

    For each ceftriaxone group:

        observed resistance risk = r / k

    If this is exactly zero or one, optionally
    replace the reference risk with the stated
    boundary-regularised value.

    The missing-outcome risk is then obtained
    using the fixed delta odds shift.

    Groups with no resolved target observations
    remain partially unidentified.
    """

    total = sum(
        n
        for n, _, _ in groups
    )

    if not total:
        return None

    known = sum(
        r
        for _, _, r in groups
    )

    nresolved = sum(
        k
        for _, k, _ in groups
    )

    lower = float(known)
    upper = float(known)

    boundary = []
    no_support = []

    for name, (n, k, r) in zip(
        GROUPS,
        groups,
    ):
        if not (
            0 <= r <= k <= n
        ):
            raise ValueError(
                "invalid group counts"
            )

        missing_n = n - k

        if not missing_n:
            continue

        if k == 0:
            no_support.append(name)
            upper += missing_n
            continue

        if r in (0, k):
            boundary.append(name)

        p = risk_anchor(
            k,
            r,
            strength,
        )

        missing_risk = shift(
            p,
            delta,
        )

        additional_resistance = (
            missing_n * missing_risk
        )

        lower += additional_resistance
        upper += additional_resistance

    return {
        "point": (
            lower / total
            if not no_support
            else None
        ),
        "model_interval": [
            lower / total,
            upper / total,
        ],
        "worst_case_bounds": [
            known / total,
            (
                known
                + total
                - nresolved
            ) / total,
        ],
        "boundary_groups": boundary,
        "unsupported_groups": no_support,
        "eligible_n": total,
        "resolved_n": nresolved,
        "resistant_n": known,
    }


# ============================================================
# 7. BOOTSTRAP PERCENTILE
# ============================================================

def percentile(values, probability):
    xs = sorted(values)

    t = (
        len(xs) - 1
    ) * probability

    lo = math.floor(t)
    hi = math.ceil(t)

    return (
        xs[lo]
        + (
            xs[hi] - xs[lo]
        ) * (
            t - lo
        )
    )


# ============================================================
# 8. LOAD AND VALIDATE STAGE 6E.1 DATA
# ============================================================

def read_data(path, strict=True):
    totals = {
        site: Counter()
        for site in SITES
    }

    groups = {
        site: empty()
        for site in SITES
    }

    patients = {
        site: defaultdict(empty)
        for site in SITES
    }

    seen = set()

    with path.open(
        encoding="utf-8-sig",
        newline="",
    ) as handle:

        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []

        if (
            len(fields) != len(set(fields))
            or not REQUIRED.issubset(fields)
        ):
            raise ValueError(
                "invalid schema: missing "
                f"{sorted(REQUIRED - set(fields))}"
            )

        for line, row in enumerate(
            reader,
            2,
        ):
            if (
                None in row
                or any(
                    x is None
                    for x in row.values()
                )
            ):
                raise ValueError(
                    f"line {line}: malformed CSV"
                )

            key, g, k, r = check(
                row,
                line,
            )

            if key in seen:
                raise ValueError(
                    f"line {line}: "
                    "duplicate culture episode"
                )

            seen.add(key)

            site = key[0]

            for target in (
                groups[site][g],
                patients[site][key[1]][g],
            ):
                target[0] += 1
                target[1] += k
                target[2] += r

            totals[site][
                "eligible"
            ] += 1

            totals[site][
                "resolved"
            ] += k

            totals[site][
                "joint"
            ] += (
                k
                * int(
                    row["r_a_rs"] == "1"
                )
            )

    if strict:
        for site, required in SITES.items():

            actual = (
                totals[site]["eligible"],
                totals[site]["resolved"],
                totals[site]["joint"],
            )

            if actual != required:
                raise ValueError(
                    f"{site}: population mismatch "
                    f"{actual} != {required}"
                )

    return groups, patients, totals


# ============================================================
# 9. PATIENT-CLUSTERED BOOTSTRAP
# ============================================================

def evaluate(
    path,
    deltas,
    strengths,
    bootstraps,
    seed,
    strict=True,
):
    """
    Resample patients within each institution.

    All culture episodes belonging to a sampled
    patient enter the bootstrap sample together.

    For each fixed (delta, alpha), compute a
    conditional sensitivity estimate and its
    percentile sampling interval.
    """

    groups, patients, totals = read_data(
        path,
        strict,
    )

    rng = random.Random(seed)

    outputs = []

    for site in SITES:

        people = list(
            patients[site].values()
        )

        if not people:
            if strict:
                raise ValueError(
                    f"{site}: no patients"
                )

            continue

        conditions = [
            (d, a)
            for a in strengths
            for d in deltas
        ]

        draws = {
            condition: []
            for condition in conditions
        }

        failures = Counter()

        for _ in range(bootstraps):

            sample = empty()

            for _ in range(len(people)):

                subject = people[
                    rng.randrange(
                        len(people)
                    )
                ]

                accumulate(
                    sample,
                    subject,
                )

            for condition in conditions:

                result = calculate(
                    sample,
                    *condition,
                )

                if (
                    result is None
                    or result["point"] is None
                ):
                    failures[
                        condition
                    ] += 1

                else:
                    draws[
                        condition
                    ].append(
                        result["point"]
                    )

        for delta, strength in conditions:

            fitted = calculate(
                groups[site],
                delta,
                strength,
            )

            samples = draws[
                (delta, strength)
            ]

            if (
                len(samples) == bootstraps
                and bootstraps >= 20
                and fitted["point"] is not None
            ):
                ci = [
                    percentile(
                        samples,
                        0.025,
                    ),
                    percentile(
                        samples,
                        0.975,
                    ),
                ]

            else:
                ci = None

            outputs.append({
                "site": site,
                "delta": delta,
                "boundary_pseudocount_per_category": (
                    strength
                ),
                **fitted,
                "bootstrap_samples": len(samples),
                "bootstrap_failures": failures[
                    (delta, strength)
                ],
                "fixed_assumption_cluster_bootstrap_95": (
                    ci
                ),
            })

    return {
        "stage": "6E.5",
        "status": (
            "conditional_boundary_sensitivity_"
            "not_recoverability"
        ),
        "input_sha256": sha256(path),
        "seed": seed,
        "bootstraps": bootstraps,
        "delta_grid": deltas,
        "boundary_pseudocount_grid": strengths,
        "site_counts": {
            site: dict(values)
            for site, values in totals.items()
        },
        "scenarios": outputs,
        "cautions": [
            (
                "Pseudocounts are imposed ONLY on "
                "zero/all-event observed cells; "
                "not empirically identified priors."
            ),
            (
                "Even strength zero is a strong "
                "plug-in boundary assumption."
            ),
            (
                "Fixed-assumption bootstrap intervals "
                "exclude uncertainty in delta "
                "and anchor selection."
            ),
            (
                "Zero-observed-result groups yield "
                "intervals, not estimated point "
                "probabilities."
            ),
            (
                "Source outcome validity and binary "
                "target definition remain provisional."
            ),
            (
                "Results do not establish MAR or "
                "recoverability under the full M1 graph."
            ),
        ],
    }


# ============================================================
# 10. SYNTHETIC SELF-TESTS
# ============================================================

def self_test():

    assert abs(
        shift(
            0.5,
            math.log(3),
        ) - 0.75
    ) < 1e-12

    assert risk_anchor(
        100, 0, 0
    ) == 0

    assert abs(
        risk_anchor(
            100, 0, 0.5
        ) - (0.5 / 101)
    ) < 1e-12

    assert (
        risk_anchor(100, 0, 1)
        > risk_anchor(100, 0, 0.5)
        > 0
    )

    assert calculate(
        [
            [10, 5, 0],
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 0],
        ],
        0,
        0,
    )["point"] == 0

    assert calculate(
        [
            [10, 5, 0],
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 0],
        ],
        0,
        1,
    )["point"] > 0

    assert calculate(
        [
            [10, 0, 0],
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 0],
        ],
        0,
        1,
    )["point"] is None

    assert calculate(
        [
            [10, 0, 0],
            [0, 0, 0],
            [0, 0, 0],
            [0, 0, 0],
        ],
        0,
        1,
    )["model_interval"] == [
        0.0,
        1.0,
    ]

    import tempfile

    with tempfile.TemporaryDirectory() as folder:

        path = (
            Path(folder) / "input.csv"
        )

        cols = sorted(REQUIRED)

        with path.open(
            "w",
            newline="",
        ) as handle:

            writer = csv.DictWriter(
                handle,
                fieldnames=cols,
            )

            writer.writeheader()

            for i in range(50):

                a = CLASSES["s"]

                target_class = (
                    "r"
                    if i % 7 == 0
                    else (
                        "s"
                        if i % 7 < 4
                        else "absent_sir"
                    )
                )

                k = CLASSES[
                    target_class
                ]

                writer.writerow({
                    "source_site": "stanford",
                    "anon_id": f"p{i // 2}",
                    "pat_enc_csn_id_coded": f"e{i}",
                    "order_proc_id_coded": f"c{i}",
                    "e_a": "1",
                    "e_k": "1",
                    "r_a_sir": a[0],
                    "r_a_rs": a[1],
                    "y_a_star_rs": a[2],
                    "a_outcome_class": "s",
                    "r_k_sir": k[0],
                    "r_k_rs": k[1],
                    "y_k_star_rs": k[2],
                    "k_outcome_class": target_class,
                    "upstream_antibiotic": "ceftriaxone",
                    "target_antibiotic": "meropenem",
                })

        result = evaluate(
            path,
            [-1, 0, 1],
            [0, 0.5, 1],
            25,
            42,
            False,
        )

        assert len(
            result["scenarios"]
        ) == 9

        assert all(
            item[
                "fixed_assumption_cluster_bootstrap_95"
            ]
            for item in result["scenarios"]
        )

    print(
        "STAGE 6E.5 SELF-TESTS: PASSED"
    )


# ============================================================
# 11. COMMAND-LINE INTERFACE
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--self-test",
        action="store_true",
    )

    parser.add_argument(
        "--pairs",
        type=Path,
        default=Path(
            "reports/audit/step06e1_v1/"
            "eligible_target_pair_episodes.csv"
        ),
    )

    parser.add_argument(
        "--out",
        type=Path,
        default=Path(
            "reports/audit/step06e5_v1"
        ),
    )

    parser.add_argument(
        "--bootstraps",
        type=int,
        default=200,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=20261102,
    )

    parser.add_argument(
        "--delta",
        type=float,
        nargs="+",
        default=[
            -2,
            -1,
            0,
            1,
            2,
        ],
    )

    parser.add_argument(
        "--boundary-strength",
        type=float,
        nargs="+",
        default=[
            0,
            0.5,
            1,
            2,
        ],
    )

    parser.add_argument(
        "--no-strict",
        action="store_true",
        help=(
            "Synthetic debug only"
        ),
    )

    args = parser.parse_args()

    if args.self_test:
        return self_test()

    if (
        args.bootstraps < 20
        or any(
            not math.isfinite(d)
            or abs(d) > 100
            for d in args.delta
        )
        or any(
            not math.isfinite(a)
            or a < 0
            for a in args.boundary_strength
        )
    ):
        parser.error(
            "invalid bootstrap count, "
            "delta or boundary-strength"
        )

    target = (
        args.out
        / "boundary_sensitivity_cluster_bootstrap.json"
    )

    if target.exists():
        raise FileExistsError(
            f"{target} exists; choose new --out"
        )

    report = evaluate(
        args.pairs,
        args.delta,
        args.boundary_strength,
        args.bootstraps,
        args.seed,
        not args.no_strict,
    )

    args.out.mkdir(
        parents=True,
        exist_ok=True,
    )

    with target.open(
        "x",
        encoding="utf-8",
    ) as handle:

        json.dump(
            report,
            handle,
            indent=2,
            allow_nan=False,
        )

        handle.write("\n")

    print(
        "STAGE 6E.5 BOUNDARY SENSITIVITY: COMPLETED"
    )

    for site in SITES:

        for row in report["scenarios"]:

            if (
                row["site"] == site
                and row["delta"] == 0
            ):

                print(
                    f"{site} "
                    f"anchor="
                    f"{row['boundary_pseudocount_per_category']:g} "
                    f"estimate={row['point']} "
                    f"bootstrap_CI="
                    f"{row['fixed_assumption_cluster_bootstrap_95']} "
                    f"boundary={row['boundary_groups']} "
                    f"unsupported={row['unsupported_groups']}"
                )

    print(
        "REPORT:",
        target,
    )


if __name__ == "__main__":
    main()
