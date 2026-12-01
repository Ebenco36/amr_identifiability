"""Goodness-of-fit tests for missingness models (Nabi & Bhattacharya 2023, UAI).

Each test takes a table with NaN where a value is missing. Nothing is imputed.

    sequential_mar_test(df, order)     Theorem 1, Algorithm 1
    sequential_mnar_test(df, order)    Theorem 2, Algorithm 2
    block_parallel_test(df, variables) Theorem 4, the odds-ratio restriction
    criss_cross(graph)                 Theorem 3: pairs whose joint law is not identified

With R_k = 1 when X_k is recorded (the paper's coding), for an order X_1, ..., X_K:

    sequential MAR   R_k independent of X_{>k} given R_{<k}, X*_{<k}
    sequential MNAR  R_k independent of X*_{<k} given R_{<k}, X_{>k}
    block-parallel   R_k independent of (R_{-k}, X_k) given X_{-k}

The sequential restrictions are Verma constraints: they hold in p(. | do(R_{>k} = 1)). The tests
work backwards through the order. Records with every later variable present are weighted by the
inverse of the later propensities, fitted under the restrictions already accepted. A rejection
stops the sequence, because the weights of earlier steps would then be wrong.

Statistic. The paper compares weighted likelihoods with a chi-square reference, which is not
calibrated when weights vary. Here each step uses a weighted score test of the same hypothesis,
with a robust (sandwich) variance summed within clusters. The propensities are treated as known.
Steps are Bonferroni-corrected, so `alpha` is the error rate of the whole sequence.

Propensities are saturated (cell frequencies), so every variable must be discrete and each
conditioning stratum needs records. Strata that cannot be tested are counted, never filled in.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from amr_identifiability.mgraph import R_PREFIX, MGraph


@dataclass
class MechanismStep:
    statement: str
    n: int                         # records used
    n_effective: float             # after the weights (Kish)
    statistic: float | None
    df: int
    p: float | None
    threshold: float               # the level this step is tested at
    rejected: bool
    strata_tested: int = 0
    strata_skipped: int = 0        # no variation in the indicator or in the tested variables
    estimate: float | None = None  # block-parallel: the odds ratio
    note: str = ""


@dataclass
class MechanismTest:
    model: str
    variables: list
    alpha: float
    steps: list = field(default_factory=list)
    not_run: list = field(default_factory=list)      # statements after a rejection

    @property
    def rejected(self) -> bool:
        return any(s.rejected for s in self.steps)

    @property
    def tested(self) -> bool:
        return any(s.p is not None for s in self.steps)

    @property
    def verdict(self) -> str:
        if self.rejected:
            return "rejected"
        if not self.tested:
            return "not testable with these data"
        return "not rejected"

    def to_frame(self):
        import pandas as pd

        return pd.DataFrame([vars(s) for s in self.steps])

    def __str__(self) -> str:
        lines = [f"{self.model} ({' < '.join(self.variables)}): {self.verdict} at level {self.alpha:g}"]
        for s in self.steps:
            p = "not tested" if s.p is None else f"p = {s.p:.4g}"
            stat = "" if s.statistic is None else f", statistic {s.statistic:.2f} on {s.df} df"
            odds = "" if s.estimate is None else f", odds ratio {s.estimate:.3g}"
            lines.append(f"  {s.statement}: {p}{stat}{odds}, n = {s.n:,}" + ("  REJECTED" if s.rejected else "") + (f"  ({s.note})" if s.note else ""))
        lines += [f"  {x}: not run after the rejection" for x in self.not_run]
        return "\n".join(lines)


# ---------------------------------------------------------------------- shared pieces


def _prepare(df, variables, covariates, weights, cluster):
    import pandas as pd

    variables, covariates = list(variables), list(covariates)
    if len(set(variables)) != len(variables):
        raise ValueError("a variable appears twice in the order")
    if set(variables) & set(covariates):
        raise ValueError("a variable cannot be both tested and a covariate")
    absent = [c for c in variables + covariates if c not in df]
    if absent:
        raise ValueError(f"not in the data: {absent}")
    for c in covariates:
        if df[c].isna().any():
            raise ValueError(f"the covariate {c} has missing values; covariates must be fully observed")
    f = np.ones(len(df)) if weights is None else np.asarray(weights, dtype=float)
    if len(f) != len(df) or (f < 0).any() or not np.isfinite(f).all():
        raise ValueError("weights must be finite, non-negative and one per row")
    codes = {}
    for c in variables + covariates:
        codes[c] = pd.factorize(df[c], sort=True)[0].astype(np.int64)      # NaN is -1
    groups = None
    if cluster is not None:
        groups = pd.factorize(df[cluster] if isinstance(cluster, str) else np.asarray(cluster))[0]
    return codes, f, groups


def _joint(columns: Sequence[np.ndarray], n: int) -> np.ndarray:
    """One integer code for each distinct row of the columns (-1 in a column is its own level)."""
    if not len(columns):
        return np.zeros(n, dtype=np.int64)
    return np.unique(np.column_stack(columns), axis=0, return_inverse=True)[1].ravel()


def _chi2_sf(x: float, df: int) -> float:
    from scipy.stats import chi2

    return float(chi2.sf(x, df))


def _score_test(outcome, levels, strata, h, f, groups):
    """Is the binary outcome independent of `levels` within `strata`, in the law weighted by h?
    Returns (statistic, df, strata tested, strata skipped)."""
    statistic, df, tested, skipped = 0.0, 0, 0, 0
    order = np.argsort(strata, kind="stable")
    edges = np.flatnonzero(np.diff(strata[order])) + 1
    for rows in np.split(order, edges):
        if not len(rows):
            continue
        y, hw, fw = outcome[rows], h[rows], f[rows]
        lev = np.unique(levels[rows], return_inverse=True)[1].ravel()
        L = int(lev.max()) + 1
        total = float(np.sum(fw * hw))
        pi = float(np.sum(fw * hw * y) / total) if total > 0 else 0.0
        if L < 2 or pi <= 0 or pi >= 1:
            skipped += 1
            continue
        mass = np.bincount(lev, fw * hw, L) / total
        a = hw * (y - pi)
        # influence of each row on U_l = sum over level l of f a, allowing for the estimated pi
        psi = -np.outer(a, mass[:-1])
        keep = lev < L - 1
        psi[np.flatnonzero(keep), lev[keep]] += a[keep]
        U = (fw[:, None] * psi).sum(0)
        if groups is None:
            V = (psi * fw[:, None]).T @ psi
        else:
            g = np.unique(groups[rows], return_inverse=True)[1].ravel()
            summed = np.column_stack([np.bincount(g, fw * psi[:, j]) for j in range(L - 1)])
            V = summed.T @ summed
        s, Q = np.linalg.eigh(V)
        good = s > 1e-10 * max(s.max(), 1e-300)
        if not good.any():
            skipped += 1
            continue
        z = Q[:, good].T @ U
        statistic += float(np.sum(z ** 2 / s[good]))
        df += int(good.sum())
        tested += 1
    return statistic, df, tested, skipped


def _sequence(df, order, covariates, alpha, weights, cluster, model):
    if len(order) < 2:
        raise ValueError(f"{model} needs at least two variables to have a testable restriction")
    codes, f, groups = _prepare(df, order, covariates, weights, cluster)
    n, K = len(df), len(order)
    X = [codes[v] for v in order]
    rec = [(x >= 0).astype(float) for x in X]                  # 1 = recorded, as in the paper
    C = [codes[c] for c in covariates]
    mar = model == "sequential MAR"
    run = range(K - 1, -1, -1) if mar else range(K - 1, 0, -1)
    n_steps = K - 1
    level = alpha / n_steps
    h = np.ones(n)                                             # the inverse-propensity weight Omega
    out = MechanismTest(model, list(order), alpha)
    stopped = False
    for k in run:
        prior = [x for j in range(k) for x in (rec[j], X[j])]
        later = X[k + 1:]
        if mar:
            strata, tested = prior + C, later
            statement = f"R_{order[k]} ⊥ {', '.join(order[k + 1:])} | earlier recorded values" if later else ""
        else:
            strata, tested = [rec[j] for j in range(k)] + later + C, [X[j] for j in range(k)]
            statement = f"R_{order[k]} ⊥ {', '.join(order[:k])} | R of earlier" + (f", {', '.join(order[k + 1:])}" if later else "")
        use = h > 0
        s_code = _joint([c[use] for c in strata], int(use.sum()))
        if tested:
            if stopped:
                out.not_run.append(statement)
                continue
            l_code = _joint([c[use] for c in tested], int(use.sum()))
            stat, d, n_tested, n_skipped = _score_test(rec[k][use], l_code, s_code, h[use], f[use], None if groups is None else groups[use])
            p = _chi2_sf(stat, d) if d > 0 else None
            rejected = p is not None and p < level
            w = f[use] * h[use]
            out.steps.append(MechanismStep(statement, int(f[use].sum()), float(w.sum() ** 2 / np.sum(f[use] * h[use] ** 2)),
                                           stat if d > 0 else None, d, p, level, rejected, n_tested, n_skipped,
                                           note="" if d > 0 else "no stratum has variation to test"))
            stopped = rejected
        if stopped:
            continue
        # the propensity under the accepted restriction, then the weight for earlier steps
        total = np.bincount(s_code, f[use] * h[use])
        hit = np.bincount(s_code, f[use] * h[use] * rec[k][use], len(total))
        with np.errstate(divide="ignore", invalid="ignore"):
            pi = (hit / total)[s_code]
        new = np.zeros(n)
        keep = np.flatnonzero(use)[rec[k][use] == 1]
        new[keep] = h[keep] / pi[rec[k][use] == 1]
        h = new
    return out


# ---------------------------------------------------------------------- Theorems 1 and 2


def sequential_mar_test(df, order: Sequence[str], covariates: Sequence[str] = (), alpha: float = 0.05, weights=None, cluster=None) -> MechanismTest:
    """Theorem 1: R_k independent of X_{>k} given R_{<k}, X*_{<k}, for every k in `order`."""
    return _sequence(df, order, covariates, alpha, weights, cluster, "sequential MAR")


def sequential_mnar_test(df, order: Sequence[str], covariates: Sequence[str] = (), alpha: float = 0.05, weights=None, cluster=None) -> MechanismTest:
    """Theorem 2: R_k independent of X*_{<k} given R_{<k}, X_{>k}, for every k in `order`."""
    return _sequence(df, order, covariates, alpha, weights, cluster, "sequential MNAR")


# ---------------------------------------------------------------------- Theorem 4


def _pair_score(xa, xb, ra, rb, f, groups):
    """One stratum of records whose other variables are recorded.

    D = n(both missing) - sum over (a, b) of n00(a, b) odds_a(b) odds_b(a), which is 0 when the odds
    ratio is 1. Returns (D, variance, expected, observed) or None when the odds are not identified."""
    A, B = int(xa.max()) + 1, int(xb.max()) + 1
    both = (ra == 1) & (rb == 1)
    miss_a = (ra == 0) & (rb == 1)
    miss_b = (ra == 1) & (rb == 0)
    none = (ra == 0) & (rb == 0)
    n00 = np.zeros((A, B))
    np.add.at(n00, (xa[both], xb[both]), f[both])
    na = np.bincount(xb[miss_a], f[miss_a], B)                 # a missing, by the recorded b
    nb = np.bincount(xa[miss_b], f[miss_b], A)                 # b missing, by the recorded a
    n11 = float(f[none].sum())
    c, r = n00.sum(0), n00.sum(1)
    if ((na > 0) & (c <= 0)).any() or ((nb > 0) & (r <= 0)).any():
        return None
    oa = np.divide(na, c, out=np.zeros(B), where=c > 0)
    ob = np.divide(nb, r, out=np.zeros(A), where=r > 0)
    expected = float(ob @ n00 @ oa)
    if expected <= 0 and n11 <= 0:
        return None
    by_b = n00.T @ ob                                          # sum over a of n00(a, b) odds_b(a)
    by_a = n00 @ oa
    d_a = np.divide(by_b, c, out=np.zeros(B), where=c > 0)     # dE / dna(b)
    d_b = np.divide(by_a, r, out=np.zeros(A), where=r > 0)     # dE / dnb(a)
    d_00 = np.outer(ob, oa) - np.outer(np.ones(A), oa * d_a) - np.outer(ob * d_b, np.ones(B))
    psi = np.zeros(len(f))
    psi[none] = 1.0
    psi[miss_a] = -d_a[xb[miss_a]]
    psi[miss_b] = -d_b[xa[miss_b]]
    psi[both] = -d_00[xa[both], xb[both]]
    if groups is None:
        variance = float(np.sum(f * psi ** 2))
    else:
        g = np.unique(groups, return_inverse=True)[1].ravel()
        variance = float(np.sum(np.bincount(g, f * psi) ** 2))
    variance += max(expected - n11, 0.0)                       # the count's variance under the null
    return n11 - expected, variance, expected, n11


def block_parallel_test(df, variables: Sequence[str], covariates: Sequence[str] = (), alpha: float = 0.05, weights=None, cluster=None) -> MechanismTest:
    """Theorem 4: for each pair (k, j), OR(R_k, R_j | X_{-kj}, R_{-kj} recorded) = 1.

    Assumes no self-censoring, the supermodel in which this odds ratio is identified. Each pair is a
    score test summed over the strata of the other variables, with a Bonferroni correction."""
    variables = list(variables)
    if len(variables) < 2:
        raise ValueError("the block-parallel test needs at least two variables")
    codes, f, groups = _prepare(df, variables, covariates, weights, cluster)
    pairs = [(a, b) for i, a in enumerate(variables) for b in variables[i + 1:]]
    level = alpha / len(pairs)
    out = MechanismTest("block-parallel", variables, alpha)
    for a, b in pairs:
        others = [v for v in variables if v not in (a, b)]
        use = np.ones(len(df), dtype=bool)
        for v in others:
            use &= codes[v] >= 0
        strata = _joint([codes[v][use] for v in others] + [codes[c][use] for c in covariates], int(use.sum()))
        xa, xb, fw = codes[a][use], codes[b][use], f[use]
        ra, rb = (xa >= 0).astype(int), (xb >= 0).astype(int)
        gr = None if groups is None else groups[use]
        statistic, d, tested, skipped, sum_e, sum_o = 0.0, 0, 0, 0, 0.0, 0.0
        for s in np.unique(strata) if len(strata) else []:
            m = strata == s
            if not ((ra[m] == 1) & (rb[m] == 1)).any():
                skipped += 1
                continue
            res = _pair_score(np.maximum(xa[m], 0), np.maximum(xb[m], 0), ra[m], rb[m], fw[m], None if gr is None else gr[m])
            if res is None or res[1] <= 0:
                skipped += 1
                continue
            D, V, E, O = res
            statistic += D ** 2 / V
            d, tested, sum_e, sum_o = d + 1, tested + 1, sum_e + E, sum_o + O
        p = _chi2_sf(statistic, d) if d else None
        rejected = p is not None and p < level
        estimate = sum_o / sum_e if sum_e > 0 else None
        w = fw
        out.steps.append(MechanismStep(f"OR(R_{a}, R_{b} | other variables recorded) = 1", int(w.sum()), float(w.sum()), statistic if d else None,
                                       d, p, level, rejected, tested, skipped, estimate, "" if d else "no stratum has the records this test needs"))
    return out


# ---------------------------------------------------------------------- Theorem 3


def criss_cross(graph: MGraph) -> list[tuple[str, str]]:
    """Pairs (a, b) with a - b, b -> R_a, R_a -> R_b and a -> R_b. Their joint law, and so any target
    law that contains both, is not identified (Theorem 3 with Lemma 4 of Mohan, Pearl & Tian 2013)."""
    edges, out = graph.edges, []
    pm = sorted(graph.partially_observed)
    for a in pm:
        for b in pm:
            if a == b:
                continue
            ra, rb = R_PREFIX + a, R_PREFIX + b
            joined = (a, b) in edges or (b, a) in edges or any(u in graph.latent and a in graph.children(u) and b in graph.children(u) for u in graph.nodes)
            if joined and (b, ra) in edges and (ra, rb) in edges and (a, rb) in edges:
                out.append((a, b))
    return out


__all__ = ["MechanismStep", "MechanismTest", "sequential_mar_test", "sequential_mnar_test", "block_parallel_test", "criss_cross"]


# ---------------------------------------------------------------------- Mohan & Pearl (2014), Section 5


@dataclass
class BinaryIndependenceCheck:
    """Can X ⊥⊥ Y hold, for X fully observed and Y partially observed, both binary?

    Mohan & Pearl (2014), Theorem 3. Write x for X = x1, x' for X = x0, y for Y = y1, r_y for "Y
    missing" and r_y' for "Y recorded". X ⊥⊥ Y forces the two unrecorded cells a = P(x, y, r_y) and
    b = P(x', y, r_y) onto the line P(x') a - P(x) b = k, with
        k = P(x) (P(x', y, r_y') + P(x, y, r_y')) - P(x, y, r_y'),
    and they must lie in the box 0 <= a <= P(x, r_y), 0 <= b <= P(x', r_y). The independence can
    hold in some underlying distribution with these recorded data if and only if the line meets
    the box: one of the paper's conditions (2)-(5), its crossings of the four sides, holds.
    """
    x: str
    y: str
    k: float
    probabilities: dict
    conditions: dict                    # condition -> (value, lower, upper, holds)
    feasible: bool
    a_range: tuple | None               # the values of P(x, y, r_y) compatible with X ⊥⊥ Y
    bootstrap_refuted: float | None = None
    n: float = 0.0

    @property
    def verdict(self) -> str:
        if self.feasible:
            return (f"{self.x} ⊥⊥ {self.y} can hold: condition(s) "
                    f"{', '.join(c for c, v in self.conditions.items() if v[3])} of Theorem 3 hold")
        return f"{self.x} ⊥⊥ {self.y} is refuted: none of conditions (2)-(5) of Theorem 3 holds"

    def __str__(self) -> str:
        lines = [self.verdict, f"  k = {self.k:.5f}"]
        for c, (v, lo, hi, ok) in self.conditions.items():
            lines.append(f"  {c}: {lo:.4f} <= {v:.4f} <= {hi:.4f}  {'holds' if ok else 'fails'}")
        if self.bootstrap_refuted is not None:
            lines.append(f"  refuted in {self.bootstrap_refuted:.0%} of bootstrap resamples")
        return "\n".join(lines)


def _binary_check_from_probs(p: dict, x: str = "X", y: str = "Y", tol: float = 1e-12) -> BinaryIndependenceCheck:
    """p holds the recorded law: P(x), P(x'), P(x, y, r_y'), P(x', y, r_y'), P(x, r_y), P(x', r_y)."""
    px, px_ = p["P(x)"], p["P(x')"]
    if px <= 0 or px_ <= 0:
        raise ValueError(f"{x} must take both values")
    k = px * (p["P(x', y, r_y')"] + p["P(x, y, r_y')"]) - p["P(x, y, r_y')"]
    A, B = p["P(x, r_y)"], p["P(x', r_y)"]
    cond = {
        "(2) left side, a = 0": (-k / px, 0.0, B),
        "(3) bottom side, b = 0": (k / px_, 0.0, A),
        "(4) top side, b = P(x', r_y)": ((k + px * B) / px_, 0.0, A),
        "(5) right side, a = P(x, r_y)": ((px_ * A - k) / px, 0.0, B),
    }
    conditions = {c: (v, lo, hi, lo - tol <= v <= hi + tol) for c, (v, lo, hi) in cond.items()}
    lo_a, hi_a = max(0.0, k / px_), min(A, (k + px * B) / px_)
    feasible = lo_a <= hi_a + tol
    return BinaryIndependenceCheck(x, y, float(k), dict(p), conditions, bool(feasible),
                                   (float(lo_a), float(hi_a)) if feasible else None)


def binary_independence_from_table(table: dict, x: str = "X", y: str = "Y") -> BinaryIndependenceCheck:
    """The check from a recorded law given as {(r_y, x, y*): probability}, as in Mohan & Pearl
    (2014), Table 2 (r_y = 1 when Y is missing; y* is then None)."""
    tot = sum(table.values())
    q = {k_: v / tot for k_, v in table.items()}
    P = lambda pred: sum(v for k_, v in q.items() if pred(*k_))  # noqa: E731
    p = {"P(x)": P(lambda r, xx, yy: xx == 1), "P(x')": P(lambda r, xx, yy: xx == 0),
         "P(x, y, r_y')": P(lambda r, xx, yy: r == 0 and xx == 1 and yy == 1),
         "P(x', y, r_y')": P(lambda r, xx, yy: r == 0 and xx == 0 and yy == 1),
         "P(x, r_y)": P(lambda r, xx, yy: r == 1 and xx == 1), "P(x', r_y)": P(lambda r, xx, yy: r == 1 and xx == 0)}
    return _binary_check_from_probs(p, x, y)


def binary_independence_check(df, x: str, y: str, x_level=1, y_level=1, weights=None, bootstrap: int = 0,
                              seed: int = 0) -> BinaryIndependenceCheck:
    """Mohan & Pearl (2014), Theorem 3, on data: X fully observed and Y partially observed (NaN when
    missing), both binary. The verdict is exact for the recorded law the data estimate; with
    `bootstrap`, the share of resamples in which the independence is refuted shows how stable
    the verdict is (a share near 0 or 1 is a clear verdict; in between, the data cannot tell)."""
    xs = np.asarray(df[x])
    ys = np.asarray(df[y], dtype=float)
    if np.any(~np.isfinite(np.asarray(df[x], dtype=float))):
        raise ValueError(f"{x} must be fully observed")
    if len(set(xs.tolist())) > 2 or len(set(ys[np.isfinite(ys)].tolist())) > 2:
        raise ValueError("Theorem 3 is for binary X and Y")
    w = np.ones(len(xs)) if weights is None else np.asarray(weights, dtype=float)

    def probs(idx):
        xx, yy, ww = xs[idx], ys[idx], w[idx]
        tot = ww.sum()
        miss = ~np.isfinite(yy)
        is_x = xx == x_level
        is_y = np.where(miss, False, yy == y_level)
        f = lambda m: float(ww[m].sum() / tot)  # noqa: E731
        return {"P(x)": f(is_x), "P(x')": f(~is_x), "P(x, y, r_y')": f(is_x & ~miss & is_y),
                "P(x', y, r_y')": f(~is_x & ~miss & is_y), "P(x, r_y)": f(is_x & miss), "P(x', r_y)": f(~is_x & miss)}

    allrows = np.arange(len(xs))
    out = _binary_check_from_probs(probs(allrows), x, y)
    out.n = float(w.sum())
    if bootstrap:
        rng = np.random.default_rng(seed)
        refuted = 0
        for _ in range(bootstrap):
            try:
                refuted += not _binary_check_from_probs(probs(rng.integers(0, len(xs), len(xs))), x, y).feasible
            except ValueError:
                refuted += 0
        out.bootstrap_refuted = refuted / bootstrap
    return out


def self_masking_edge_test(frame, graph: MGraph, x: str, z: str, alpha: float = 0.05, permutations: int = 999,
                           seed: int = 0, weights=None) -> dict:
    """Mohan & Pearl (2014), Lemma 1: detect an edge X -> R_X from data.

    In a Markovian model in which (1) Z is a parent of X and not a parent of R_X, and (2) no
    indicator is a parent of another indicator, the edge X -> R_X exists whenever
        Z ⊥⊥ R_X | R_Z = 0, (R ∪ V) − {X, Z, R_X, R_Z}
    fails. The conditions are checked on `graph` (the edge X -> R_X itself may be present or
    not). The test conditions on every other variable as recorded, among records in which every
    other indicator is 0 (a value of the conditioning set; enough to refute). `frame` is
    MissingDataModel.frame() (columns X_star and R_X for a partially observed X).
    Returns the preconditions, the test, and the conclusion.
    """
    from amr_identifiability.counts import count_cells, counts_test, stratified_table
    from amr_identifiability.mgraph import PROXY_SUFFIX

    rx = R_PREFIX + x
    problems = []
    if graph.latent:
        problems.append(f"the model is not Markovian: latent {sorted(graph.latent)}")
    if x not in graph.partially_observed:
        problems.append(f"{x} is not partially observed")
    if z not in graph.parents(x):
        problems.append(f"{z} is not a parent of {x} (condition 1)")
    if z in graph.parents(rx):
        problems.append(f"{z} is a parent of {rx} (condition 1)")
    rr = [(a, b) for a, b in graph.edges if a in graph.indicators and b in graph.indicators]
    if rr:
        problems.append(f"an indicator is a parent of another indicator: {rr} (condition 2)")
    col = lambda v: v + PROXY_SUFFIX if v in graph.partially_observed else v  # noqa: E731
    others = sorted((graph.fully_observed | graph.partially_observed) - {x, z})
    where = {R_PREFIX + v: 0 for v in sorted(graph.partially_observed) if v != x}
    spec = {"x": [col(z)], "y": [rx], "z": [col(v) for v in others], "where": where}
    statement = (f"{z} ⊥⊥ {rx} | " + ", ".join([v for v in others] + [f"{r} = 0" for r in where])).rstrip(" |,")
    out = {"x": x, "z": z, "statement": statement, "preconditions": problems or ["hold"], "applies": not problems}
    cols = sorted(set(spec["x"] + spec["y"] + spec["z"]) | set(where))
    cells, counts = count_cells(frame, cols, weights)
    T = stratified_table(cells, counts, spec)
    res = counts_test(T, permutations=permutations, rng=np.random.default_rng(seed))
    p = res.get("pPerm", res.get("p"))
    out.update({"n": int(T.sum()), "x2": res.get("x2"), "df": res.get("df"), "p": p,
                "dependent": p is not None and p < alpha})
    if problems:
        out["conclusion"] = "Lemma 1 does not apply: " + "; ".join(problems)
    elif out["dependent"]:
        out["conclusion"] = f"{z} and {rx} are dependent: the edge {x} -> {rx} exists (Lemma 1)"
    else:
        out["conclusion"] = f"no evidence of the edge {x} -> {rx} (the test does not reject; that does not prove its absence)"
    return out
