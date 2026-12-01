"""Estimation under two pattern models for nonmonotone, not-at-random missingness.

No self-censoring (Sadinle & Reiter 2017; Malinsky, Shpitser & Tchetgen Tchetgen 2022): the
functions pattern_weights, pattern_mean, pattern_distribution.

Complete-case missing values, CCMV (Little 1993), the model of Tchetgen Tchetgen, Wang & Sun
(2018): the functions ccmv_* further down, with their IPW, pattern-mixture and doubly robust
estimators.

No self-censoring:

The model: with M the set of missing variables, log P(X = x, M) = Σ_{S ⊆ M} λ_S(x_{-S}), each
λ_S free of x_S; equivalently no indicator depends on its own variable given everything else.
With η_S = exp(λ_S) and base(x) = P(x, nothing missing),

    η_M(x_{-M}) = P(M, x_{-M}) / Σ_{x_M} base(x) Π_{∅ ≠ S ⊊ M} η_S(x_{-S})
    1 / P(nothing missing | x) = Σ_M Π_{∅ ≠ S ⊆ M} η_S(x_{-S})

so each complete case carries the inverse-probability weight w(x) = 1 / P(nothing missing | x),
and E[h(X)] = E[ 1{complete} w(X) h(X) ]. Two fits of the η:

    "nonparametric"  frequencies, pattern by pattern (the engine's plug-in formula, as weights)
    "loglinear"      λ_M(x_{-M}) = α_M + Σ_j β_Mj x_j (main effects, one-hot), fitted by Poisson
                     regression of the pattern's counts with offset log Σ_{x_M} base · Π η_S,
                     recursively from small patterns to large (a main-effects
                     log-linear parameterisation of the pattern terms)

    from amr_identifiability.pattern import pattern_weights, pattern_mean
    pw = pattern_weights(df, ["X1", "X2", "X3"], fit="loglinear")
    pattern_mean(df, pw, lambda d: d["X3"] == 1)          # P(X3 = 1)

Variables are discrete; NaN marks a missing value.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np


@dataclass
class PatternWeights:
    variables: list[str]
    levels: dict[str, list]
    fit: str
    weights: np.ndarray                 # per row: w(x) for complete cases, 0 otherwise
    eta: dict = field(default_factory=dict)       # pattern (tuple of variables) -> array over x_{-M}
    complete_share: float = 0.0
    n: float = 0.0

    def p_complete(self) -> np.ndarray:
        """P(nothing missing | x) for each complete row (NaN elsewhere)."""
        out = np.full(len(self.weights), np.nan)
        pos = self.weights > 0
        out[pos] = 1 / self.weights[pos]
        return out


def _codes(df, variables):
    levels = {v: sorted(df[v].dropna().unique().tolist()) for v in variables}
    codes = np.full((len(df), len(variables)), -1, dtype=np.int64)
    for j, v in enumerate(variables):
        m = {x: i for i, x in enumerate(levels[v])}
        col = df[v]
        codes[col.notna().to_numpy(), j] = col.dropna().map(m).to_numpy()
    return codes, levels


def _poisson_offset(X: np.ndarray, y: np.ndarray, offset: np.ndarray, ridge: float = 1e-6, iterations: int = 100) -> np.ndarray:
    """Poisson regression log E[y] = offset + X b (Newton steps with a tiny ridge)."""
    b = np.zeros(X.shape[1])
    b[0] = np.log(max(y.sum(), 1e-12) / max(np.exp(offset).sum(), 1e-300))
    for _ in range(iterations):
        eta = np.clip(offset + X @ b, -50, 50)
        mu = np.exp(eta)
        grad = X.T @ (y - mu) - ridge * b
        H = X.T @ (X * mu[:, None]) + ridge * np.eye(len(b))
        step = np.linalg.solve(H, grad)
        b += step
        if np.max(np.abs(step)) < 1e-10:
            break
    return b


def pattern_weights(df, variables: Sequence[str], fit: str = "nonparametric", weights=None, max_variables: int = 8) -> PatternWeights:
    """Inverse-probability weights of the complete cases under the no-self-censoring model."""
    variables = list(variables)
    if fit not in ("nonparametric", "loglinear"):
        raise ValueError('fit must be "nonparametric" or "loglinear"')
    codes, levels = _codes(df, variables)
    shape = tuple(len(levels[v]) for v in variables)
    K = len(variables)
    w_row = np.ones(len(df)) if weights is None else np.asarray(weights, dtype=float)
    n = float(w_row.sum())
    miss = codes < 0
    partial = [j for j in range(K) if miss[:, j].any()]
    if len(partial) > max_variables:
        raise ValueError(f"{len(partial)} incomplete variables: the pattern model has 2^{len(partial)} terms; at most {max_variables}")
    complete = ~miss.any(axis=1)
    base = np.zeros(shape)
    np.add.at(base, tuple(codes[complete].T), w_row[complete])
    base /= n
    if base.sum() <= 0:
        raise ZeroDivisionError("no complete cases")
    eta: dict[tuple, np.ndarray] = {}
    patterns = [S for k in range(1, len(partial) + 1) for S in itertools.combinations(partial, k)]
    for M in patterns:
        others = [j for j in range(K) if j not in M]
        # observed share of pattern M at each x_{-M}
        rows = miss[:, list(M)].all(axis=1) & (~miss[:, others].any(axis=1) if others else np.ones(len(df), dtype=bool))
        if others:
            obs = np.zeros(tuple(shape[j] for j in others))
            np.add.at(obs, tuple(codes[rows][:, others].T), w_row[rows])
        else:
            obs = np.array(w_row[rows].sum())
        obs = obs / n
        # Σ_{x_M} base(x) Π_{S ⊊ M} η_S(x_{-S}), as an array over x_{-M}
        prod = base.copy()
        for S in patterns:
            if len(S) < len(M) and set(S) <= set(M):
                prod = prod * _expand(eta[S], S, shape)
        denom = prod.sum(axis=tuple(M))
        if fit == "nonparametric":
            with np.errstate(divide="ignore", invalid="ignore"):
                e = np.where(denom > 0, obs / denom, 0.0)
            if np.any((obs > 0) & (denom <= 0)):
                raise ZeroDivisionError(f"pattern {[variables[j] for j in M]}: values with no complete case (positivity); use fit='loglinear'")
        else:
            grid = np.array(list(itertools.product(*(range(shape[j]) for j in others)))) if others else np.zeros((1, 0), dtype=int)
            cols = [np.ones(len(grid))]
            for c, j in enumerate(others):
                for lv in range(1, shape[j]):
                    cols.append((grid[:, c] == lv).astype(float))
            X = np.column_stack(cols)
            yv, dv = obs.reshape(-1) * n, denom.reshape(-1) * n
            keep = dv > 0
            b = _poisson_offset(X[keep], yv[keep], np.log(dv[keep]))
            e = np.exp(X @ b).reshape(obs.shape) if others else np.exp(X @ b).reshape(())
        eta[M] = e
    # 1 / P(complete | x) = Σ_M Π_{∅ ≠ S ⊆ M} η_S
    inv = np.ones(shape)
    for k in range(1, len(partial) + 1):
        for M in itertools.combinations(partial, k):
            term = np.ones(shape)
            for S in patterns:
                if set(S) <= set(M):
                    term = term * _expand(eta[S], S, shape)
            inv = inv + term
    wts = np.zeros(len(df))
    wts[complete] = inv[tuple(codes[complete].T)]
    return PatternWeights(variables, levels, fit, wts, {tuple(variables[j] for j in M): v for M, v in eta.items()},
                          float(w_row[complete].sum() / n), n)


def _expand(arr: np.ndarray, S: tuple, shape: tuple) -> np.ndarray:
    """An array over x_{-S} broadcast to the full shape."""
    full = arr
    for j in sorted(S):
        full = np.expand_dims(full, j)
    return np.broadcast_to(full, shape)


def pattern_mean(df, pw: PatternWeights, h: Callable, normalise: bool = True, weights=None) -> float:
    """E[h(X)] by inverse-probability weighting of the complete cases (Hájek when normalised)."""
    w_row = np.ones(len(df)) if weights is None else np.asarray(weights, dtype=float)
    cc = pw.weights > 0
    vals = np.asarray(h(df[cc]), dtype=float)
    w = pw.weights[cc] * w_row[cc]
    return float((w * vals).sum() / (w.sum() if normalise else pw.n))


def pattern_distribution(df, variables: Sequence[str], target: str, fit: str = "nonparametric", bootstrap: int = 0,
                         seed: int = 0, level: float = 0.95, cluster=None, weights=None) -> dict:
    """P(target = y) for each recorded y under the pattern model, with bootstrap intervals.
    `weights` are record weights (survey or frequency weights); the bootstrap multiplies them."""
    from amr_identifiability.prevalence import poisson_replicates

    w0 = np.ones(len(df)) if weights is None else np.asarray(weights, dtype=float)
    pw = pattern_weights(df, variables, fit=fit, weights=w0)
    levels = pw.levels[target]
    est = {y: pattern_mean(df, pw, lambda d, y=y: d[target] == y, weights=w0) for y in levels}
    out = {"target": target, "fit": fit, "distribution": est, "complete_share": pw.complete_share, "intervals": {}}
    if bootstrap:
        groups = np.asarray(cluster) if cluster is not None else np.arange(len(df))
        draws = {y: [] for y in levels}
        for rep in poisson_replicates(groups, bootstrap, seed):
            try:
                pb = pattern_weights(df, variables, fit=fit, weights=w0 * rep)
                for y in levels:
                    draws[y].append(pattern_mean(df, pb, lambda d, y=y: d[target] == y, weights=w0 * rep))
            except (ZeroDivisionError, np.linalg.LinAlgError):
                for y in levels:
                    draws[y].append(np.nan)
        a = (1 - level) / 2
        for y, v in draws.items():
            v = np.asarray(v, dtype=float)
            if np.isfinite(v).mean() >= 0.95:
                v = v[np.isfinite(v)]
                out["intervals"][y] = (float(np.quantile(v, a)), float(np.quantile(v, 1 - a)))
    return out


# ---------------------------------------------------------------------- CCMV (Tchetgen Tchetgen et al. 2018)
#
# The logit discrete-choice nonresponse model (LDCM) of Tchetgen Tchetgen, Wang & Sun (2018),
# assumption (3), is Little's complete-case missing-value restriction (their equation 6):
#     L_(-r) | R = r, L_(r)  ~  L_(-r) | R = 1, L_(r)          for every pattern r
# (L_(r): the variables observed in pattern r; R = 1: complete). Lemma 2: the full law is
#     f(L, R = r) = Odds_r(L_(r)) f(L, R = 1),   Odds_r(l_(r)) = f(l_(r), R = r) / f(l_(r), R = 1),
# so 1 / Π_1(L) = 1 + Σ_{r≠1} Odds_r(L_(r)). Estimators of E[h(L)] (Section 4):
#     IPW  (4.1)  Pn[ 1(R = 1) h / Π_1(α) ], α by logistic regressions of 1(R = r) on L_(r)
#                 among records with R ∈ {1, r} (the restricted MLE)
#     PM   (4.2)  Pn[ Σ_r 1(R = r) E{h | L_(r), R = 1; η} ], η a model for f(L | R = 1)
#     DR   (4.3)  Pn[ 1(R=1) h / Π_1 − 1(R=1) Σ_{r≠1} Odds_r E{h | L_(r), R=1; η} + Σ_{r≠1} 1(R=r) E{h | L_(r), R=1; η} ]
#                 (V(β, α, η) of equation 14 for U = h − β, solved for β): consistent when either
#                 the nonresponse model or the complete-case model is right (Theorem 4)


@dataclass
class CCMVFit:
    variables: list[str]
    levels: dict
    patterns: list[tuple]           # each pattern: the indices of its missing variables (() = complete)
    pattern_of_row: np.ndarray      # index into patterns per row
    odds_complete: np.ndarray       # complete rows x incomplete patterns: Odds_r(L_(r)) at the row's values
    cc_model: np.ndarray            # f(L | R = 1) as an array over all variables
    codes: np.ndarray
    w: np.ndarray


def _cc_table(codes, complete, w, shape, model: str):
    counts = np.zeros(shape)
    np.add.at(counts, tuple(codes[complete].T), w[complete])
    if counts.sum() <= 0:
        raise ZeroDivisionError("no complete cases")
    if model == "saturated":
        return counts / counts.sum()
    if model == "independence":
        # deliberately simple parametric model: the variables independent among complete cases
        p = np.ones(shape)
        for j in range(len(shape)):
            m = counts.sum(axis=tuple(k for k in range(len(shape)) if k != j))
            m = m / m.sum()
            p = p * m.reshape([-1 if k == j else 1 for k in range(len(shape))])
        return p
    raise ValueError('cc_model must be "saturated" or "independence"')


def ccmv_fit(df, variables: Sequence[str], odds: str = "logistic", cc_model: str = "saturated", weights=None) -> CCMVFit:
    """Fit the nonresponse odds and the complete-case model of the CCMV / LDCM model.

    odds: "logistic" (main effects of L_(r), the paper's parametric LDCM) or "nonparametric"
    (frequency ratios f(l_(r), R = r) / f(l_(r), R = 1)); cc_model: "saturated" or "independence".
    """
    variables = list(variables)
    codes, levels = _codes(df, variables)
    shape = tuple(len(levels[v]) for v in variables)
    w = np.ones(len(df)) if weights is None else np.asarray(weights, dtype=float)
    miss = codes < 0
    keys = [tuple(np.flatnonzero(row)) for row in miss]
    patterns = sorted(set(keys), key=lambda p: (len(p), p))
    if () not in patterns:
        raise ZeroDivisionError("no complete cases")
    pidx = {p: i for i, p in enumerate(patterns)}
    prow = np.array([pidx[k] for k in keys])
    complete = prow == pidx[()]
    inc = [p for p in patterns if p]
    odds_cc = np.zeros((int(complete.sum()), len(inc)))
    for j, p in enumerate(inc):
        obs = [k for k in range(len(variables)) if k not in p]
        rows = complete | (prow == pidx[p])
        if odds == "nonparametric":
            sh = tuple(shape[k] for k in obs)
            num, den = np.zeros(sh), np.zeros(sh)
            np.add.at(num, tuple(codes[prow == pidx[p]][:, obs].T), w[prow == pidx[p]])
            np.add.at(den, tuple(codes[complete][:, obs].T), w[complete])
            if np.any((num > 0) & (den <= 0)):
                raise ZeroDivisionError(f"pattern {[variables[k] for k in p]}: values with no complete case (positivity); use odds='logistic'")
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = np.where(den > 0, num / den, 0.0)
            odds_cc[:, j] = ratio[tuple(codes[complete][:, obs].T)] if obs else ratio
        elif odds == "logistic":
            X = _onehot(codes[rows][:, obs], [shape[k] for k in obs])
            y = (prow[rows] == pidx[p]).astype(float)
            from amr_identifiability.prevalence import _logistic

            b = _logistic(X, y, 1e-6, w[rows])
            Xc = _onehot(codes[complete][:, obs], [shape[k] for k in obs])
            odds_cc[:, j] = np.exp(Xc @ b)
        else:
            raise ValueError('odds must be "logistic" or "nonparametric"')
    return CCMVFit(variables, levels, patterns, prow, odds_cc, _cc_table(codes, complete, w, shape, cc_model), codes, w)


def _onehot(codes, sizes):
    cols = [np.ones(len(codes))]
    for j, k in enumerate(sizes):
        for lv in range(1, k):
            cols.append((codes[:, j] == lv).astype(float))
    return np.column_stack(cols)


def _cond_mean(cc: np.ndarray, h_arr: np.ndarray, obs: list[int], codes_obs: np.ndarray) -> np.ndarray:
    """E[h(L) | L_obs = codes_obs, R = 1] under the complete-case model, per row."""
    others = tuple(k for k in range(cc.ndim) if k not in obs)
    num = (cc * h_arr).sum(axis=others) if others else cc * h_arr
    den = cc.sum(axis=others) if others else cc
    with np.errstate(divide="ignore", invalid="ignore"):
        m = np.where(den > 0, num / den, np.nan)
    return m[tuple(codes_obs.T)] if obs else np.full(len(codes_obs), float(m))


def ccmv_estimate(fit: CCMVFit, h: Callable[[dict], np.ndarray], estimator: str = "dr") -> float:
    """E[h(L)] by "ipw", "pm" or "dr". `h` maps a dict of integer-code arrays (one per variable,
    on the full grid or on rows) to values."""
    shape = fit.cc_model.shape
    grid = np.indices(shape)
    h_arr = np.asarray(h({v: grid[i] for i, v in enumerate(fit.variables)}), dtype=float)
    w = fit.w
    n = w.sum()
    complete = fit.pattern_of_row == fit.patterns.index(())
    cc_codes = fit.codes[complete]
    h_cc = h_arr[tuple(cc_codes.T)]
    inv_pi1 = 1 + fit.odds_complete.sum(axis=1)
    ipw = float((w[complete] * h_cc * inv_pi1).sum() / n)
    if estimator == "ipw":
        return ipw
    inc = [p for p in fit.patterns if p]
    pm_terms = float((w[complete] * h_cc).sum())          # pattern "complete": E[h | L, R = 1] = h
    aug = 0.0
    for j, p in enumerate(inc):
        obs = [k for k in range(len(fit.variables)) if k not in p]
        rows = fit.pattern_of_row == fit.patterns.index(p)
        m_rows = _cond_mean(fit.cc_model, h_arr, obs, fit.codes[rows][:, obs])
        pm_terms += float((w[rows] * m_rows).sum())
        m_cc = _cond_mean(fit.cc_model, h_arr, obs, cc_codes[:, obs])
        aug += float((w[rows] * m_rows).sum()) - float((w[complete] * fit.odds_complete[:, j] * m_cc).sum())
    if estimator == "pm":
        return pm_terms / n
    if estimator == "dr":
        return ipw + aug / n
    raise ValueError('estimator must be "ipw", "pm" or "dr"')


def ccmv_variance(df, variables: Sequence[str], target: str, estimator: str = "dr", odds: str = "logistic",
                  cc_model: str = "saturated", cluster=None, weights=None, level: float = 0.95) -> dict:
    """Standard errors for P(target = y) that allow for the estimated nuisance models (Tchetgen
    Tchetgen, Wang & Sun 2018, Theorem 4).

    The theorem's sandwich uses the influence of each record on (beta, alpha, eta) together. Here
    that influence is computed directly: the derivative of the whole estimator, nuisance fits
    included, with respect to each distinct record's weight (the infinitesimal jackknife), summed
    within clusters. It needs no bootstrap, and it is valid under the same union model as the
    estimator: either the odds model or the complete-case model may be wrong for "dr"."""
    import pandas as pd
    from scipy.stats import norm

    variables = list(variables)
    w = np.ones(len(df)) if weights is None else np.asarray(weights, dtype=float)
    codes, levels = _codes(df, variables)
    uniq, inverse = np.unique(codes, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    counts = np.bincount(inverse, w, len(uniq))
    table = pd.DataFrame({v: [levels[v][c] if c >= 0 else np.nan for c in uniq[:, j]] for j, v in enumerate(variables)})

    def beta(n):
        f = ccmv_fit(table, variables, odds=odds, cc_model=cc_model, weights=n)
        return np.array([ccmv_estimate(f, lambda g, k=k: g[target] == k, estimator) for k in range(len(levels[target]))])

    est = beta(counts)
    grad = np.zeros((len(uniq), len(est)))
    for c in range(len(uniq)):
        if counts[c] <= 0:
            continue
        h = 1e-3 * counts[c]
        up, down = counts.copy(), counts.copy()
        up[c] += h
        down[c] -= h
        grad[c] = (beta(up) - beta(down)) / (2 * h)
    if cluster is None:
        variance = np.sum(counts[:, None] * grad ** 2, axis=0)
    else:
        g = pd.factorize(np.asarray(cluster))[0]
        variance = np.array([np.sum(np.bincount(g, w * grad[inverse, j]) ** 2) for j in range(len(est))])
    se = np.sqrt(variance)
    z = float(norm.ppf(1 - (1 - level) / 2))
    keys = levels[target]
    return {"target": target, "estimator": estimator, "odds": odds, "cc_model": cc_model, "distribution": {y: float(b) for y, b in zip(keys, est)},
            "se": {y: float(x) for y, x in zip(keys, se)},
            "intervals": {y: (max(float(b - z * x), 0.0), min(float(b + z * x), 1.0)) for y, b, x in zip(keys, est, se)}}


def ccmv_distribution(df, variables: Sequence[str], target: str, estimator: str = "dr", odds: str = "logistic",
                      cc_model: str = "saturated", bootstrap: int = 0, seed: int = 0, level: float = 0.95, cluster=None,
                      weights=None) -> dict:
    """P(target = y) for each recorded y under CCMV, with bootstrap intervals. `weights` are record
    weights; the bootstrap multiplies them. For the paper's analytic variance, see ccmv_variance."""
    from amr_identifiability.prevalence import poisson_replicates

    w0 = np.ones(len(df)) if weights is None else np.asarray(weights, dtype=float)

    def run(weights):
        f = ccmv_fit(df, variables, odds=odds, cc_model=cc_model, weights=weights)
        return {y: ccmv_estimate(f, lambda g, k=k: g[target] == k, estimator) for k, y in enumerate(f.levels[target])}, f

    est, f = run(w0)
    out = {"target": target, "estimator": estimator, "odds": odds, "cc_model": cc_model, "distribution": est, "intervals": {},
           "patterns": [[variables[k] for k in p] for p in f.patterns]}
    if bootstrap:
        groups = np.asarray(cluster) if cluster is not None else np.arange(len(df))
        draws = {y: [] for y in est}
        for rep in poisson_replicates(groups, bootstrap, seed):
            try:
                d, _ = run(w0 * rep)
            except (ZeroDivisionError, np.linalg.LinAlgError):
                d = {y: np.nan for y in est}
            for y in est:
                draws[y].append(d[y])
        a = (1 - level) / 2
        for y, v in draws.items():
            v = np.asarray(v, dtype=float)
            if np.isfinite(v).mean() >= 0.95:
                v = v[np.isfinite(v)]
                out["intervals"][y] = (float(np.quantile(v, a)), float(np.quantile(v, 1 - a)))
    return out


# ---------------------------------------------------------------------- the odds-ratio view of the full law


def missingness_odds_ratios(pw: PatternWeights):
    """The identified missingness law in the odds-ratio parameterisation of Nabi, Bhattacharya &
    Shpitser (2020, Section 4; Chen 2007).

    Under no self-censoring and no colluders,
        P(R = r | x) / P(nothing missing | x) = Π_{∅ ≠ S ⊆ M(r)} η_S(x_{-S}),
    where M(r) is the set of missing variables, and each factor is free of the variables it
    concerns:
        |S| = 1   η_k   = odds that X_k is missing, given every other variable recorded, at x_{-k}
        |S| = 2   η_kl  = odds ratio between R_k and R_l, given the others recorded, at x_{-kl}
        |S| ≥ 3   ratios of odds ratios (higher-order interactions)
    These are the pattern model's η (pattern_weights). Returns one row per term and value of the
    variables it depends on.
    """
    import pandas as pd

    rows = []
    for S, arr in pw.eta.items():
        others = [v for v in pw.variables if v not in S]
        kind = {1: "odds of missing", 2: "odds ratio"}.get(len(S), f"{len(S)}-way ratio of odds ratios")
        grid = itertools.product(*(range(len(pw.levels[v])) for v in others)) if others else [()]
        a = np.asarray(arr)
        for idx in grid:
            rows.append({"indicators": ", ".join("R_" + v for v in S), "kind": kind,
                         "at": ", ".join(f"{v}={pw.levels[v][i]}" for v, i in zip(others, idx)) or "-",
                         "value": float(a[idx] if idx else a)})
    return pd.DataFrame(rows)


def missingness_law(pw: PatternWeights):
    """P(R = r | x) for every pattern r (the set of missing variables) and every x, rebuilt from the
    odds-ratio terms: P(M | x) = Π_{S ⊆ M} η_S / Σ_{M'} Π_{S ⊆ M'} η_S."""
    import pandas as pd

    shape = tuple(len(pw.levels[v]) for v in pw.variables)
    partial = sorted({v for S in pw.eta for v in S}, key=pw.variables.index)
    pats = [()] + [M for k in range(1, len(partial) + 1) for M in itertools.combinations(partial, k)]
    term = {}
    for M in pats:
        t = np.ones(shape)
        for S, arr in pw.eta.items():
            if set(S) <= set(M):
                t = t * _expand(np.asarray(arr), tuple(pw.variables.index(v) for v in S), shape)
        term[M] = t
    total = sum(term.values())
    rows = []
    for idx in itertools.product(*(range(s) for s in shape)):
        x = {v: pw.levels[v][i] for v, i in zip(pw.variables, idx)}
        for M in pats:
            rows.append({**x, "missing": ", ".join(M) or "none", "probability": float(term[M][idx] / total[idx])})
    return pd.DataFrame(rows)
