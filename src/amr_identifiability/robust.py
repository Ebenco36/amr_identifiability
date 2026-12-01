"""Doubly robust estimation when the target is missing at random given recorded covariates.

When the graph implies Y independent of R_Y given a set C of fully observed variables, the
identifying formula is P(Y = k) = sum_c P(Y = k | c, R_Y = 0) P(c). With many strata the plug-in
fails (empty cells) and a smoothed outcome model is biased if it is misspecified. The augmented
inverse-probability-weighted estimator (Robins, Rotnitzky & Zhao 1994; Bang & Robins 2005)

    psi_k = E[ m_k(C) + 1{R_Y = 0} / pi(C) * (1{Y = k} - m_k(C)) ]

with m_k(C) = P(Y = k | C, R_Y = 0) and pi(C) = P(R_Y = 0 | C), is consistent when either model
is right, and efficient when both are. Both are ridge logistic regressions on one-hot C (main
effects, or with pairwise interactions). The interval is from the influence function (summed
within clusters when given), or a percentile bootstrap.
"""

from __future__ import annotations

import itertools

import numpy as np

from amr_identifiability.mgraph import R_PREFIX


def adjustment_set(g, target: str, measured) -> list[str] | None:
    """A set C of fully observed variables with the target independent of R_target given C:
    R_target's fully observed parents if they suffice, else every fully observed variable."""
    if target not in g.partially_observed:
        return None
    r = R_PREFIX + target
    vo = sorted(g.fully_observed & set(measured))
    for C in (sorted(set(g.parents(r)) & set(vo)), vo):
        if g.is_d_separated({target}, {r}, set(C)):
            return C
    return None


def _design(df, C, interactions: bool):
    cols = [np.ones(len(df))]
    dummies = []
    for c in C:
        lv = sorted(df[c].unique().tolist())
        d = [(df[c].to_numpy() == v).astype(float) for v in lv[1:]]
        dummies.append(d)
        cols += d
    if interactions:
        for a, b in itertools.combinations(range(len(dummies)), 2):
            for x, y in itertools.product(dummies[a], dummies[b]):
                cols.append(x * y)
    return np.column_stack(cols)


def aipw(df, target: str, C, weights=None, interactions: bool = False, ridge: float = 1e-4, clip: float = 1e-3,
         cluster=None, level: float = 0.95, bootstrap: int = 0, seed: int = 0) -> dict:
    """P(target = k) for each recorded k by AIPW; df has NaN where the target is missing."""
    from scipy.stats import norm

    from amr_identifiability.prevalence import _logistic, poisson_replicates

    levels = sorted(df[target].dropna().unique().tolist())
    X = _design(df, list(C), interactions)
    rec = df[target].notna().to_numpy()
    y = df[target].to_numpy()
    w0 = np.ones(len(df)) if weights is None else np.asarray(weights, dtype=float)

    def fit(w):
        pi = 1 / (1 + np.exp(-np.clip(X @ _logistic(X, rec.astype(float), ridge, w), -30, 30)))
        pi = np.clip(pi, clip, 1)
        phis, ms = {}, {}
        for k in levels:
            yk = (y == k).astype(float)
            if len(levels) == 2 and k == levels[0]:
                continue
            beta = _logistic(X[rec], yk[rec], ridge, w[rec])
            ms[k] = 1 / (1 + np.exp(-np.clip(X @ beta, -30, 30)))
        if len(levels) == 2:
            ms[levels[0]] = 1 - ms[levels[1]]
        else:                                   # one-vs-rest, renormalised
            tot = sum(ms.values())
            ms = {k: v / tot for k, v in ms.items()}
        for k in levels:
            yk = np.where(rec, (y == k).astype(float), 0.0)
            phis[k] = ms[k] + rec / pi * (yk - ms[k])
        est = {k: float(np.average(phis[k], weights=w)) for k in levels}
        return est, phis, pi

    est, phis, pi = fit(w0)
    out = {"distribution": est, "intervals": {}, "within": list(C),
           "min_propensity": float(pi.min()), "clipped": int((pi <= clip).sum())}
    z = norm.ppf(0.5 + level / 2)
    groups = np.asarray(cluster) if cluster is not None else np.arange(len(df))
    if bootstrap:
        draws = {k: [] for k in levels}
        for rep in poisson_replicates(groups, bootstrap, seed):
            e, *_ = fit(w0 * rep)
            for k in levels:
                draws[k].append(e[k])
        a = (1 - level) / 2
        for k, v in draws.items():
            out["intervals"][k] = (float(np.quantile(v, a)), float(np.quantile(v, 1 - a)))
    else:
        N = w0.sum()
        _, inv = np.unique(groups, return_inverse=True)
        for k in levels:
            infl = w0 * (phis[k] - est[k]) / N
            per = np.bincount(inv, weights=infl)
            se = float(np.sqrt(np.sum(per ** 2)))
            out["intervals"][k] = (est[k] - z * se, est[k] + z * se)
    return out
