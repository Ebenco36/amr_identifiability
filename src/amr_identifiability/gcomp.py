"""Sequential g-computation: estimate a sequential-factorisation formula (Theorem 1) by fitting a
model for each partially observed factor and averaging over the records' own covariates.

The engine's formula for P(Y = y) has the form

    Σ_{h, z}  P(Y* = y | h, z, R = 0) Π_j P(H_j* = h_j | ..., R_j = 0)  ·  P(z)

where the H_j are partially observed helpers (upstream results) and z the fully observed
covariates, written as a chain of conditionals P(z_1 | ...) P(z_2 | ...) ... With many covariates
most strata of z are empty, so the chain cannot be evaluated cell by cell (the plug-in and the
logistic-factor estimators then fail on positivity). This estimator uses the identity

    Σ_z P(z) f(z) = E[f(Z)]

and averages over the records instead: each partially observed factor gets a ridge logistic model
(main effects, one-hot), fitted on the records its condition selects (indicators at 0, the
conditioning variables recorded), and each record contributes Σ_h Π P̂(...) at its own z. Empty
strata never enter. The cost is a modelling assumption: main-effects factor models.

    est = sequential_gcomp(expr, frame, "Yk", levels)       # {level code: estimate}
"""

from __future__ import annotations

import itertools
from typing import Mapping

import numpy as np

from amr_identifiability.mgraph import PROXY_SUFFIX
from amr_identifiability.prevalence import _logistic


class NotSequential(ValueError):
    """The formula is not a sequential factorisation this estimator can handle."""


def _terms(expr: dict):
    over = []
    body = expr
    if body["t"] == "sum":
        over = list(body["over"])
        body = body["body"]
    factors = body["factors"] if body["t"] == "prod" else [body]
    if any(f["t"] != "P" or len(f["vars"]) != 1 or f.get("do") for f in factors):
        raise NotSequential("the formula is not a sum of products of single-variable conditionals")
    return over, factors


def _onehot(codes: np.ndarray, sizes: list[int]) -> np.ndarray:
    cols = [np.ones(len(codes))]
    for j, k in enumerate(sizes):
        for lv in range(1, k):
            cols.append((codes[:, j] == lv).astype(float))
    return np.column_stack(cols)


def sequential_gcomp(expr: dict, frame, target_symbol: str, levels: Mapping[str, int], fixed: Mapping[str, int] | None = None,
                     weights=None, ridge: float = 1e-4) -> dict[int, float]:
    """P(target = k) for every k, by sequential g-computation.

    `frame` is in the engine's naming (X_star, R_X), coded 0..k-1 (MissingDataModel.frame());
    `levels` gives the number of values of each column (a proxy's levels exclude "missing");
    `fixed` gives values for free symbols other than the target (the model's `given`).
    """
    fixed = dict(fixed or {})
    over, factors = _terms(expr)
    w_all = np.ones(len(frame)) if weights is None else np.asarray(weights, dtype=float)
    model_terms, z_terms = [], []
    for f in factors:
        col, sym = f["vars"][0]
        (model_terms if col.endswith(PROXY_SUFFIX) else z_terms).append(f)
    z_syms = {f["vars"][0][1] for f in z_terms}
    helper_syms = [s for s in over if s not in z_syms]
    # the covariate chain must only condition on covariates (and fixed values): it is then P(z | fixed)
    for f in z_terms:
        for c, v in f["given"]:
            if isinstance(v, str) and v not in z_syms and v not in fixed:
                raise NotSequential(f"the factor for {f['vars'][0][0]} conditions on {v}, which is not a covariate")
    sym_col = {}
    for f in factors:
        for c, v in [f["vars"][0]] + list(f["given"]):
            if isinstance(v, str):
                sym_col.setdefault(v, c)
    # rows the average runs over: those matching the fixed values (e.g. the site)
    keep = np.ones(len(frame), dtype=bool)
    for s, val in fixed.items():
        if s in sym_col:
            keep &= frame[sym_col[s]].to_numpy() == val
    base = frame[keep]
    w_base = w_all[keep]
    if not len(base):
        raise ZeroDivisionError("no records match the fixed values")

    # fit one model per partially observed factor
    fits = []
    for f in model_terms:
        col, sym = f["vars"][0]
        rows = frame[col].notna().to_numpy()
        feats = []
        for c, v in f["given"]:
            if isinstance(v, str):
                feats.append((c, v))
            else:
                rows &= frame[c].to_numpy() == v
        for c, _ in feats:
            rows &= frame[c].notna().to_numpy()
        sub = frame[rows]
        sizes = [levels[c] for c, _ in feats]
        X = _onehot(sub[[c for c, _ in feats]].to_numpy(dtype=int), sizes) if feats else np.ones((len(sub), 1))
        y = sub[col].to_numpy(dtype=int)
        k = levels[col]
        betas = []
        for lv in range(k if k > 2 else 1):
            target = (y == (lv if k > 2 else 1)).astype(float)
            betas.append(_logistic(X, target, ridge, w_all[rows]))
        fits.append({"col": col, "sym": sym, "feats": feats, "sizes": sizes, "betas": betas, "k": k})

    def prob(fit, env_cols: dict, n: int):
        """P(var = env[sym] | given) for every base record, as arrays over the k values."""
        if fit["feats"]:
            codes = np.column_stack([env_cols[v] for _, v in fit["feats"]])
            X = _onehot(codes, fit["sizes"])
        else:
            X = np.ones((n, 1))
        ps = [1 / (1 + np.exp(-np.clip(X @ b, -30, 30))) for b in fit["betas"]]
        if fit["k"] == 2:
            return np.column_stack([1 - ps[0], ps[0]])
        P = np.column_stack(ps)
        return P / P.sum(axis=1, keepdims=True)

    n = len(base)
    env_base = {s: base[sym_col[s]].to_numpy(dtype=int) for s in z_syms if s in sym_col}
    for s, val in fixed.items():
        env_base[s] = np.full(n, val)
    helper_levels = [range(levels[sym_col[h]]) for h in helper_syms]
    out = {}
    for k in range(levels[sym_col[target_symbol]]):
        total = np.zeros(n)
        for combo in itertools.product(*helper_levels):
            env = dict(env_base)
            for h, v in zip(helper_syms, combo):
                env[h] = np.full(n, v)
            env[target_symbol] = np.full(n, k)
            term = np.ones(n)
            for fit in fits:
                P = prob(fit, env, n)
                term *= P[np.arange(n), env[fit["sym"]]]
            total += term
        out[k] = float((w_base * total).sum() / w_base.sum())
    return out
