"""Sensitivity to self-masking: how the prevalence changes if missing results differ from recorded ones.

Under M3 (the downstream result affects its own reporting, Yk -> R_Yk) the prevalence is not
recoverable (Theorem 3): no data can tell how resistant the unreported isolates are. A
sensitivity analysis makes that one unknown explicit (Mohan & Pearl 2021, Section 3.4:
assumptions beyond the graph). With the exponential tilt

    odds(Y = 1 | x, R_Y = 1) = exp(lambda) * odds(Y = 1 | x, R_Y = 0)

where x is everything the recovery formula conditions on in Y's factor,
    P(Y = 1 | x) = q p0 + (1 - q) expit(logit(p0) + lambda),
    p0 = P(Y* = 1 | x, R_Y = 0),  q = P(R_Y = 0 | x),
and lambda = 0 is the graph's own formula (Y independent of R_Y given x). lambda > 0: unreported
isolates are more often resistant than reported ones with the same x; lambda < 0: less often.
The tilt is the same as a selection model logit P(R_Y = 1 | Y, x) = h(x) + lambda Y.

`curve` evaluates the sequential-factorisation formula with Y's factor tilted, for a grid of
lambda, on the same bootstrap replicates as the main estimates. `prior_summary` averages over
a prior for lambda (for example from what is known about reporting rules).
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from amr_identifiability.estimand import evaluate
from amr_identifiability.mgraph import PROXY_SUFFIX, R_PREFIX
from amr_identifiability.prevalence import Coded, LogisticTable, _domains, expression_columns, target_symbol


def _expit(v: float) -> float:
    return 1.0 / (1.0 + math.exp(-v))


class TiltTable:
    """A table whose P(Y* | x, R_Y = 0) answers P(Y | x) under the tilt with parameter lam."""

    def __init__(self, base, target: str, lam: float) -> None:
        self.base, self.star, self.ind, self.lam = base, target + PROXY_SUFFIX, R_PREFIX + target, float(lam)

    def prob(self, event):
        return self.base.prob(event)

    def levels(self, column):
        return self.base.levels(column)

    def conditional(self, event, given):
        if self.lam == 0 or list(event) != [self.star] or given.get(self.ind) != 0:
            return self.base.conditional(event, given)
        p0 = self.base.conditional({self.star: 1}, given)
        rest = {c: v for c, v in given.items() if c != self.ind}
        q = self.base.conditional({self.ind: 0}, rest)
        p0c = min(max(p0, 1e-12), 1 - 1e-12)
        p1 = _expit(math.log(p0c / (1 - p0c)) + self.lam)
        py = q * p0 + (1 - q) * p1
        return py if event[self.star] == 1 else 1 - py


def tilted(expr: dict, coded: Coded, target: str, lam: float, kind: str = "plugin", weights=None) -> float:
    binding = expression_columns(expr)
    c = coded if weights is None else coded.reweighted(weights)
    base = c.table() if kind == "plugin" else LogisticTable(c)
    return evaluate(expr, TiltTable(base, target, lam), {target_symbol(expr, target): 1}, domains=_domains(binding, coded))


def curve(data, target: str, layers: dict, lambdas: Sequence[float], weights=None, replicates=None,
          kinds: Sequence[str] = ("plugin", "logistic"), level: float = 0.95, graph=None, max_terms: float = 5e6) -> dict | None:
    """Prevalence for each lambda, with intervals: Y's factor tilted in the sequential factorisation
    or, when its sums are too large to enumerate (many covariates), in the R-factorisation weighting
    form (needs `graph`). "plugin" uses frequencies, "logistic" logistic factors; `route` says which
    formula was tilted.

    `weights` are the counts of the rows (cells); `replicates` (bootstrap x rows) are the
    bootstrap counts of the same rows.

    Returns None when no route applies (no formula, or Y is not conditioned on R_Y = 0).
    """
    from amr_identifiability.prevalence import _sum_size, rfactor_curve

    lo, hi = (1 - level) / 2, 1 - (1 - level) / 2
    seq = layers.get("sequential") or {}
    rf = layers.get("rfactorisation") or {}
    along = None
    if seq.get("found"):
        expr = seq["expr"]
        binding = expression_columns(expr)
        if target + PROXY_SUFFIX in binding and R_PREFIX + target in binding:
            coded = Coded.from_frame(data, sorted(binding), weights=weights)
            symbol, domains = target_symbol(expr, target), _domains(binding, coded)
            if _sum_size(expr, domains) <= max_terms:
                route = "sequential"
                base_w = coded.w()

                def along(w, kind):
                    """The curve for one set of counts: the table (and its logistic fits) is built once and
                    reused for every lambda."""
                    c = coded.reweighted(w)
                    try:
                        base = c.table() if kind == "plugin" else LogisticTable(c)
                    except ZeroDivisionError:
                        return [None] * len(lambdas)
                    row = []
                    for lam in lambdas:
                        try:
                            row.append(evaluate(expr, TiltTable(base, target, lam), {symbol: 1}, domains=domains))
                        except ZeroDivisionError:
                            row.append(None)
                    return row
    if along is None and rf.get("found") and graph is not None and R_PREFIX + target in graph.nodes:
        route = "rfactorisation"
        base_w = np.ones(len(data)) if weights is None else np.asarray(weights, dtype=float)

        def along(w, kind):
            try:
                return [r["value"] for r in rfactor_curve(data, graph, rf, target, lambdas, smooth=kind == "logistic", weights=w)]
            except (ZeroDivisionError, ValueError):
                return [None] * len(lambdas)
    if along is None:
        return None
    out = {"lambdas": [float(v) for v in lambdas], "kinds": {}, "route": route}
    for kind in kinds:
        point = along(base_w, kind)
        D = None
        if replicates is not None and len(replicates):
            D = np.asarray([[np.nan if v is None else v for v in along(np.asarray(rw, dtype=float), kind)] for rw in replicates],
                           dtype=float)
        ints = None
        if D is not None:
            ints = []
            for j in range(len(lambdas)):
                col = D[:, j][np.isfinite(D[:, j])]
                ints.append([float(np.quantile(col, lo)), float(np.quantile(col, hi))] if len(col) >= 0.95 * len(D) else None)
        out["kinds"][kind] = {"value": point, "interval": ints, "draws": D.tolist() if D is not None else None}
    return out


def prior_weights(lambdas: Sequence[float], prior: dict | None) -> np.ndarray | None:
    """Weights on the grid for a prior: {"normal": [mean, sd]} or {"weights": [...]} (one per lambda)."""
    if not prior:
        return None
    lam = np.asarray(lambdas, dtype=float)
    if "weights" in prior:
        w = np.asarray(prior["weights"], dtype=float)
        if len(w) != len(lam):
            raise ValueError("the prior needs one weight per lambda")
    elif "normal" in prior:
        m, sd = prior["normal"]
        w = np.exp(-0.5 * ((lam - m) / sd) ** 2)
    else:
        raise ValueError('a prior is {"normal": [mean, sd]} or {"weights": [...]}')
    if w.sum() <= 0:
        raise ValueError("the prior has no weight on the grid")
    return w / w.sum()


def prior_summary(c: dict, prior: dict | None, kind: str = "logistic", level: float = 0.95, seed: int = 0) -> dict | None:
    """The prevalence averaged over the prior for lambda, with an interval that combines sampling
    (bootstrap) and prior uncertainty: each bootstrap replicate is paired with a lambda drawn
    from the prior."""
    w = prior_weights(c["lambdas"], prior)
    k = c["kinds"].get(kind)
    if w is None or not k:
        return None
    vals = np.asarray([np.nan if v is None else v for v in k["value"]], dtype=float)
    out = {"kind": kind, "prior": prior, "mean": float(np.nansum(w * vals) / w[np.isfinite(vals)].sum())}
    if k["draws"]:
        D = np.asarray(k["draws"], dtype=float)
        rng = np.random.default_rng(seed)
        pick = rng.choice(len(w), size=len(D), p=w)
        mixed = D[np.arange(len(D)), pick]
        mixed = mixed[np.isfinite(mixed)]
        lo, hi = (1 - level) / 2, 1 - (1 - level) / 2
        if len(mixed):
            out["interval"] = [float(np.quantile(mixed, lo)), float(np.quantile(mixed, hi))]
    return out


def tipping_point(c: dict, threshold: float, kind: str = "logistic") -> float | None:
    """The smallest |lambda| on the grid at which the prevalence crosses `threshold` (None if never)."""
    vals = c["kinds"][kind]["value"]
    lam = c["lambdas"]
    base = None
    for j, l0 in enumerate(lam):
        if l0 == 0:
            base = vals[j]
    if base is None:
        return None
    order = sorted(range(len(lam)), key=lambda j: abs(lam[j]))
    for j in order:
        v = vals[j]
        if v is not None and (v - threshold) * (base - threshold) < 0:
            return float(lam[j])
    return None
