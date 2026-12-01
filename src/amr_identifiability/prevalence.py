"""Estimate a prevalence from incomplete data with the engine's recovery formula.

The engine (Mohan & Pearl 2021) gives an estimand: an expression over the distribution of
the recorded data. Two estimators of that one estimand are computed here:

    plug-in    every probability in the formula replaced by its frequency in the data
               (Remark 1 of the paper). Needs records in every stratum the formula uses.
    logistic   each conditional probability of a binary result replaced by a main-effects
               logistic regression fitted on the records that meet the formula's R = 0
               conditions. Works with sparse strata, at the price of a model assumption
               (no interactions between the conditioning variables).

Both are compared with the complete-case estimate (results present only). Confidence
intervals come from a Poisson bootstrap of patients (each patient's orders share one Poisson(1)
count per replicate), since one patient can have several orders. When the formula's assumptions fail, every one of these numbers is biased; the
assumptions are listed by `dagitty_bridge.formula_assumptions`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

import numpy as np

from amr_identifiability.estimand import Table, evaluate, free_symbols
from amr_identifiability.mgraph import PROXY_SUFFIX, R_PREFIX, MGraph

MISSING = -1  # code of an empty proxy before tables are built


def target_symbol(expr: dict, target: str) -> str:
    """The symbol that stands for the target's value: the formula's one free symbol.

    A column can carry several symbols (the target's value, and a copy summed over in a ratio's
    denominator), so the symbol is taken from the formula's free symbols, never from the column.
    """
    free = free_symbols(expr)
    if len(free) == 1:
        return next(iter(free))
    if target in free:
        return target
    raise ValueError(f"the formula for P({target}) has free symbols {sorted(free)}; expected one")


def expression_columns(expr: dict) -> dict[str, set[str]]:
    """Columns the expression reads, and the symbols bound to each."""
    out: dict[str, set[str]] = {}

    def go(e):
        t = e["t"]
        if t == "P":
            for part in ("vars", "given"):
                for c, v in e.get(part, []):
                    out.setdefault(c, set())
                    if isinstance(v, str):
                        out[c].add(v)
        elif t == "sum":
            go(e["body"])
        elif t in ("prod", "add"):
            for f in e["factors" if t == "prod" else "terms"]:
                go(f)
        elif t == "frac":
            go(e["num"])
            go(e["den"])

    go(expr)
    return out


@dataclass
class Coded:
    """Integer-coded columns: values 0..k-1, and k for an empty proxy."""

    columns: tuple[str, ...]
    codes: np.ndarray            # rows x columns
    levels: tuple[int, ...]      # observed levels per column (an empty proxy adds one more)
    weights: np.ndarray | None = None   # a count per row (cells of a count table); None = 1 each

    @classmethod
    def from_frame(cls, data, columns: Sequence[str], weights=None) -> "Coded":
        cols, levels = tuple(columns), []
        codes = np.empty((len(data), len(cols)), dtype=np.int64)
        for j, c in enumerate(cols):
            raw = np.asarray(data[c], dtype=float)
            empty = np.isnan(raw)
            if empty.any() and not c.endswith(PROXY_SUFFIX):
                raise ValueError(f"{c}: {int(empty.sum())} empty values, but only proxies may be empty")
            vals = raw[~empty]
            if len(vals) and (vals != np.round(vals)).any():
                raise ValueError(f"{c}: values must be integer codes")
            k = int(vals.max()) + 1 if len(vals) else 1
            if c.endswith(PROXY_SUFFIX):
                k = max(k, 2)
            codes[:, j] = np.where(empty, k, np.nan_to_num(raw)).astype(np.int64)
            levels.append(k)
        w = None if weights is None else np.asarray(weights, dtype=float)
        return cls(cols, codes, tuple(levels), w)

    def subset(self, rows: np.ndarray) -> "Coded":
        return Coded(self.columns, self.codes[rows], self.levels, None if self.weights is None else self.weights[rows])

    def reweighted(self, weights) -> "Coded":
        """The same cells with other counts (a bootstrap replicate)."""
        return Coded(self.columns, self.codes, self.levels, np.asarray(weights, dtype=float))

    def w(self) -> np.ndarray:
        return np.ones(len(self.codes)) if self.weights is None else self.weights

    def table(self, dense_limit: int = 2_000_000):
        """The frequency table: dense when small, otherwise sparse (SparseTable)."""
        shape = tuple(k + 1 if c.endswith(PROXY_SUFFIX) else k for c, k in zip(self.columns, self.levels))
        if int(np.prod([float(x) for x in shape])) > dense_limit:
            return SparseTable(self.columns, self.codes, shape, self.weights)
        counts = np.zeros(shape)
        np.add.at(counts, tuple(self.codes.T), self.w())
        if counts.sum() <= 0:
            raise ZeroDivisionError("no records (all counts are 0)")
        return Table(self.columns, counts / counts.sum())


class SparseTable:
    """Frequencies over many columns without the full array: each marginal is counted from the
    rows when first needed. Same interface as estimand.Table (prob, conditional, levels)."""

    def __init__(self, columns, codes: np.ndarray, shape, weights=None) -> None:
        self.columns = tuple(columns)
        self.codes = codes
        self.shape = tuple(shape)
        self._axis = {c: j for j, c in enumerate(self.columns)}
        self._marginals: dict[tuple, dict] = {}
        self.weights = np.ones(len(codes)) if weights is None else np.asarray(weights, dtype=float)
        self.n = float(self.weights.sum())

    def _marginal(self, cols: tuple[str, ...]) -> dict:
        """Weighted counts of each combination of `cols`, keyed by the combination's mixed-radix
        number (a Python int, so any number of columns fits)."""
        if cols not in self._marginals:
            js = [self._axis[c] for c in cols]
            values, inverse = np.unique(self.codes[:, js], axis=0, return_inverse=True)
            counts = np.bincount(inverse.reshape(-1), weights=self.weights, minlength=len(values))
            keys = [self._key(cols, row) for row in values.tolist()]
            self._marginals[cols] = dict(zip(keys, counts.tolist()))
        return self._marginals[cols]

    def _key(self, cols: tuple[str, ...], values) -> int:
        k = 0
        for c, v in zip(cols, values):
            k = k * self.shape[self._axis[c]] + int(v)
        return k

    def prob(self, event) -> float:
        cols = tuple(sorted(event))
        if not cols:
            return 1.0
        return self._marginal(cols).get(self._key(cols, [event[c] for c in cols]), 0) / self.n

    def conditional(self, event, given) -> float:
        for c in set(event) & set(given):
            if event[c] != given[c]:
                return 0.0
        den = self.prob(given)
        if den <= 0:
            raise ZeroDivisionError(f"P({dict(given)}) = 0: the estimand needs data in this stratum (positivity)")
        return self.prob({**given, **event}) / den

    def levels(self, column: str) -> int:
        return self.shape[self._axis[column]]


class LogisticTable:
    """A table whose conditional probabilities of binary results come from logistic models.

    For P(V = v | given), the indicator columns in `given` select the records (those with the
    stated R values), the other columns are regressors with one dummy per level, and V must
    have two observed levels. Anything else falls back to the frequencies.
    """

    def __init__(self, coded: Coded, ridge: float = 1e-4) -> None:
        self.coded = coded
        self.empirical = coded.table()
        self._index = {c: j for j, c in enumerate(coded.columns)}
        self._fits: dict[tuple, tuple[np.ndarray, list[tuple[int, int]]] | None] = {}
        self.ridge = ridge

    def prob(self, event: Mapping[str, int]) -> float:
        return self.empirical.prob(event)

    def levels(self, column: str) -> int:
        return self.empirical.levels(column)

    def conditional(self, event: Mapping[str, int], given: Mapping[str, int]) -> float:
        regressors = sorted(c for c in given if not c.startswith(R_PREFIX))
        if len(event) != 1 or not regressors:
            return self.empirical.conditional(event, given)
        (col, val), = event.items()
        if self.coded.levels[self._index[col]] != 2:
            return self.empirical.conditional(event, given)
        select = tuple(sorted((c, v) for c, v in given.items() if c.startswith(R_PREFIX)))
        key = (col, tuple(regressors), select)
        if key not in self._fits:
            self._fits[key] = self._fit(col, regressors, select)
        fit = self._fits[key]
        if fit is None:
            return self.empirical.conditional(event, given)
        beta, dummies = fit
        x = np.array([1.0] + [float(given[regressors[j]] == lvl) for j, lvl in dummies])
        p1 = 1.0 / (1.0 + np.exp(-x @ beta))
        return float(p1 if val == 1 else 1.0 - p1)

    def _fit(self, col, regressors, select):
        codes = self.coded.codes
        rows = np.ones(len(codes), dtype=bool)
        for c, v in select:
            rows &= codes[:, self._index[c]] == v
        y_col = codes[:, self._index[col]]
        rows &= y_col < 2
        for c in regressors:
            rows &= codes[:, self._index[c]] < self.coded.levels[self._index[c]]
        if rows.sum() < 1:
            return None
        sub = codes[rows]
        dummies, columns = [], [np.ones(rows.sum())]
        for j, c in enumerate(regressors):
            vals = sub[:, self._index[c]]
            for lvl in range(1, self.coded.levels[self._index[c]]):
                dummies.append((j, lvl))
                columns.append((vals == lvl).astype(float))
        X = np.column_stack(columns)
        y = (sub[:, self._index[col]] == 1).astype(float)
        w = self.coded.w()[rows]
        if w.sum() <= 0:
            return None
        return _logistic(X, y, self.ridge, w), dummies


def _logistic(X: np.ndarray, y: np.ndarray, ridge: float, w: np.ndarray | None = None, iterations: int = 50) -> np.ndarray:
    """Newton–Raphson for a ridge-penalised logistic regression (intercept unpenalised).

    `w` are counts: a row with count k is the same as k identical rows, so fitting on the cells of
    a count table gives the fit on the records.
    """
    w = np.ones(len(y)) if w is None else np.asarray(w, dtype=float)
    beta = np.zeros(X.shape[1])
    pen = np.full(X.shape[1], ridge * w.sum())
    pen[0] = 0.0
    for _ in range(iterations):
        p = 1.0 / (1.0 + np.exp(-np.clip(X @ beta, -30, 30)))
        grad = X.T @ (w * (y - p)) - pen * beta
        hess = (X * (w * p * (1 - p))[:, None]).T @ X + np.diag(pen + 1e-10)
        step = np.linalg.solve(hess, grad)
        beta += step
        if np.abs(step).max() < 1e-10:
            break
    return beta


@dataclass
class Prevalence:
    target: str
    recoverable: bool | None
    method: str | None
    reason: str
    formula: str | None
    n: int
    n_observed: int
    complete_case: float
    plugin: float | None = None
    plugin_note: str = ""
    logistic: float | None = None
    intervals: dict[str, tuple[float, float]] = field(default_factory=dict)
    bootstrap: int = 0
    undefined: dict[str, float] = field(default_factory=dict)  # share of bootstrap samples without a value
    expr: dict | None = None


def _domains(binding: Mapping[str, set[str]], coded: Coded) -> dict[str, range]:
    out = {}
    for col, symbols in binding.items():
        k = coded.levels[coded.columns.index(col)]
        for s in symbols:
            out[s] = range(k)
    return out


def _estimate(expr, coded: Coded, binding, target_symbol: str, which: str) -> float:
    table = coded.table() if which == "plugin" else LogisticTable(coded)
    return evaluate(expr, table, {target_symbol: 1}, domains=_domains(binding, coded))


def estimate(graph: MGraph, data, target: str = "Yk", measured: Iterable[str] | None = None,
             bootstrap: int = 0, seed: int = 0, cluster: str = "anon_id", level: float = 0.95,
             recovery: dict | None = None, progress=None) -> Prevalence:
    """P(target = 1) from the data, by the engine's formula for the graph.

    `data` is the analysis table (see analysis_table.build). Nodes of the graph that are not in
    the data are treated as latent before the formula is derived. `recovery` reuses an engine
    result already computed for the same graph.
    """
    from amr_identifiability.analysis_table import measured_nodes
    from amr_identifiability.dagitty_bridge import analysis_graph
    from amr_identifiability.engine import recover

    g = analysis_graph(graph, measured if measured is not None else measured_nodes(data) & graph.nodes)
    r = recovery or recover(g, [target])
    star, ind = target + PROXY_SUFFIX, R_PREFIX + target
    observed = np.asarray(data[ind]) == 0
    cc = float(np.nanmean(np.asarray(data[star], dtype=float)[observed]))
    out = Prevalence(target, r.get("recoverable"), r.get("method"), r.get("reason", ""), r.get("text"),
                     len(data), int(observed.sum()), cc, expr=r.get("expr"))
    if not r.get("recoverable"):
        return out

    expr = r["expr"]
    binding = expression_columns(expr)
    missing = [c for c in binding if c not in data]
    if missing:
        raise KeyError(f"the formula reads columns the data does not have: {missing}")
    coded = Coded.from_frame(data, sorted(binding))
    symbol = target_symbol(expr, target)
    try:
        out.plugin = _estimate(expr, coded, binding, symbol, "plugin")
    except ZeroDivisionError as exc:
        out.plugin_note = f"not defined: {exc}"
    out.logistic = _estimate(expr, coded, binding, symbol, "logistic")

    if bootstrap:
        groups = np.asarray(data[cluster]) if cluster in data else np.arange(len(data))
        draws = {"complete_case": [], "plugin": [], "logistic": []}
        star_col = np.nan_to_num(np.asarray(data[star], dtype=float))
        for b, w in enumerate(poisson_replicates(groups, bootstrap, seed)):
            if progress:
                progress(b, bootstrap)
            w = w.astype(float)
            wo = w * observed
            draws["complete_case"].append(float((wo * (star_col == 1)).sum() / wo.sum()) if wo.sum() > 0 else np.nan)
            sub = coded.reweighted(w)
            if out.plugin is not None:
                try:
                    draws["plugin"].append(_estimate(expr, sub, binding, symbol, "plugin"))
                except ZeroDivisionError:
                    draws["plugin"].append(np.nan)
            try:
                draws["logistic"].append(_estimate(expr, sub, binding, symbol, "logistic"))
            except ZeroDivisionError:
                draws["logistic"].append(np.nan)
        lo, hi = (1 - level) / 2, 1 - (1 - level) / 2
        for k, v in draws.items():
            v = np.asarray(v, dtype=float)
            if len(v):
                out.undefined[k] = float(1 - np.isfinite(v).mean())
            if len(v) and np.isfinite(v).mean() >= 0.95:
                v = v[np.isfinite(v)]
                out.intervals[k] = (float(np.quantile(v, lo)), float(np.quantile(v, hi)))
        out.bootstrap = bootstrap
    return out


def clusters(groups) -> tuple[np.ndarray, list[np.ndarray]]:
    """The distinct cluster ids and the row indices of each."""
    uniq, inverse = np.unique(np.asarray(groups), return_inverse=True)
    order = np.argsort(inverse, kind="stable")
    bounds = np.flatnonzero(np.diff(inverse[order])) + 1
    return uniq, np.split(order, bounds)


# ---------------------------------------------------------------------- R-factorisation (Section 3.2)


def rfactor_estimate(data, graph: MGraph, rf: dict, target: str, rows: np.ndarray | None = None, level: int = 1,
                     smooth: bool = False, weights=None, tilt: float = 0.0) -> dict:
    """P(target = level) by R-factorisation, in its inverse-probability form.

    P(V) = P(V*, R = 0) / prod_i P(R_i = 0 | S_i), so for the target
        P(target = level) = sum_v P(V* = v, R = 0) [target = level] / prod_i P(R_i = 0 | S_i(v)),
    whose plug-in value is the share of records with every indicator 0 and target = level, each
    weighted by 1 / prod_i P^(R_i = 0 | S_i). This is the same number as evaluating the sum, without
    enumerating every v. `rf` is engine.layers(...)["rfactorisation"]. Factors recovered with
    do-calculus are evaluated as estimands at each record's values. Also returns the mean weight,
    which should be close to 1 when the model and the data agree.

    With `smooth`, each factor P(R_i = 0 | S_i) comes from a main-effects logistic regression on
    the records with its fixed indicators at 0, instead of the frequency in each cell: steadier
    when cells are small, at the price of a model assumption.

    `tilt` (lambda) is the self-masking sensitivity parameter: the target's own factor becomes
    P(R_target = 0 | S, target), with unreported results tilted against reported ones in each stratum
    S, P(y | S, R = 1) proportional to P(y | S, R = 0) exp(lambda y). Lambda = 0 is the graph's formula.

    `weights` gives a count for each row (cells of a count table, or a bootstrap replicate);
    `rows` (indices, repeats allowed) is the same as weights counting each index.
    """
    if weights is None and rows is not None:
        weights = np.bincount(np.asarray(rows), minlength=len(data)).astype(float)
    return rfactor_curve(data, graph, rf, target, [tilt], level=level, smooth=smooth, weights=weights)[0]


def rfactor_curve(data, graph: MGraph, rf: dict, target: str, lambdas, level: int = 1, smooth: bool = False,
                  weights=None) -> list[dict]:
    """rfactor_estimate for each lambda in `lambdas`: the factors are computed once and only the
    target's own factor changes with lambda."""
    import pandas as pd

    n_rows = len(data)
    w = np.ones(n_rows) if weights is None else np.asarray(weights, dtype=float)
    col = lambda v: v + PROXY_SUFFIX if v in graph.partially_observed else v  # noqa: E731
    own = R_PREFIX + target
    split = any(float(lam) != 0 for lam in lambdas)
    indicators = sorted(graph.indicators)
    complete = w > 0
    for r in indicators:
        complete &= data[r].to_numpy() == 0
    sub = data[complete]
    wc = w[complete]
    weight = np.ones(len(sub))
    r0 = q = None   # the target's factor, kept apart when lambda varies
    for f in rf["factors"]:
        given = [col(v) for v in f["given"]]
        if f.get("expr"):
            if split and f["indicator"] == own:
                raise ValueError(f"the factor of {own} comes from the do-calculus; the self-masking tilt needs a frequency factor")
            binding = expression_columns(f["expr"])
            coded = Coded.from_frame(data, sorted(binding), weights=w)
            table = coded.table()
            domains = _domains(binding, coded)
            keys = sub[given].astype(int).itertuples(index=False, name=None) if given else [()] * len(sub)
            memo, vals = {}, []
            for key in keys:
                if key not in memo:
                    memo[key] = evaluate(f["expr"], table, dict(zip(f["given"], key)), domains=domains)
                vals.append(memo[key])
            weight *= np.asarray(vals, dtype=float)
            continue
        in_pool = w > 0
        for z in f["zeros"]:
            in_pool &= data[z].to_numpy() == 0
        pool, pw = data[in_pool], w[in_pool]
        ok = (pool[f["indicator"]].to_numpy() == 0).astype(float)
        tilted = split and f["indicator"] == own
        if tilted:
            yp = (np.nan_to_num(pool[col(target)].to_numpy(dtype=float), nan=-1) == level).astype(float)
        if given and smooth:
            levels = {c: np.unique(pool[c].to_numpy()) for c in given}

            def design(fr):
                cols = [np.ones(len(fr))]
                for c in given:
                    v = fr[c].to_numpy()
                    for lvl in levels[c][1:]:
                        cols.append((v == lvl).astype(float))
                return np.column_stack(cols)

            share = 1 / (1 + np.exp(-np.clip(design(sub) @ _logistic(design(pool), ok, 1e-4, pw), -30, 30)))
            if tilted:
                seen = ok > 0
                qs = 1 / (1 + np.exp(-np.clip(design(sub) @ _logistic(design(pool[seen]), yp[seen], 1e-4, pw[seen]), -30, 30)))
        elif given:
            keys = [pool[c] for c in given]
            idx = pd.MultiIndex.from_frame(sub[given]) if len(given) > 1 else pd.Index(sub[given[0]])
            den = pd.Series(pw, index=pool.index).groupby(keys).sum()
            obs = pd.Series(pw * ok, index=pool.index).groupby(keys).sum()
            share = (obs / den).reindex(idx).to_numpy()
            if tilted:
                qs = (pd.Series(pw * ok * yp, index=pool.index).groupby(keys).sum() / obs).reindex(idx).to_numpy()
        else:
            share = np.full(len(sub), (pw * ok).sum() / pw.sum())
            if tilted:
                qs = np.full(len(sub), (pw * ok * yp).sum() / (pw * ok).sum())
        if tilted:
            r0, q = share, qs
        else:
            weight *= share
    y = (np.nan_to_num(sub[col(target)].to_numpy(dtype=float), nan=-1) == level)
    n = w.sum()
    out = []
    for lam in lambdas:
        wt = weight
        if r0 is not None:
            # P(R = 0 | S, y) = P(R = 0 | S) P(y | S, R = 0) / P(y | S), with the tilted P(y | S, R = 1)
            e = np.exp(float(lam))
            p1 = q * e / (q * e + 1 - q)
            py0 = np.where(y, q, 1 - q)
            py1 = np.where(y, p1, 1 - p1)
            wt = weight * r0 * py0 / (r0 * py0 + (1 - r0) * py1)
        if not len(wt) or not np.all(wt > 0):
            raise ZeroDivisionError("a complete record has an R-factorisation weight of 0 (positivity)")
        out.append({"value": float((wc * y / wt).sum() / n), "weight_mean": float((wc / wt).sum() / n),
                    "complete": float(wc.sum()), "lambda": float(lam)})
    return out


# ---------------------------------------------------------------------- every layer at once


def _sum_size(expr, domains) -> float:
    """An upper bound on the number of terms an estimand's sums enumerate."""
    if expr["t"] == "sum":
        k = 1.0
        for sym in expr["over"]:
            k *= len(domains.get(sym, (0, 1)))
        return k * _sum_size(expr["body"], domains)
    if expr["t"] in ("prod", "add"):
        return sum(_sum_size(f, domains) for f in expr["factors" if expr["t"] == "prod" else "terms"])
    if expr["t"] == "frac":
        return _sum_size(expr["num"], domains) + _sum_size(expr["den"], domains)
    return 1.0


METHOD_LABELS = {
    "complete_cases": "Complete cases",
    "sequential_plugin": "Sequential factorisation (Theorem 1), plug-in",
    "sequential_logistic": "Sequential factorisation (Theorem 1), logistic factors",
    "rfactorisation": "R-factorisation (Section 3.2), weighting form",
    "rfactorisation_logistic": "R-factorisation (Section 3.2), logistic factors",
    "intervention": "Intervention on the indicators (Section 3.3), plug-in",
}


def poisson_replicates(groups, bootstrap: int, seed: int = 0, start: int = 0) -> np.ndarray:
    """Bootstrap weights for each row: replicate b gives every cluster (patient) one Poisson(1) count,
    shared by all of its rows (the Poisson cluster bootstrap). Replicate b depends only on (seed, b),
    so replicates can be made in separate jobs, and sites with disjoint patients can be added."""
    uniq, inverse = np.unique(np.asarray(groups), return_inverse=True)
    out = np.empty((bootstrap, len(inverse)), dtype=np.float32)
    for k in range(bootstrap):
        rng = np.random.default_rng([seed, start + k])
        out[k] = rng.poisson(1.0, len(uniq))[inverse]
    return out


def estimate_layers(graph: MGraph, data, target: str, layers: dict, bootstrap: int = 200, seed: int = 0,
                    cluster: str = "anon_id", level: float = 0.95, max_terms: float = 5e6,
                    progress=None, weights=None, replicates: np.ndarray | None = None) -> dict:
    """P(target = 1) by every method that recovers it, from the same bootstrap samples.

    `layers` is engine.layers(graph, target). Each formula is a different route to the same
    quantity: under the graph they agree in the population, so a difference larger than sampling
    error is evidence that some assumption one route uses is false (or, for plug-in versions
    with many cells, of small cells). `weights` gives a count per row (the cells of a count
    table); `replicates` (bootstrap x rows) gives the bootstrap counts of the rows, by default a Poisson
    bootstrap of clusters (patients). Each estimate and each difference gets an interval.
    """
    star, ind = target + PROXY_SUFFIX, R_PREFIX + target
    observed = np.asarray(data[ind]) == 0
    ystar = np.nan_to_num(np.asarray(data[star], dtype=float))
    base_w = np.ones(len(data)) if weights is None else np.asarray(weights, dtype=float)
    methods, notes = {}, {}

    def cc(w):
        wo = w * observed
        return float((wo * (ystar == 1)).sum() / wo.sum()) if wo.sum() > 0 else float("nan")

    methods["complete_cases"] = cc
    formulas = {}
    if layers.get("sequential", {}).get("found"):
        formulas["sequential"] = layers["sequential"]["expr"]
    if layers.get("intervention", {}).get("found"):
        formulas["intervention"] = layers["intervention"]["expr"]
    for name, expr in formulas.items():
        binding = expression_columns(expr)
        missing = [c for c in binding if c not in data]
        if missing:
            notes[name] = f"needs columns the data do not have: {missing}"
            continue
        coded = Coded.from_frame(data, sorted(binding))
        domains = _domains(binding, coded)
        if _sum_size(expr, domains) > max_terms:
            notes[name] = "the formula has too many terms to evaluate by enumeration"
            continue
        symbol = target_symbol(expr, target)
        kinds = ("plugin", "logistic") if name == "sequential" else ("plugin",)
        for kind in kinds:
            def run(w, expr=expr, coded=coded, binding=binding, symbol=symbol, kind=kind, domains=domains):
                sub = coded.reweighted(w)
                table = sub.table() if kind == "plugin" else LogisticTable(sub)
                return evaluate(expr, table, {symbol: 1}, domains=domains)
            methods["intervention" if name == "intervention" else f"sequential_{kind}"] = run
    rf = layers.get("rfactorisation", {})
    if rf.get("found"):
        methods["rfactorisation"] = lambda w: rfactor_estimate(data, graph, rf, target, weights=w)["value"]
        methods["rfactorisation_logistic"] = lambda w: rfactor_estimate(data, graph, rf, target, weights=w, smooth=True)["value"]

    out = {"n": float(base_w.sum()), "observed": float((base_w * observed).sum()), "estimates": {}, "differences": [],
           "notes": notes, "bootstrap": 0, "level": level}
    point = {}
    for k, f in methods.items():
        try:
            point[k] = float(f(base_w))
        except ZeroDivisionError:
            point[k] = None
            notes[k] = ("not defined: a cell the formula divides by has no records (positivity); "
                        "the logistic version does not need every cell")
    if rf.get("found"):
        try:
            out["rfactorisation_weight_mean"] = rfactor_estimate(data, graph, rf, target, weights=base_w)["weight_mean"]
        except ZeroDivisionError:
            pass
    if replicates is None and bootstrap:
        groups = np.asarray(data[cluster]) if cluster in data else np.arange(len(data))
        if weights is not None and cluster not in data:
            raise ValueError("a count table needs its bootstrap replicates from the rows (pass replicates)")
        replicates = poisson_replicates(groups, bootstrap, seed)
    draws = {k: [] for k in methods if point.get(k) is not None}
    if replicates is not None:
        out["bootstrap"] = len(replicates)
        for b, rw in enumerate(replicates):
            if progress:
                progress(b, len(replicates))
            w = np.asarray(rw, dtype=float)   # replicate counts of the rows
            for k in draws:
                try:
                    draws[k].append(float(methods[k](w)))
                except ZeroDivisionError:
                    draws[k].append(float("nan"))
    lo, hi = (1 - level) / 2, 1 - (1 - level) / 2

    def interval(v):
        v = np.asarray(v, dtype=float)
        ok = v[np.isfinite(v)]
        if not len(v) or len(ok) < 0.95 * len(v):
            return None, float(1 - len(ok) / len(v)) if len(v) else None
        return [float(np.quantile(ok, lo)), float(np.quantile(ok, hi))], float(1 - len(ok) / len(v))

    for k in methods:
        ci, undefined = interval(draws.get(k, []))
        out["estimates"][k] = {"label": METHOD_LABELS[k], "value": point.get(k), "interval": ci, "undefined": undefined,
                               "note": notes.get(k, "")}
    out["draws"] = {k: v for k, v in draws.items()}
    keys = [k for k in draws if k != "complete_cases"]
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            d = np.asarray(draws[a]) - np.asarray(draws[b])
            ci, _ = interval(d) if len(d) else (None, None)
            out["differences"].append({"a": a, "b": b, "value": point[a] - point[b], "interval": ci,
                                       "agree": None if ci is None else bool(ci[0] <= 0 <= ci[1])})
    return out
