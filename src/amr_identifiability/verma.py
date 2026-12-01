"""Testable implications beyond conditional independences: Verma constraints in missing-data
models (Nabi & Bhattacharya 2023, "On testability and goodness of fit tests in missing data
models", UAI).

An independence the m-graph implies may be untestable as an ordinary conditional independence
in the recorded data (the indicators it needs would open a collider), yet testable after
intervening on indicators: in p(· | do(R_T = 0)) = p(V, R) / Π_{i∈T} π_i at R_T = 0, the variables
whose indicators are in T are recorded, and the edges into T are gone. When each π_i is
identified (fixing.py's search, Guo & Nabi 2026), the independence holding in the intervened
graph is a restriction on the observed data: a Verma constraint, tested on the records with
R_T = 0 (and the selection the propensities need) weighted by 1 / Π π̂_i.

    verma_constraints(graph)        the constraints that hold in some intervened graph but are
                                    not implied as ordinary independences by the graph itself
    test_verma(frame, graph, vc)    a weighted test: the weighted likelihood ratio (default) or
                                    Pearson chi-square on the weighted table, with the Rao-Scott
                                    design-effect correction for the weights (n Σw² / (Σw)²)

The propensities are estimated by their plug-in formulas; the test treats them as known, which
is the usual first-order approximation (Nabi & Bhattacharya use weighted likelihood ratios).
`frame` is in the engine's naming (X_star, R_X), as MissingDataModel.frame() gives it.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

from amr_identifiability.mgraph import PROXY_SUFFIX, R_PREFIX, Independence, MGraph


@dataclass
class VermaConstraint:
    statement: Independence          # in the intervened graph, with T and the selection in z
    intervene: tuple[str, ...]       # T: indicators set to 0 by intervention
    selection: tuple[str, ...]       # other indicators the propensities need at 0
    propensities: dict = field(default_factory=dict, repr=False)   # R_i -> {expr, ...} for R_i in T

    def __str__(self) -> str:
        z = sorted(self.statement.z - set(self.intervene))
        base = f"{', '.join(sorted(self.statement.x))} ⊥⊥ {', '.join(sorted(self.statement.y))}"
        return base + (f" | {', '.join(z)}" if z else "") + f" in p(· | do({', '.join(r + ' = 0' for r in self.intervene)}))"


@dataclass
class VermaTest:
    constraint: VermaConstraint
    n: int
    n_effective: float
    x2: float | None
    df: int | None
    p: float | None
    note: str = ""


def _intervened(graph: MGraph, T) -> MGraph:
    T = set(T)
    return MGraph([e for e in graph.edges if e[1] not in T], latent=graph.latent, nodes=graph.nodes, name=graph.name)


def verma_constraints(graph: MGraph, max_intervene: int = 2, fixing: dict | None = None) -> list[VermaConstraint]:
    from amr_identifiability.engine import fixing as run_fixing

    fx = fixing or run_fixing(graph)
    if not fx.get("applies"):
        return []
    props = fx["propensities"]
    out, seen = [], set()
    for size in range(1, max_intervene + 1):
        for T in itertools.combinations(sorted(props), size):
            sel = set()
            for Ri in T:
                sel |= set(props[Ri]["evaluation"]) | set(props[Ri]["selection"])
                sel |= {R_PREFIX + p for p in props[Ri]["parents"] if p in graph.partially_observed}
            sel -= set(T)
            gT = _intervened(graph, T)
            for ind in gT.testable_implications():
                if (ind.x | ind.y) & (set(T) | sel):
                    continue
                z = frozenset(ind.z | set(T) | sel)
                st = Independence(ind.x, ind.y, z)
                if not gT.implies(st):
                    continue                       # adding T and the selection spoilt the separation
                needed = {R_PREFIX + v for v in (st.x | st.y | st.z) if v in graph.partially_observed}
                if not needed <= z:
                    continue
                if graph.implies(st) or graph.implies(Independence(ind.x, ind.y, z - set(T))):
                    continue                       # an ordinary independence, tested already
                key = (st.x, st.y, st.z)
                if key in seen:
                    continue
                seen.add(key)
                out.append(VermaConstraint(st, T, tuple(sorted(sel)), {r: props[r] for r in T}))
    return out


def _propensity_weights(frame, graph: MGraph, vc: VermaConstraint, rows: np.ndarray) -> np.ndarray:
    """1 / Π_{i∈T} π̂_i for the rows, each π̂_i by its plug-in formula on the frame's frequencies."""
    from amr_identifiability.estimand import evaluate, free_symbols
    from amr_identifiability.prevalence import Coded, _domains, expression_columns

    w = np.ones(int(rows.sum()))
    sub = frame[rows]
    for Ri, info in vc.propensities.items():
        expr = info["expr"]
        binding = expression_columns(expr)
        coded = Coded.from_frame(frame, sorted(binding))
        table, domains = coded.table(), _domains(binding, coded)
        syms = sorted(free_symbols(expr))
        col = lambda s: s if s in frame and not (s in graph.partially_observed) else s + PROXY_SUFFIX  # noqa: E731
        keys = sub[[col(s) for s in syms]].astype(int).to_numpy() if syms else np.zeros((len(sub), 0), dtype=int)
        cache = {}
        vals = np.empty(len(sub))
        for i, k in enumerate(map(tuple, keys)):
            if k not in cache:
                cache[k] = evaluate(expr, table, dict(zip(syms, k)), domains=domains)
            vals[i] = cache[k]
        if np.any(vals <= 0):
            raise ZeroDivisionError(f"a propensity of {Ri} is 0 on some records (positivity)")
        w /= vals
    return w


def test_verma(frame, graph: MGraph, vc: VermaConstraint, statistic: str = "lr") -> VermaTest:
    """statistic: "lr" (the weighted likelihood ratio of Nabi & Bhattacharya 2023: p(A | B, C)
    against p(A | C), both saturated, in the weighted law) or "chi2" (Pearson); either divided
    by the Kish design effect of the weights (Rao-Scott first-order correction)."""
    if statistic not in ("lr", "chi2"):
        raise ValueError('statistic must be "lr" or "chi2"')
    from amr_identifiability.counts import chi2_sf, count_cells, stratified_table
    from amr_identifiability.dagitty_bridge import test_spec

    gT = _intervened(graph, vc.intervene)
    spec = test_spec(gT, vc.statement)
    fixed = set(vc.intervene) | set(vc.selection)
    spec = {**spec, "z": [c for c in spec["z"] if c not in fixed], "where": {**spec["where"], **{r: 0 for r in fixed}}}
    rows = np.ones(len(frame), dtype=bool)
    for c, v in spec["where"].items():
        rows &= frame[c].to_numpy() == v
    for c in spec["x"] + spec["y"] + spec["z"]:
        rows &= frame[c].notna().to_numpy()
    n = int(rows.sum())
    if n < 10:
        return VermaTest(vc, n, 0.0, None, None, None, "too few records")
    w = _propensity_weights(frame, graph, vc, rows)
    cols = spec["x"] + spec["y"] + spec["z"]
    sub = frame[rows][cols]
    cells, counts = count_cells(sub, cols, w)
    T = stratified_table(cells, counts, {**spec, "where": {}})
    T = T * (n / T.sum())                          # weighted table on the scale of the records used
    deff = n * float((w ** 2).sum()) / float(w.sum()) ** 2
    x2 = df = 0
    for s in T:
        s = s[s.sum(1) > 0][:, s.sum(0) > 0]
        if s.shape[0] < 2 or s.shape[1] < 2:
            continue
        e = s.sum(1, keepdims=True) * s.sum(0, keepdims=True) / s.sum()
        if statistic == "chi2":
            x2 += float(((s - e) ** 2 / e).sum())
        else:
            pos = s > 0
            x2 += float(2 * (s[pos] * np.log(s[pos] / e[pos])).sum())
        df += (s.shape[0] - 1) * (s.shape[1] - 1)
    if df == 0:
        return VermaTest(vc, n, n / deff, None, None, None, "nothing varies within strata")
    x2 /= deff
    return VermaTest(vc, n, n / deff, x2, df, chi2_sf(x2, df))
