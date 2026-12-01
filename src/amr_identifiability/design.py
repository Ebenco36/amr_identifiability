"""Measurement design: which additional measurements make a target identified, or narrow it, at
the least cost.

The research question (docs/TOOL_DESIGN.md, Section 7):

    a* = argmin_a  Width{I_ψ(a)} + λ C(a)

Two kinds of strategy, kept apart because they answer different questions:

structural_design(graph, target, strategies)
    Each Strategy changes the m-graph: a latent node becomes measured (construct record depth K,
    rebuild prior resistance), arrows are removed because a policy or a laboratory statement rules
    them out (routine testing of the downstream drug, "no rule uses MICs"), or arrows are added.
    Every combination up to `max_size` strategies is checked with the engine, cheapest first; the
    answer is the cheapest combinations that make the target recoverable, each with its formula.
    This is identification in principle: it says nothing yet about precision.

validation_design(data, target, strata, budget, cost)
    Re-test a random sample of the records whose result is missing (double sampling), stratum by
    stratum. In a stratum with a validation sample, P(Y | R = 1, s) is identified by the sample, so
    the stratum's contribution to the width of the identified set (its share of missing records)
    disappears and is replaced by sampling error. With p_s the resistant share among missing
    records (unknown before the study: the worst case 0.5, or a planning value), w_s the share of
    all records that are in stratum s and missing, n_s the validation sample and c_s its unit cost:

        width(a)  = Σ_{s not validated} w_s                         (worst-case bounds)
        se(a)^2   = Σ_{s validated} w_s^2 p_s (1 - p_s) / n_s (1 - n_s / m_s)   (double sampling, m_s missing)
        objective = width(a) + 2 z se(a) + λ Σ_s c_s n_s

    `validation_design` allocates the budget greedily: at each step, the batch (of several sizes,
    up to the whole stratum) with the largest drop in the objective per unit cost. Batches matter:
    a few tests in a new stratum add more interval than they remove width.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np

from amr_identifiability.mgraph import MGraph


# ---------------------------------------------------------------------- structural design


@dataclass(frozen=True)
class Strategy:
    name: str
    cost: float
    measure: tuple[str, ...] = ()                  # latent nodes that become measured
    remove: tuple[tuple[str, str], ...] = ()       # arrows a policy or statement rules out
    add: tuple[tuple[str, str], ...] = ()
    note: str = ""


@dataclass
class DesignOption:
    strategies: tuple[str, ...]
    cost: float
    recoverable: bool | None
    method: str | None
    formula: str | None = None
    reason: str = ""


def apply(graph: MGraph, strategies: Sequence[Strategy]) -> MGraph:
    latent = set(graph.latent)
    edges = set(graph.edges)
    for s in strategies:
        latent -= set(s.measure)
        edges -= set(s.remove)
        edges |= set(s.add)
    nodes = set(graph.nodes) | {n for e in edges for n in e}
    return MGraph(edges, latent=latent & nodes, nodes=nodes, name=graph.name, positions=graph.positions)


def structural_design(graph: MGraph, target: Sequence[str], strategies: Sequence[Strategy], given: Sequence[str] = (),
                      max_size: int = 3, time_limit: float = 60.0, stop_at_first: bool = False,
                      verdict=None) -> list[DesignOption]:
    """Every combination of up to `max_size` strategies, cheapest first, with its verdict. The
    status quo (no strategy) comes first. `verdict(graph)` replaces the engine's search with another
    check returning a dict like engine.recover's (recoverable, method, text, reason): a known formula
    whose conditions are d-separations, for example, which is quick on graphs the search finds hard."""
    from amr_identifiability.engine import recover

    if verdict is None:
        verdict = lambda g: recover(g, list(target), list(given), time_limit=time_limit)  # noqa: E731

    combos = [()] + [c for k in range(1, max_size + 1) for c in itertools.combinations(strategies, k)]
    combos.sort(key=lambda c: (sum(s.cost for s in c), len(c)))
    out, found_cost = [], None
    for c in combos:
        cost = sum(s.cost for s in c)
        if stop_at_first and found_cost is not None and cost > found_cost:
            break
        g = apply(graph, c)
        try:
            r = verdict(g)
        except ValueError as exc:
            out.append(DesignOption(tuple(s.name for s in c), cost, None, None, reason=str(exc)))
            continue
        out.append(DesignOption(tuple(s.name for s in c), cost, r["recoverable"], r.get("method"), r.get("text"), r.get("reason", "")))
        if r["recoverable"] is True and found_cost is None:
            found_cost = cost
    return out


def cheapest(options: Sequence[DesignOption]) -> list[DesignOption]:
    """The minimal identifying plans, cheapest first: each identifies the target, and none contains
    another identifying plan (so a plan that adds strategies to a working one is left out)."""
    ok = [o for o in options if o.recoverable is True]
    if not ok:
        return []
    keep = []
    for o in sorted(ok, key=lambda o: (o.cost, len(o.strategies))):
        if not any(set(k.strategies) <= set(o.strategies) for k in keep):
            keep.append(o)
    return keep


# ---------------------------------------------------------------------- validation (double sampling)


@dataclass
class ValidationPlan:
    strata: list
    missing: dict                 # stratum -> records with the target missing
    weight: dict                  # stratum -> share of all records that are in it and missing
    allocation: dict              # stratum -> validation tests
    cost: float
    width_before: float
    width_after: float
    se_after: float
    objective: float
    path: list = field(default_factory=list)    # (cost, width, se, objective) after each step


def validation_design(data, target: str, strata: Sequence[str], budget: float, cost: float | Mapping = 1.0,
                      lam: float = 0.0, p: float | Mapping = 0.5, z: float = 1.96, step: int = 1,
                      min_per_stratum: int = 2) -> ValidationPlan:
    """Allocate a re-testing budget across strata of fully observed variables.

    `cost` and `p` are a number or a mapping stratum -> value; strata are tuples of the values of
    `strata` (a 1-tuple for one variable). Each validated stratum needs at least `min_per_stratum`
    tests before it counts as identified.
    """
    import pandas as pd

    df = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
    for v in strata:
        if df[v].isna().any():
            raise ValueError(f"{v} has missing values; strata must be fully observed")
    n = len(df)
    miss = df[target].isna()
    groups = df[miss].groupby(list(strata)).size() if strata else pd.Series({(): int(miss.sum())})
    keys = [k if isinstance(k, tuple) else (k,) for k in groups.index]
    m = {k: int(v) for k, v in zip(keys, groups.values)}
    w = {k: m[k] / n for k in keys}
    c = {k: float(cost[k] if isinstance(cost, Mapping) else cost) for k in keys}
    pp = {k: float(p[k] if isinstance(p, Mapping) else p) for k in keys}
    alloc = {k: 0 for k in keys}

    def evaluate(a):
        val = [k for k in keys if a[k] >= min_per_stratum]
        width = sum(w[k] for k in keys if k not in val)
        # finite-population correction: validating every missing record of a stratum leaves no error
        se = float(np.sqrt(sum(w[k] ** 2 * pp[k] * (1 - pp[k]) / a[k] * max(0.0, 1 - a[k] / m[k]) for k in val))) if val else 0.0
        spent = sum(c[k] * a[k] for k in keys)
        return width, se, spent, width + 2 * z * se + lam * spent

    width0 = sum(w.values())
    path = [(0.0, width0, 0.0, width0)]
    spent = 0.0
    while True:
        cur = evaluate(alloc)[3]
        best, best_gain = None, 0.0
        for k in keys:
            room = m[k] - alloc[k]
            # batches of several sizes: a few tests in a new stratum add more interval than they remove
            # width, so a one-at-a-time greedy step would never start validating it
            sizes = {min(room, max(step, min_per_stratum - alloc[k]))}
            b = step
            while b < room:
                sizes.add(b)
                b *= 2
            sizes.add(room)
            for add in sorted(x for x in sizes if x > 0):
                if spent + c[k] * add > budget + 1e-9:
                    continue
                trial = dict(alloc)
                trial[k] += add
                gain = (cur - evaluate(trial)[3]) / (c[k] * add)
                if gain > best_gain + 1e-15:
                    best, best_gain, best_add = k, gain, add
        if best is None:
            break
        alloc[best] += best_add
        spent += c[best] * best_add
        wd, se, sp, obj = evaluate(alloc)
        path.append((sp, wd, se, obj))
    wd, se, sp, obj = evaluate(alloc)
    return ValidationPlan(keys, m, w, alloc, sp, width0, wd, se, obj, path)
