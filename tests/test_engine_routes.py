"""Every route of the recovery engine, each on a graph that reaches it, with its formula checked
against the truth of a random model of that graph. Routes covered elsewhere by name (Theorem 1 and
3, R-factorisation, intervention, criss-cross, no self-censoring, fixing schedule) are repeated here
so that this file lists them all in one place; the full-law routes are checked by their formulas in
test_completed_theorems.py and test_papers.py."""

import itertools
import json
import shutil

import pytest

from amr_identifiability import engine
from amr_identifiability.adapters import as_mgraph
from amr_identifiability.estimand import evaluate
from amr_identifiability.simulate import RandomModel

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")


def m(*lines):
    """An m-graph from arrows; X* proxies and R_X -> X* are added for every partly observed X."""
    edges = [l for l in lines if "->" in l]
    nodes = [l for l in lines if "->" not in l]
    partial = {n[2:] for e in edges for n in (s.strip() for s in e.split("->")) if n.startswith("R_")}
    extra = [f"{v} -> {v}_star" for v in sorted(partial)] + [f"R_{v} -> {v}_star" for v in sorted(partial)]
    return as_mgraph("dag {\n" + "\n".join(nodes + edges + extra) + "\n}")


def formula_error(g, r, target, given=(), seeds=(1, 2, 3)):
    """Largest gap between the engine's formula and the truth, over every value and three models."""
    worst = 0.0
    for seed in seeds:
        model = RandomModel(g, seed=seed, levels={u: 3 for u in g.latent})
        observed, truth = model.observed(), model.truth(list(target), list(given))
        for vals in itertools.product((0, 1), repeat=len(target) + len(given)):
            worst = max(worst, abs(evaluate(r["expr"], observed, dict(zip([*target, *given], vals))) - truth[vals]))
    return worst


ROUTES = [
    # route, graph, target, given, the paper or the reason the route exists
    ("direct", m("X -> Y", "Z -> Y"), ["Y"], ["X"], "every variable in the query is recorded for everyone"),
    ("Corollary 2(a)", m("X -> Y", "X -> R_Y"), ["Y"], ["X"], "complete cases: Y independent of R_Y given X (MPT 2013)"),
    ("Corollary 2(b)", m("X -> Y", "X -> R_Y", "R_X"), ["X"], [],
     "available cases: X independent of its own indicator, not of R_Y (MPT 2013)"),
    ("Theorem 1", m("X -> Y", "X -> R_Y"), ["Y"], [], "sequential factorisation P(Y | X, R_Y = 0) P(X) (Mohan & Pearl 2021)"),
    ("R-factorisation", m("X -> Y", "Y -> R_X", "X -> R_Y"), ["X", "Y"], [], "Theorem 2: P(V) = P(V, R = 0) / prod P(R_i = 0 | pa)"),
    ("intervention", m("X1 -> X2", "X1 -> X3", "X2 -> R_X3", "X3 -> R_X2", "X3 -> R_X3"), ["X1"], ["X2"],
     "intervening on indicators turns recovery into identification (Mohan & Pearl 2021, Section 3.3)"),
    ("independent indicator", m("U [latent]", "U -> R_X1", "U -> X1", "X1 -> R_X3", "X1 -> X3", "X2 -> X3", "X3 -> R_X2"), ["X2"], [],
     "P(T | S) = P(T | S, R_A = 0) when T is independent of R_A given S (the move dosearch makes)"),
    ("fixing schedule", m("X1 -> R_X2", "R_X1 -> R_X2", "X2 -> R_X1", "X3 -> X1", "X3 -> X2"), ["X1", "X2"], [],
     "propensities identified by fixing in a schedule (Bhattacharya et al. 2020)"),
]


def gallery_graph(key):
    from amr_identifiability import MGraph
    from amr_identifiability.viz import run_node

    e = next(x for x in json.loads(run_node({"action": "gallery"})) if x["key"] == key)
    return MGraph([tuple(a) for a in e["spec"]["edges"]], nodes=[n["id"] for n in e["spec"]["nodes"]])


def test_ratio_route_on_mohan_pearl_figure_6b():
    """P(T | S) = P(T, S) / P(S) when both are recoverable (Mohan & Pearl 2021, Figure 6(b))."""
    g = gallery_graph("mp-fig6b")
    r = engine.recover(g, ["Tt"], ["Ot1"], time_limit=60)
    assert r["recoverable"] is True and r["method"] == "ratio"
    assert formula_error(g, r, ["Tt"], ["Ot1"]) < 1e-9


@pytest.mark.parametrize("route, g, target, given, why", ROUTES, ids=[r[0] for r in ROUTES])
def test_route_is_reached_and_its_formula_is_right(route, g, target, given, why):
    r = engine.recover(g, target, given, time_limit=60)
    assert r["recoverable"] is True and r["method"] == route, (route, r["method"], r["reason"])
    assert formula_error(g, r, target, given) < 1e-9


@pytest.mark.parametrize("route, g, target", [
    ("Theorem 3", m("Y -> R_Y"), ["Y"]),                                                  # self-masking
    ("criss-cross", m("R_X1 -> R_X2", "R_X1 -> R_X3", "X1 -> R_X3", "X1 -> X3", "X2 -> R_X3", "X3 -> R_X1"), ["X1", "X2", "X3"]),
])
def test_non_recovery_routes_carry_a_proof(route, g, target):
    r = engine.recover(g, target, time_limit=60)
    assert r["recoverable"] is False and r["method"] == route


def test_causal_effect_with_a_partly_recorded_treatment_uses_the_do_calculus():
    """P(Y | do(X)) when X itself is partly recorded: the mixed engine (Appendix A.2 of Mohan &
    Pearl 2021, generalised) identifies and recovers in one go."""
    g = m("Z -> X", "X -> Y", "Z -> Y", "Z -> R_X")
    r = engine.effect(g, ["X"], ["Y"])
    assert r["recoverable"] is True and r["method"] == "do-calculus with a partially observed treatment"
    worst = 0.0
    for seed in (1, 2, 3):
        model = RandomModel(g, seed=seed)
        for x, y in itertools.product((0, 1), repeat=2):
            worst = max(worst, abs(evaluate(r["expr"], model.observed(), {"X": x, "Y": y}) - model.truth(["Y"], do={"X": x})[(y,)]))
    assert worst < 1e-9


@pytest.mark.parametrize("key", ["bnsr-fig2a", "mpt-fig2b"])
def test_fixing_propensities_equal_the_truth(key):
    """Guo & Nabi (2026): each indicator's propensity P(R_i = 0 | pa) by intervening on other
    indicators, evaluated where its evaluation set of indicators is 0."""
    g = gallery_graph(key)
    fx = engine.fixing(g)
    assert fx["identified"] is True and fx["propensities"]
    worst = 0.0
    for seed in (1, 2):
        model = RandomModel(g, seed=seed)
        observed = model.observed()
        for r, p in fx["propensities"].items():
            pa, ev = p["parents"], set(p["evaluation"])
            truth = model.truth([r], pa)
            for vals in itertools.product((0, 1), repeat=len(pa)):
                if all(v == 0 for n, v in zip(pa, vals) if n in ev):
                    worst = max(worst, abs(evaluate(p["expr"], observed, dict(zip(pa, vals))) - truth[(0, *vals)]))
    assert worst < 1e-9


def test_fixing_reports_what_it_cannot_identify():
    """R_X1 depends on X2, and R_X2 on both X1 and R_X1 (a colluder): fixing cannot reach R_X1's
    propensity, and the answer says so instead of returning a formula."""
    g = m("X1 -> R_X2", "R_X1 -> R_X2", "X2 -> R_X1", "X3 -> X1", "X3 -> X2")
    fx = engine.fixing(g)
    assert fx["identified"] is False and "R_X1" in fx["failed"] and "R_X2" in fx["propensities"]
