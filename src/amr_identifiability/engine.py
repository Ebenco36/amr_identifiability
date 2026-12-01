"""Python access to the explorer's engine: recoverability (Mohan & Pearl 2021) and causal effects.

The algorithms run in the page's JavaScript core (through Node.js), so Python and the explorer
always give the same answers. Each answer carries its estimand as a tree that
`amr_identifiability.estimand.evaluate` computes on a probability table, as text, and as LaTeX.

    from amr_identifiability import build_model
    from amr_identifiability.engine import recover, effect, classify

    classify(build_model("M1"))["mechanism"]          # "MNAR"
    r = recover(build_model("M1"), ["Yk"], given=["S", "W", "T"])
    r["recoverable"], r["method"], r["text"]
    e = effect("dag { Z -> X  Z -> Y  X -> Y }", ["X"], ["Y"])
    e["identifiable"], e["text"], e["adjustment"]["minimal"]

A graph can be an MGraph or text in any format the explorer's Import dialog reads.
"""

from __future__ import annotations

import json
from typing import Iterable

from amr_identifiability.mgraph import MGraph
from amr_identifiability.viz import run_node
from amr_identifiability.viz.payload import model_payload


def _source(graph: MGraph | str) -> dict:
    if isinstance(graph, MGraph):
        return {"model": model_payload(graph, "graph")}
    if isinstance(graph, str):
        return {"text": graph}
    raise TypeError("graph must be an MGraph or graph text (DAGitty, edge list, JSON or Graphviz)")


def _latex(expr: dict | None) -> str | None:
    return None if expr is None else json.loads(run_node({"action": "latex", "exprs": [expr]}))[0]


# Seconds a recovery search may run before it is stopped with no verdict (None: no limit). Large
# graphs with latent confounding of a variable and its own indicator can make the do-calculus
# searches very long; a stopped search is reported as such, never as "not recoverable".
TIME_LIMIT = 120.0


def recover(graph: MGraph | str, target: Iterable[str], given: Iterable[str] = (), time_limit: float | None = TIME_LIMIT) -> dict:
    """Is P(target | given) recoverable from the incomplete data, and how?

    Returns a dict with recoverable (True, False, or None when undetermined or out of time,
    with timedOut set), method, reason, expr (the estimand tree), text and latex.
    """
    q = {"target": list(target), "given": list(given)}
    job = {"action": "recover", "items": [{**_source(graph), "queries": [q]}], "testability": False}
    if time_limit is not None:
        job["timeLimitMs"] = time_limit * 1000
    out = json.loads(run_node(job))[0]
    r = out["results"][0]
    if "error" in r:
        raise ValueError(r["error"])
    r["latex"] = _latex(r.get("expr"))
    return r


def classify(graph: MGraph | str) -> dict:
    """MCAR / v-MAR / MNAR, Theorem 2 for the joint distribution, and testability (Section 4)."""
    out = json.loads(run_node({"action": "recover", "items": [{**_source(graph), "queries": []}]}))[0]
    return {"mechanism": out["classify"]["mechanism"] if out["classify"] else None, "theorem2": out["theorem2"], "testability": out["testability"],
            "full_law": out.get("fullLaw")}


def full_law(graph: MGraph | str) -> dict:
    """Is the full law p(V, R) identified (Nabi, Bhattacharya & Shpitser 2020)? With witnesses
    (self-censoring edge, colluder, colluding path) when it is not."""
    return classify(graph)["full_law"]


def effect(graph: MGraph | str, treatment: Iterable[str], outcome: Iterable[str], given: Iterable[str] = ()) -> dict:
    """P(outcome | do(treatment), given): identification (ID / IDC), recovery under missingness,
    adjustment sets, front-door sets and instruments."""
    q = {"X": list(treatment), "Y": list(outcome), "Z": list(given)}
    r = json.loads(run_node({"action": "effect", "items": [{**_source(graph), "queries": [q]}]}))[0][0]
    if "error" in r:
        raise ValueError(r["error"])
    r["latex"] = _latex(r.get("expr"))
    return r


def layers(graph: MGraph | str, target: str, time_limit: float | None = TIME_LIMIT) -> dict:
    """Every method of Mohan & Pearl (2021) for P(target), each on its own (core/datatest.js layers):
    mechanism (Section 2.2, Theorem 6, Corollary 3), cases (Corollary 2), sequential (Theorem 1),
    rfactorisation (Section 3.2, Theorem 2), intervention (Section 3.3) and theorem3. Each search
    has `time_limit` seconds; one that runs out has found False and timedOut True."""
    src = _source(graph)
    item = {"kind": "layers", "target": target}
    if time_limit is not None:
        item["layerMs"] = time_limit * 1000
    if "model" in src:
        item["model"] = src["model"]
    else:
        # parse with the m-graph conventions (R_X, X_star), as recover() and classify() do
        from amr_identifiability.adapters import as_mgraph

        item["model"] = model_payload(as_mgraph(src["text"]), "graph")
    return json.loads(run_node({"action": "datatest", "items": [item]}))[0]


def fixing_schedule(graph: MGraph | str, full: bool = False) -> dict:
    """Bhattacharya et al. (2020), Propositions 1 and 2: a schedule for each indicator's propensity
    (partial orders, fixed sets, non-indicators, X hidden until observed). `target` is the formula
    for P(V). With `full`, each entry of `full` is the formula for p(V, R = pattern)."""
    return json.loads(run_node({"action": "schedule", "items": [{**_source(graph), "full": full}]}))[0]


def fixing(graph: MGraph | str) -> dict:
    """Propensities identified by intervening on indicators (Guo & Nabi 2026): for each indicator,
    the indicators intervened on, its evaluation set (indicators that must be 0) and its formula."""
    return json.loads(run_node({"action": "fixing", "items": [_source(graph)]}))[0]


def criteria(graph: MGraph | str, target: Iterable[str], given: Iterable[str] = (), time_limit: float = 30.0) -> list[dict]:
    """Every recovery criterion on its own for P(target | given): Corollary 2 (available and complete
    cases), Theorem 1, Theorem 2 (R-factorisation), Theorem 3, the criss-cross, recovery by
    intervention, the do-calculus with proxies, no self-censoring (the full law), fixing, the
    fixing schedule, and the engine's own first success. Each entry has `criterion`, `paper`,
    `verdict` ("recovers", "does not apply", "proves not recoverable", "undecided"), `formula`
    when it recovers, and `detail` (what holds, or what fails and why). Each criterion runs under
    `time_limit` seconds; a stopped one is "undecided"."""
    job = {"action": "criteria", "items": [{**_source(graph), "target": list(target), "given": list(given)}],
           "timeLimitMs": time_limit * 1000}
    return json.loads(run_node(job))[0]
