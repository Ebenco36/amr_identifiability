"""The explorer's Data tab (core/datatest.js) against dagitty in R and the Python package.

The page cannot run R, so it computes DAGitty's chi-square test itself. These tests check that
it gives DAGitty's numbers, makes the same testable claims, and estimates the same prevalence.
"""

import json

import numpy as np
import pytest

from amr_identifiability import build_model
from amr_identifiability.dagitty import parse_dagitty
from amr_identifiability.dagitty_bridge import Implication, cross_check, dagitty_available, implications, local_tests
from amr_identifiability.mgraph import Independence
from amr_identifiability.prevalence import estimate
from amr_identifiability.viz import run_node
from amr_identifiability.viz.payload import model_payload

pd = pytest.importorskip("pandas")
needs_r = pytest.mark.skipif(not dagitty_available(), reason="needs R with dagitty and jsonlite")

SMALL = ("dag { A -> Y  A -> W  W -> R_Y  S -> R_Y  S -> W  Y -> Y_star  R_Y -> Y_star "
         "A -> X  X -> X_star  R_X -> X_star  W -> R_X  X -> R_Y  U [latent]  U -> A  U -> S }")


def js(items):
    return json.loads(run_node({"action": "datatest", "items": items}))


def frame(csv):
    df = pd.DataFrame(csv["rows"], columns=csv["columns"])
    return df.replace("", np.nan).astype(float)


def test_chi_square_tail_matches_scipy():
    stats = pytest.importorskip("scipy.stats")
    points = [[0.5, 1], [3.84, 1], [10, 3], [46.2, 3], [120.5, 101], [485.7, 371], [0.01, 12], [300, 2]]
    got = js([{"kind": "chisqUpper", "points": points}])[0]
    for (x, df), p in zip(points, got):
        assert p == pytest.approx(stats.chi2.sf(x, df), rel=1e-9, abs=1e-300)


@pytest.mark.parametrize("name", ["M1", "M2", "M3"])
def test_page_claims_are_implied_and_cover_dagittys_testable_pairs(name):
    g = build_model(name)
    claims = js([{"kind": "claims", "model": model_payload(g, name)}])[0]
    for c in claims:
        assert g.implies(Independence.parse(c["statement"])), c["statement"]
    page_pairs = {frozenset((c["x"], c["y"])) for c in claims if c["testable"]}
    if dagitty_available():
        assert all(cross_check(g, [Independence.parse(c["statement"]) for c in claims]))
        theirs = {frozenset(i.statement.x | i.statement.y) for i in implications(g) if i.testable}
        assert theirs <= page_pairs, sorted(map(sorted, theirs - page_pairs))


@needs_r
def test_page_chi_square_equals_dagitty_ci_test():
    g = parse_dagitty(SMALL)
    payload = model_payload(g, "small")
    sim = js([{"kind": "simulate", "model": payload, "n": 3000, "seed": 7}])[0]
    claims = [c for c in js([{"kind": "claims", "model": payload}])[0] if c["testable"]]
    statements = [c["statement"] for c in claims]
    page = js([{"kind": "tests", "model": payload, "csv": sim["csv"], "statements": statements}])[0]
    items = [Implication(Independence.parse(s), "testable", Independence.parse(s), None, "") for s in statements]
    r = local_tests(g, frame(sim["csv"]), items, permutations=0)
    assert len(page) == len(r) >= 5
    for mine, theirs in zip(page, r):
        assert mine["n"] == theirs.n
        assert mine["x2"] == pytest.approx(theirs.x2, rel=1e-9, abs=1e-9)
        assert mine["df"] == theirs.df
        assert mine["p"] == pytest.approx(theirs.p, rel=1e-7, abs=1e-12)
        assert mine["rmsea"] == pytest.approx(theirs.rmsea, rel=1e-7, abs=1e-9)


def test_page_estimate_equals_python_and_is_near_the_truth():
    g = parse_dagitty(SMALL)
    payload = model_payload(g, "small")
    sim = js([{"kind": "simulate", "model": payload, "n": 20000, "seed": 3}])[0]
    page = js([{"kind": "estimate", "model": payload, "csv": sim["csv"], "target": "Y"}])[0]
    assert page["recoverable"] is True
    py = estimate(g, frame(sim["csv"]), target="Y")
    assert page["completeCase"] == pytest.approx(py.complete_case, abs=1e-12)
    assert page["plugin"] == pytest.approx(py.plugin, abs=1e-9)
    assert page["logistic"] == pytest.approx(py.logistic, abs=1e-6)
    assert abs(page["plugin"] - sim["truth"]["Y"]) < 0.02


def test_permutation_p_is_reported_and_never_below_its_floor():
    g = parse_dagitty(SMALL)
    payload = model_payload(g, "small")
    sim = js([{"kind": "simulate", "model": payload, "n": 2000, "seed": 9}])[0]
    s = [c["statement"] for c in js([{"kind": "claims", "model": payload}])[0] if c["testable"]][:4]
    out = js([{"kind": "tests", "model": payload, "csv": sim["csv"], "statements": s, "permutations": 199}])[0]
    for t in out:
        if t.get("df"):
            assert 1 / (1 + t["permutations"]) <= t["pPerm"] <= 1


def test_never_missing_variable_is_collapsed_and_unmapped_nodes_become_latent():
    g = parse_dagitty("dag { B -> Y  B -> B_star  R_B -> B_star  Y -> Y_star  R_Y -> Y_star  B -> R_Y  H -> Y }")
    csv = {"columns": ["B_star", "Y_star"], "rows": [["0", "1"], ["1", ""], ["1", "0"], ["0", ""]] * 25}
    out = js([{"kind": "estimate", "model": model_payload(g, "t"), "csv": csv, "target": "Y"}])[0]
    assert out["collapsed"] == ["B"] and out["latentAdded"] == ["H"]


def test_page_layer_estimates_equal_python():
    from amr_identifiability.backend import prepare
    from amr_identifiability.engine import layers
    from amr_identifiability.prevalence import estimate_layers

    g = parse_dagitty(SMALL)
    payload = model_payload(g, "small")
    sim = js([{"kind": "simulate", "model": payload, "n": 8000, "seed": 4}])[0]
    page = js([{"kind": "estimateLayers", "model": payload, "csv": sim["csv"], "target": "Y"}])[0]
    p = prepare(g, pd.DataFrame(sim["csv"]["rows"], columns=sim["csv"]["columns"]))
    py = estimate_layers(p.graph, p.frame, "Y", layers(p.graph, "Y"), bootstrap=0)
    assert set(page["estimates"]) == set(py["estimates"]) >= {"complete_cases", "sequential_plugin", "rfactorisation", "intervention"}
    for k, v in py["estimates"].items():
        assert page["estimates"][k]["value"] == pytest.approx(v["value"], abs=1e-6), k
