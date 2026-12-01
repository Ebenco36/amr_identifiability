"""The worked figures of Mohan, Pearl & Tian (2013), Mohan & Pearl (2014), Bhattacharya et al. (2020)
and Nabi, Bhattacharya & Shpitser (2020), checked against what each paper states.

The graphs live in the gallery (core/gallery.js); test_missing.py already checks their mechanisms,
their recoverability claims and every formula against the truth on random models. This file checks
the remaining claims: full-law identification, minimal separators, testability, and the claims
the engine cannot reach yet (`gap`), which it must never contradict.
"""

import json
import shutil

import pytest

from amr_identifiability import engine
from amr_identifiability.separators import minimal_d_separators
from amr_identifiability.viz import run_node

from test_missing import mgraph

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")

GROUPS = {"Mohan, Pearl & Tian (2013)", "Mohan & Pearl (2014)", "Bhattacharya et al. (2020)",
          "Nabi, Bhattacharya & Shpitser (2020)"}


@pytest.fixture(scope="module")
def entries():
    out = {e["key"]: e for e in json.loads(run_node({"action": "gallery"})) if e["group"] in GROUPS}
    assert len(out) == 29
    return out


@pytest.fixture(scope="module")
def classified(entries):
    items = [{"gallery": k, "queries": []} for k in entries]
    return dict(zip(entries, json.loads(run_node({"action": "recover", "items": items}))))


def test_full_law_matches_the_papers(entries, classified):
    checked = 0
    for k, e in entries.items():
        if "fullLaw" in e["expect"]:
            got = classified[k]["fullLaw"]
            assert got["identified"] is e["expect"]["fullLaw"], (k, got["text"])
            checked += 1
    assert checked == 28


def test_full_law_witnesses_name_the_papers_structures(classified):
    kinds = lambda k: {w["kind"] for w in classified[k]["fullLaw"]["witnesses"]}
    assert kinds("mpt-fig1c") == {"self-censoring"}
    assert "colluder" in kinds("bnsr-fig2a")                  # X1 -> R2 <- R1 (Lemma 1)
    # Scenario 4: the paper's X3 -> R1 <-> R3, and two more colluding paths the hidden cause opens:
    # X1 -> R3 <-> R1 and X2 <-> R3 <-> R1 <- R2 (every interior node a collider)
    w = classified["nbs-fig2b-s4"]["fullLaw"]["witnesses"]
    assert {(x["variable"], x["kind"]) for x in w} == {(v, "colluding path") for v in ("X1", "X2", "X3")}


def test_untestable_claims_match_mohan_pearl_2014(entries, classified):
    for k, e in entries.items():
        if "untestable" in e["expect"]:
            got = [u["statement"] for u in classified[k]["testability"]["untestable"]]
            assert sorted(got) == sorted(e["expect"]["untestable"]), k


def test_mar_and_mcar_testability_theorem_4_corollary_4(entries, classified):
    for k, e in entries.items():
        if "vmarTestable" in e["expect"]:
            assert classified[k]["testability"]["vmar"] is e["expect"]["vmarTestable"], k
        if "mcarTestable" in e["expect"]:
            assert classified[k]["testability"]["mcar"] is e["expect"]["mcarTestable"], k


def test_minimal_separators_of_example_7(entries):
    e = entries["mpt-fig3a"]
    g = mgraph(e["spec"])
    allowed = sorted(g.fully_observed | g.partially_observed | g.indicators)
    for pair, expected in e["expect"]["separators"].items():
        x, y = pair.split(",")
        seps, truncated = minimal_d_separators(g.graph, x, y, allowed=[a for a in allowed if a not in (x, y)])
        assert not truncated
        assert sorted(sorted(s) for s in seps) == sorted(sorted(s) for s in expected), pair


def test_claims_the_engine_cannot_reach_yet_are_never_contradicted(entries):
    gaps = [(k, c) for k, e in entries.items() for c in e["expect"].get("recover", []) if c.get("gap")]
    for k, c in gaps:
        target, _, given = c["target"].partition("|")
        r = engine.recover(mgraph(entries[k]["spec"]), [v.strip() for v in target.split(",")],
                           [v.strip() for v in given.split(",") if v.strip()], time_limit=30)
        assert r["recoverable"] is not (not c["recoverable"]), (k, r["method"], r["reason"])


def test_p_x_in_mpt_fig2a_is_never_claimed_recoverable(entries):
    # "only P(X | Y) is recoverable" (Mohan, Pearl & Tian 2013, Fig. 2a)
    r = engine.recover(mgraph(entries["mpt-fig2a"]["spec"]), ["X"])
    assert r["recoverable"] is not True


def test_effect_with_a_partially_observed_treatment_keeps_the_recorded_condition():
    # P(X0 | do(X1)) is P(X0* | R_X0 = 0), not P(X0*), whose values do not even sum to 1
    from amr_identifiability import MGraph
    from amr_identifiability.estimand import evaluate
    from amr_identifiability.simulate import RandomModel

    g = MGraph([("R_X0", "R_X1"), ("R_X0", "X0_star"), ("R_X1", "X1_star"), ("X0", "X0_star"), ("X0", "X1"), ("X1", "X1_star")],
               nodes=["X0", "X1", "R_X0", "R_X1", "X0_star", "X1_star"])
    r = engine.effect(g, ["X1"], ["X0"])
    assert r["recoverable"] is True
    m = RandomModel(g, seed=10)
    observed = m.observed()
    for x in (0, 1):
        for y in (0, 1):
            assert evaluate(r["expr"], observed, {"X1": x, "X0": y}) == pytest.approx(m.truth(["X0"], do={"X1": x})[(y,)], abs=1e-12)


def test_fixing_formula_leaves_no_indicator_unset():
    # R_X0 -> R_X1: the weight for R_X1 depends on R_X0, which each K(r) must evaluate at r
    from amr_identifiability import MGraph
    from amr_identifiability.estimand import evaluate, free_symbols
    from amr_identifiability.simulate import RandomModel

    g = MGraph([("R_X0", "R_X1"), ("X1", "R_X0"), ("X0", "X0_star"), ("R_X0", "X0_star"), ("X1", "X1_star"), ("R_X1", "X1_star")],
               nodes=["X0", "X1", "R_X0", "R_X1", "X0_star", "X1_star"])
    info = engine.fixing(g)["propensities"]["R_X0"]
    assert info["intervene"] == ["R_X1"] and set(free_symbols(info["expr"])) == {"X1"}
    m = RandomModel(g, seed=3)
    for x in (0, 1):
        assert evaluate(info["expr"], m.observed(), {"X1": x}) == pytest.approx(float(m.cpt["R_X0"][x, 0]), abs=1e-12)
