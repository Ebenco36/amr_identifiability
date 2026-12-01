"""The theorems finished after the audit: Mohan & Pearl (2014) 4 and 6, Bhattacharya et al. (2020)
Propositions 1 and 2, and the variance in Theorem 4 of Tchetgen Tchetgen, Wang & Sun (2018)."""

import itertools
import json
import shutil

import numpy as np
import pandas as pd
import pytest

from amr_identifiability import MGraph, engine
from amr_identifiability.adapters import as_mgraph
from amr_identifiability.estimand import evaluate
from amr_identifiability.pattern import ccmv_distribution, ccmv_variance
from amr_identifiability.simulate import RandomModel
from amr_identifiability.viz import run_node

needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")
FIG3 = "dag { W -> Z  Z -> Y  U1 [latent]  U1 -> R_Y  U1 -> W  U2 [latent]  U2 -> W  U2 -> Y }"


def effect_error(g, r, x, y="Y"):
    m = RandomModel(g, seed=2, levels={u: 3 for u in g.latent})
    ob = m.observed()
    return max(abs(evaluate(r["expr"], ob, {x: a, y: b}) - m.truth([y], do={x: a})[(b,)]) for a in (0, 1) for b in (0, 1))


@needs_node
def test_mohan_pearl_2014_theorem_4_on_figure_3():
    g = as_mgraph(FIG3)
    r = engine.effect(g, ["Z"], ["Y"])
    assert r["recoverable"] is True and effect_error(g, r, "Z") < 1e-9
    assert engine.recover(g, ["Y"], ["Z", "W"])["recoverable"] is False
    from amr_identifiability.viz.payload import model_payload

    t4 = json.loads(run_node({"action": "attrition", "items": [{"model": model_payload(g, "g"), "X": ["Z"], "Y": ["Y"]}]}))[0]["theorem4"]
    assert t4 is not None and effect_error(g, t4, "Z") < 1e-9


@needs_node
@pytest.mark.parametrize("text, expected", [
    ("X -> Y  U1 [latent] U1 -> Y  U1 -> Z  U2 [latent] U2 -> Z  U2 -> R_Y  Z -> R_Y", False),   # Figure 4(a)
    ("X -> Y  Z -> Y  U1 [latent] U1 -> Y  U1 -> Z  Z -> R_Y", True),                            # Figure 4(b)
    ("X -> Y  Y -> R_Y", False),
])
def test_mohan_pearl_2014_theorem_6(text, expected):
    g = as_mgraph(f"dag {{ {text} }}")
    r = engine.effect(g, ["X"], ["Y"])
    assert r["recoverable"] is expected
    if expected:
        assert effect_error(g, r, "X") < 1e-9
    else:
        assert r["method"].startswith("Theorem 6")


@needs_node
def test_theorem_6_needs_a_randomised_treatment():
    g = as_mgraph("dag { W -> X  X -> Y  W -> Y  Y -> R_Y }")
    assert engine.effect(g, ["X"], ["Y"])["method"] is None or not engine.effect(g, ["X"], ["Y"])["method"].startswith("Theorem 6")


def gallery_graph(key):
    e = next(x for x in json.loads(run_node({"action": "gallery"})) if x["key"] == key)
    return MGraph([tuple(a) for a in e["spec"]["edges"]], nodes=[n["id"] for n in e["spec"]["nodes"]])


@needs_node
@pytest.mark.parametrize("key", ["bnsr-fig2a", "bnsr-fig2d", "bnsr-fig3a", "bnsr-fig4a", "bnsr-fig5a", "bnsr-fig6a"])
def test_proposition_1_on_every_figure(key):
    g = gallery_graph(key)
    r = engine.fixing_schedule(g)
    assert r["identified"]
    V = sorted(g.fully_observed | g.partially_observed)
    for seed in (1, 2):
        m = RandomModel(g, seed=seed)
        ob = m.observed()
        assert max(abs(evaluate(r["target"], ob, dict(zip(V, v))) - p) for v, p in m.truth(V).items()) < 1e-9
    assert engine.recover(g, V)["recoverable"] is True


@needs_node
def test_schedules_match_the_paper():
    s = engine.fixing_schedule(gallery_graph("bnsr-fig4a"))["schedules"]["R_X1"]
    assert set(s["after"]) == {"R_X2", "R_X3"} and s["hidden"] == ["X1"]
    s = engine.fixing_schedule(gallery_graph("bnsr-fig5a"))["schedules"]["R_X2"]
    assert s["after"] == ["R_X1+R_X3"]
    s = engine.fixing_schedule(gallery_graph("bnsr-fig6a"))["schedules"]["R_X2"]
    assert s["after"] == ["R_X4", "X4", "O3", "R_X1"]


@needs_node
def test_proposition_2_gives_every_cell_of_the_full_law():
    g = as_mgraph("dag { X1 -> X2  X1 -> R_X2  X2 -> R_X1 }")
    r = engine.fixing_schedule(g, full=True)
    assert r["identified"] and len(r["full"]) == 4
    V, Rs = sorted(g.partially_observed), sorted(g.indicators)
    m = RandomModel(g, seed=4)
    ob, joint = m.observed(), m.table(V + Rs)
    for item in r["full"]:
        for v in itertools.product((0, 1), repeat=2):
            assert evaluate(item["expr"], ob, dict(zip(V, v))) == pytest.approx(joint.prob({**dict(zip(V, v)), **item["pattern"]}), abs=1e-9)


@needs_node
@pytest.mark.parametrize("text", ["X -> R_X", "X1 -> R_X2  R_X1 -> R_X2  X2"])
def test_schedules_never_claim_a_law_that_is_not_identified(text):
    g = as_mgraph(f"dag {{ {text} }}")
    assert engine.fixing_schedule(g, full=True)["identified"] is False


def ccmv_sample(rng, n, wrong_odds=False):
    a = rng.random(n) < .45
    b = rng.random(n) < 1 / (1 + np.exp(.3 - .9 * a))
    c = rng.random(n) < 1 / (1 + np.exp(.2 - .6 * a - .7 * b))
    L = np.c_[a, b, c].astype(float)
    extra = 1.4 * L[:, 1] * L[:, 2] if wrong_odds else 0
    o1, o2 = np.exp(-1 + .5 * L[:, 1] - .4 * L[:, 2] + extra), np.exp(-1.2 + .6 * L[:, 0] + .3 * L[:, 2])
    o3 = np.exp(-1.1 - .5 * L[:, 0] + .4 * L[:, 1])
    total = 1 + o1 + o2 + o3
    pattern = (rng.random(n)[:, None] > np.c_[1 / total, (1 + o1) / total, (1 + o1 + o2) / total]).sum(1)
    for k in (1, 2, 3):
        L[pattern == k, k - 1] = np.nan
    return pd.DataFrame(L, columns=list("ABC"))


def test_ccmv_standard_error_agrees_with_the_bootstrap():
    d = ccmv_sample(np.random.default_rng(1), 2000)
    r = ccmv_variance(d, list("ABC"), "A")
    low, high = ccmv_distribution(d, list("ABC"), "A", bootstrap=300, seed=1)["intervals"][1.0]
    assert r["se"][1.0] == pytest.approx((high - low) / 3.92, rel=.15)


@pytest.mark.parametrize("cc, wrong", [("saturated", False), ("independence", False), ("saturated", True)])
def test_ccmv_intervals_cover_with_one_model_wrong(cc, wrong):
    hits = 0
    for s in range(120):
        low, high = ccmv_variance(ccmv_sample(np.random.default_rng([s, 8]), 2000, wrong), list("ABC"), "A", "dr", "logistic", cc)["intervals"][1.0]
        hits += low <= .45 <= high
    assert .88 <= hits / 120 <= 1


def test_ccmv_standard_error_counts_a_patient_once():
    d = ccmv_sample(np.random.default_rng(2), 800)
    twice = pd.concat([d, d], ignore_index=True)
    one = ccmv_variance(d, list("ABC"), "A")["se"][1.0]
    clustered = ccmv_variance(twice, list("ABC"), "A", cluster=np.r_[np.arange(800), np.arange(800)])["se"][1.0]
    assert clustered == pytest.approx(one, rel=.02)
