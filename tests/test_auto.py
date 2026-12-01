"""plan() and estimate("auto"): which estimators apply, paired bootstrap, route agreement; and the
safety fixes that came with them (weights in every estimator, the level guard, the Node message)."""

import shutil

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("scipy")
needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")

from amr_identifiability.model import AutoEstimate, MissingDataModel, Status  # noqa: E402

G = "dag { W -> X; W -> Y; X -> Y; W -> R_X; X -> R_Y }"


def simulate(n=8000, seed=0, rx_on_y=0.0):
    """R_X depends on W (and on Y when rx_on_y > 0, which G does not allow); R_Y depends on X."""
    rng = np.random.default_rng(seed)
    w = rng.integers(0, 2, n)
    x = (rng.random(n) < 0.3 + 0.4 * w).astype(int)
    y = (rng.random(n) < 0.2 + 0.25 * w + 0.35 * x).astype(int)
    df = pd.DataFrame({"W": w, "X": x, "Y": y}).astype(float)
    df.loc[rng.random(n) < np.where(x == 1, 0.65, 0.2), "Y"] = np.nan
    df.loc[rng.random(n) < np.clip(np.where(w == 1, 0.4, 0.15) + rx_on_y * y, 0, 1), "X"] = np.nan
    return df, y.mean()


@needs_node
def test_plan_lists_what_applies_and_why():
    df, _ = simulate(2000)
    plan = {c.method: c for c in MissingDataModel(df, graph=G, target="Y").plan()}
    assert all(plan[m].applies for m in ("plugin", "logistic", "gcomp", "pattern", "pattern_loglinear", "ccmv_dr"))
    assert not plan["aipw"].applies and "fully observed" in plan["aipw"].reason
    assert not plan["shadow"].applies
    assert plan["ccmv_dr"].assumption == "CCMV" and plan["plugin"].assumption == "graph"


@needs_node
def test_auto_on_the_right_graph_agrees_and_covers():
    df, truth = simulate(4000, 1)
    a = MissingDataModel(df, graph=G, target="Y").estimate_all(bootstrap=40, include_ccmv=False)
    assert isinstance(a, AutoEstimate) and a.reference == "plugin"
    assert a.agree is True
    for r in a.rows:
        if r["assumption"] == "graph":
            assert r["interval"][0] <= truth <= r["interval"][1], r["method"]
    assert abs(a.complete_case - truth) > 0.03
    assert "agree within sampling error" in str(a)
    assert set(a.to_frame()["method"]) >= {"plugin", "gcomp", "pattern"}
    # estimate("auto") is the same call, CCMV included and shown apart
    b = MissingDataModel(df.iloc[:1500], graph=G, target="Y").estimate("auto", bootstrap=8)
    assert {"ccmv_dr", "plugin"} <= {r["method"] for r in b.rows}
    assert all(d["method"] not in ("ccmv_ipw", "ccmv_pm", "ccmv_dr") for d in b.differences)


@needs_node
def test_auto_flags_a_planted_violation():
    """X's missingness depends on Y, which G denies. Theorem 1 then uses a biased P(X | W, R_X = 0),
    while the pattern model (no self-censoring, still true) is right: the routes disagree."""
    df, truth = simulate(6000, 2, rx_on_y=0.35)
    a = MissingDataModel(df, graph=G, target="Y").estimate_all(bootstrap=40, include_ccmv=False)
    assert a.agree is False
    bad = {d["method"] for d in a.differences if d["disagrees"]}
    assert bad & {"pattern", "pattern_loglinear"}
    pattern = next(r for r in a.rows if r["method"] == "pattern")
    assert pattern["interval"][0] <= truth <= pattern["interval"][1]
    # a smoothing model's tiny offset is not flagged
    assert not any(d["disagrees"] for d in a.differences if d["method"] in ("logistic", "gcomp"))


@needs_node
def test_auto_without_a_graph_route_points_to_bounds():
    df, _ = simulate(1500, 3)
    # W causes R_Y directly, so it cannot be a shadow variable: nothing recovers P(Y) under the graph
    m = MissingDataModel(df[["W", "Y"]], graph="dag { W -> Y; W -> R_Y; Y -> R_Y }", target="Y")
    assert m.identify().generic is None
    a = m.estimate_all(bootstrap=5)
    assert all(r["assumption"] == "CCMV" for r in a.rows)
    assert "bound()" in str(a)


@pytest.mark.parametrize("method", ["pattern", "ccmv_dr"])
@needs_node
def test_weights_equal_duplicated_rows(method):
    """Regression: the pattern and CCMV estimators ignored `weights`."""
    G2 = "dag { X -> Y; X -> R_Y; Y -> R_X }"
    rng = np.random.default_rng(4)
    n = 3000
    x = rng.integers(0, 2, n)
    y = (rng.random(n) < 0.3 + 0.4 * x).astype(int)
    df = pd.DataFrame({"X": x, "Y": y}).astype(float)
    df.loc[rng.random(n) < np.where(x == 1, 0.5, 0.2), "Y"] = np.nan
    df.loc[rng.random(n) < np.where(y == 1, 0.3, 0.1), "X"] = np.nan
    w = rng.integers(1, 4, n).astype(float)
    dup = df.loc[df.index.repeat(w.astype(int))].reset_index(drop=True)
    a = MissingDataModel(df, graph=G2, target="Y", weights=w).estimate(method)
    b = MissingDataModel(dup, graph=G2, target="Y").estimate(method)
    assert a.distribution[1.0] == pytest.approx(b.distribution[1.0], abs=1e-9)
    assert a.complete_case[1.0] == pytest.approx(b.complete_case[1.0], abs=1e-12)


def test_many_levels_are_refused_with_a_way_out():
    from amr_identifiability.variables import discretise

    rng = np.random.default_rng(5)
    df = pd.DataFrame({"AGE": rng.normal(50, 15, 500).round(1), "Y": rng.integers(0, 2, 500).astype(float)})
    df.loc[::5, "Y"] = np.nan
    m = MissingDataModel(df, graph="dag { AGE -> Y; AGE -> R_Y }", target="Y")
    assert any("distinct values" in p and "discretise" in p for p in m.problems)
    assert m.identify().status is Status.INVALID_SPECIFICATION
    assert not MissingDataModel(df, graph="dag { AGE -> Y; AGE -> R_Y }", target="Y", max_levels=None).problems
    d2, cuts = discretise(df, {"AGE": [40, 60]})
    assert d2["AGE"].nunique() == 3 and cuts["AGE"] == [40.0, 60.0]
    assert set(d2["AGE"]) == {"[-inf, 40)", "[40, 60)", "[60, inf)"}
    assert not MissingDataModel(d2, graph="dag { AGE -> Y; AGE -> R_Y }", target="Y").problems
    # a missing value stays missing; quantile bins come from recorded values only
    gap = df.copy()
    gap.loc[3, "AGE"] = np.nan
    d3, cuts3 = discretise(gap, {"AGE": 4}, labels="code")
    assert pd.isna(d3.loc[3, "AGE"]) and len(cuts3["AGE"]) == 3 and set(d3["AGE"].dropna()) == {0, 1, 2, 3}


def test_missing_node_message_says_what_to_do(monkeypatch):
    import amr_identifiability.viz as viz

    monkeypatch.setattr(viz.shutil, "which", lambda name: None)
    with pytest.raises(viz.NodeNotFoundError, match="nodejs.org"):
        viz.run_node({"action": "recover", "items": []})
