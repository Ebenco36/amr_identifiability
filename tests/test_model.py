"""MissingDataModel end to end on simulated data with a known answer."""

import shutil

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("scipy")
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")

from amr_identifiability.bounds import MonotoneSelection
from amr_identifiability.model import MissingDataModel, SpecificationError, Status

expit = lambda v: 1 / (1 + np.exp(-v))  # noqa: E731


def mar(n=30000, seed=1):
    rng = np.random.default_rng(seed)
    x = rng.integers(0, 2, n)
    y = (rng.random(n) < 0.2 + 0.5 * x).astype(float)
    r = rng.random(n) < expit(-1 + 2 * x)          # missing more often when x = 1
    return pd.DataFrame({"X": x, "Y": np.where(r, np.nan, y)}), y.mean()


def test_mar_is_identified_and_estimated():
    df, truth = mar()
    m = MissingDataModel(df, "X -> Y\nX -> R_Y", target="Y")
    ident = m.identify()
    assert ident.status is Status.IDENTIFIED and ident.formula
    est = m.estimate(bootstrap=30)
    assert abs(est.distribution[1.0] - truth) < 0.015
    assert est.intervals[1.0][0] < est.distribution[1.0] < est.intervals[1.0][1]
    assert abs(est.complete_case[1.0] - truth) > 0.05     # complete cases are biased here
    assert abs(m.estimate("logistic").distribution[1.0] - truth) < 0.015
    b = m.bound()
    assert b.lower <= truth <= b.upper


def test_self_masking_is_not_identified_but_bounded():
    rng = np.random.default_rng(2)
    n = 20000
    y = (rng.random(n) < 0.3).astype(float)
    r = rng.random(n) < expit(-1.5 + 2 * y)          # resistant results more often missing
    df = pd.DataFrame({"Y": np.where(r, np.nan, y)})
    m = MissingDataModel(df, "Y -> R_Y\nY", target="Y")
    ident = m.identify()
    assert ident.status is Status.NON_IDENTIFIED and ident.certificate
    with pytest.raises(SpecificationError):
        m.estimate()
    b = m.bound()
    assert b.lower <= y.mean() <= b.upper
    hi = m.bound(assumptions=[MonotoneSelection("missing_higher")])
    assert hi.lower <= y.mean() <= hi.upper and hi.width < b.width
    s = m.sensitivity(gammas=(1, 2, 8), threshold=y.mean())
    assert s["rows"][0][1] == pytest.approx(s["rows"][0][2])        # gamma = 1: a point (MAR)
    assert s["tipping_gamma"] in (2, 8)


def test_no_self_censoring_route_on_data():
    # the graph from the Ananke cross-check, simulated: indicators depend on other variables and on R_X1
    rng = np.random.default_rng(3)
    n = 200000
    x1 = rng.integers(0, 2, n)
    x2 = rng.integers(0, 2, n)
    x3 = (rng.random(n) < 0.2 + 0.3 * x1 + 0.3 * x2).astype(int)
    r3 = rng.random(n) < expit(-1 + 1.2 * x1)
    r1 = rng.random(n) < expit(-1 + 1.0 * x2 - 0.8 * x3)
    r2 = rng.random(n) < expit(-1.2 + 0.9 * x3 + 1.0 * r1)
    df = pd.DataFrame({"X1": np.where(r1, np.nan, x1), "X2": np.where(r2, np.nan, x2), "X3": np.where(r3, np.nan, x3)})
    text = "X1 -> X3\nX2 -> X3\nX1 -> R_X3\nX2 -> R_X1\nX3 -> R_X1\nX3 -> R_X2\nR_X1 -> R_X2"
    m = MissingDataModel(df, text, target="X3")
    ident = m.identify()
    assert ident.status is Status.IDENTIFIED
    assert abs(m.estimate().distribution[1] - x3.mean()) < 0.01


def test_tests_run_without_r():
    df, _ = mar()
    df["W"] = np.random.default_rng(0).integers(0, 2, len(df))     # unrelated: W independent of everything
    m = MissingDataModel(df, "X -> Y\nX -> R_Y\nW", target="Y")
    tests = m.test(permutations=0)
    assert tests and all(t.p is not None for t in tests)
    assert not any(t.rejected for t in tests)
    text = m.report(test=True)
    assert "IDENTIFIED" in text and "Worst-case bounds" in text


def test_invalid_specifications():
    df, _ = mar()
    df.loc[:10, "X"] = np.nan                                  # X has missing values but no R_X
    m = MissingDataModel(df, "X -> Y\nX -> R_Y", target="Y")
    assert m.identify().status is Status.INVALID_SPECIFICATION
    assert MissingDataModel(mar()[0], "X -> Y\nX -> R_Y", target="Z").identify().status is Status.INVALID_SPECIFICATION


def test_networkx_graph_input():
    import networkx as nx

    df, truth = mar()
    m = MissingDataModel(df, nx.DiGraph([("X", "Y"), ("X", "R_Y")]), target="Y")
    assert m.identify().status is Status.IDENTIFIED


def _true_or(x, y):
    p = lambda a, b: np.mean((x == a) & (y == b))  # noqa: E731
    return p(1, 1) * p(0, 0) / (p(1, 0) * p(0, 1))


def test_odds_ratio_under_self_masking():
    # P(X, Y) is not recoverable (Y -> R_Y), but selection depends on Y only: the odds ratio is
    rng = np.random.default_rng(5)
    n = 200000
    x = rng.integers(0, 2, n)
    y = (rng.random(n) < expit(-0.5 + 1.2 * x)).astype(float)
    r = rng.random(n) < expit(-1 + 1.5 * y)
    df = pd.DataFrame({"X": x, "Y": np.where(r, np.nan, y)})
    m = MissingDataModel(df, "X -> Y\nY -> R_Y", target="Y")
    assert m.identify().status is Status.NON_IDENTIFIED
    o = m.odds_ratio("X", "Y")
    assert o["status"] == "IDENTIFIED" and o["method"].startswith("complete cases")
    t = _true_or(x, y)
    assert o["interval"][0] < t < o["interval"][1] and abs(np.log(o["odds_ratio"] / t)) < 0.05


def test_odds_ratio_from_a_recovered_joint_and_unresolved():
    df, _ = mar()
    o = MissingDataModel(df, "X -> Y\nX -> R_Y", target="Y").odds_ratio("X", "Y")
    assert o["status"] == "IDENTIFIED" and o["method"].startswith("from P(")
    # selection on both X and Y: neither criterion holds
    rng = np.random.default_rng(6)
    n = 5000
    x = rng.integers(0, 2, n)
    y = rng.integers(0, 2, n).astype(float)
    r = rng.random(n) < expit(-1 + x + y)
    df = pd.DataFrame({"X": x, "Y": np.where(r, np.nan, y)})
    o = MissingDataModel(df, "X -> Y\nX -> R_Y\nY -> R_Y", target="Y").odds_ratio("X", "Y")
    assert o["status"] == "UNRESOLVED"


def test_ccmv_estimator_through_the_model():
    df, truth = mar()
    m = MissingDataModel(df, "X -> Y\nX -> R_Y", target="Y")
    e = m.estimate("ccmv_dr")
    # with one incomplete variable, CCMV is MAR given the recorded variables: consistent here
    assert abs(e.distribution[1.0] - truth) < 0.015 and "CCMV" in e.method


def test_gcomp_agrees_with_plugin_and_truth():
    df, truth = mar()
    m = MissingDataModel(df, "X -> Y\nX -> R_Y", target="Y")
    g = m.estimate("gcomp", bootstrap=20)
    assert abs(g.distribution[1.0] - m.estimate("plugin").distribution[1.0]) < 1e-3
    assert abs(g.distribution[1.0] - truth) < 0.015
    lo, hi = g.intervals[1.0]
    assert lo < g.distribution[1.0] < hi
