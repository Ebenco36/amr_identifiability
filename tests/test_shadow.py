"""Shadow variables: generic identification of a self-masked target (shadow.py), its estimator,
its likelihood-ratio test, and how MissingDataModel reports it."""

import itertools

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("scipy")

from amr_identifiability.adapters import as_mgraph
from amr_identifiability.model import MissingDataModel, Status
from amr_identifiability.shadow import find_shadow, shadow_distribution


def population(p_w, p_y_w, p_r_y, p_r_wy=None):
    """The exact law as a weighted table: one row per (W, Y, R_Y) cell, weight its probability.
    p_r_wy, when given, lets missingness depend on W too (shadow violated)."""
    rows, wts = [], []
    for w, y in itertools.product((0, 1), (0, 1)):
        pw = p_w if w else 1 - p_w
        py = p_y_w[w] if y else 1 - p_y_w[w]
        pm = p_r_y[y] if p_r_wy is None else p_r_wy[w][y]
        rows += [{"W": w, "Y": y}, {"W": w, "Y": np.nan}]
        wts += [pw * py * (1 - pm), pw * py * pm]
    return pd.DataFrame(rows), np.array(wts)


def test_find_shadow_cases():
    g = as_mgraph("dag { W -> Y; Y -> R_Y }")
    assert find_shadow(g, "Y", {"W", "Y"})["shadow"] == ["W"]
    # a latent common cause of Y and R_Y: conditioning on Y opens W -> Y <-> R_Y
    assert find_shadow(as_mgraph("dag { W -> Y; Y <-> R_Y }"), "Y", {"W", "Y"}) is None
    # W causes R_Y directly: W is no shadow, but it can be conditioned on while V is the shadow
    sh = find_shadow(as_mgraph("dag { V -> Y; W -> Y; W -> R_Y; Y -> R_Y }"), "Y", {"V", "W", "Y"})
    assert sh["shadow"] == ["V"] and sh["within"] == ["W"]
    # nothing associated with Y: no shadow
    assert find_shadow(as_mgraph("dag { W; Y -> R_Y }"), "Y", {"W", "Y"}) is None


def test_exact_at_the_population_law():
    df, w = population(0.4, {0: 0.2, 1: 0.7}, {0: 0.2, 1: 0.6})
    truth = 0.6 * 0.2 + 0.4 * 0.7
    r = shadow_distribution(df, "Y", ["W"], weights=w)
    assert r["distribution"][1] == pytest.approx(truth, abs=1e-8)
    assert r["missing_odds"][0][1] == pytest.approx(0.6 / 0.4, rel=1e-6)
    assert r["missing_odds"][0][0] == pytest.approx(0.2 / 0.8, rel=1e-6)
    assert not r["overidentified"]


def test_rank_deficient_shadow_is_flagged():
    # W independent of Y: the system has no unique solution and the diagnostic says so
    df, w = population(0.4, {0: 0.5, 1: 0.5}, {0: 0.2, 1: 0.6})
    assert shadow_distribution(df, "Y", ["W"], weights=w)["rank"] < 1e-8


def simulate(n, seed, violate=0.0):
    rng = np.random.default_rng(seed)
    a = rng.integers(0, 2, n)
    b = (rng.random(n) < 0.3 + 0.4 * a).astype(int)
    y = (rng.random(n) < 0.15 + 0.35 * a + 0.35 * b).astype(int)
    miss = rng.random(n) < np.clip(np.where(y == 1, 0.5, 0.2) + violate * b, 0, 1)
    df = pd.DataFrame({"A": a, "B": b, "Y": y.astype(float)})
    df.loc[miss, "Y"] = np.nan
    return df, y.mean()


GRAPH = "dag { A -> B; A -> Y; B -> Y; Y -> R_Y }"


def test_model_reports_generic_identification_and_estimates():
    df, truth = simulate(20000, 1)
    m = MissingDataModel(df, graph=GRAPH, target="Y")
    ident = m.identify()
    assert ident.status is Status.NON_IDENTIFIED          # not recoverable in Mohan & Pearl's sense
    assert ident.generic and set(ident.generic["shadow"]) == {"A", "B"}
    e = m.estimate(method="shadow", bootstrap=100)
    lo, hi = e.intervals[1]
    assert lo <= truth <= hi
    assert abs(e.complete_case[1] - truth) > 0.05          # the complete cases are badly off
    # the overidentification test is part of test() and does not reject the right model
    shadow_tests = [t for t in m.test(permutations=99) if t.statement.startswith("shadow model")]
    assert len(shadow_tests) == 1 and shadow_tests[0].p > 0.01


def test_violated_shadow_is_rejected():
    df, truth = simulate(20000, 2, violate=0.3)
    m = MissingDataModel(df, graph=GRAPH, target="Y")
    t = [t for t in m.test(permutations=99) if t.statement.startswith("shadow model")][0]
    assert t.rejected and t.p < 1e-6


def test_no_shadow_means_no_shadow_estimate():
    df = pd.DataFrame({"Y": [1.0, 0.0, np.nan] * 50})
    m = MissingDataModel(df, graph="dag { Y -> R_Y }", target="Y")
    assert m.identify().generic is None
    with pytest.raises(ValueError):
        m.estimate(method="shadow")


def test_pattern_estimator_follows_the_graph_not_the_route():
    """X -> R_Y, Y -> R_X is recovered by R-factorisation, but the graph also implies no
    self-censoring, so the pattern estimators apply."""
    rng = np.random.default_rng(3)
    n = 30000
    x = rng.integers(0, 2, n)
    y = (rng.random(n) < 0.3 + 0.4 * x).astype(int)
    df = pd.DataFrame({"X": x.astype(float), "Y": y.astype(float)})
    df.loc[rng.random(n) < np.where(x == 1, 0.6, 0.2), "Y"] = np.nan
    df.loc[rng.random(n) < np.where(y == 1, 0.4, 0.1), "X"] = np.nan
    m = MissingDataModel(df, graph="dag { X -> Y; X -> R_Y; Y -> R_X }", target="Y")
    assert m.self_censoring() == []
    assert m.estimate(method="pattern").distribution[1] == pytest.approx(y.mean(), abs=0.015)
    m2 = MissingDataModel(df, graph="dag { X -> Y; Y -> R_Y; Y -> R_X }", target="Y")
    assert m2.self_censoring() == ["Y"]
    with pytest.raises(ValueError):
        m2.estimate(method="pattern")


def test_a_child_of_the_target_can_be_its_shadow_and_pruning_it_loses_the_point():
    """Y -> Z, Y -> R_Y: Z is a descendant of Y, yet a shadow variable. With Z the identification
    region is a point (the bilinear bounds agree with the shadow estimate); pruning to Y's ancestors
    leaves the worst-case interval. So a query-specific graph reduction must keep such descendants."""
    from amr_identifiability.bounds import Independence, bounds

    rng = np.random.default_rng(1)
    n = 20000
    y = (rng.random(n) < 0.4).astype(int)
    z = (rng.random(n) < np.where(y == 1, 0.8, 0.25)).astype(int)
    df = pd.DataFrame({"Y": y, "Z": z}).astype(float)
    df.loc[rng.random(n) < np.where(y == 1, 0.5, 0.2), "Y"] = np.nan
    m = MissingDataModel(df, graph="dag { Y -> Z; Y -> R_Y }", target="Y")
    assert m.identify().generic["shadow"] == ["Z"]
    est = m.estimate("shadow").distribution[1.0]
    b = bounds(df.assign(M=df["Y"].isna().astype(int)), "Y", 1.0, assumptions=[Independence("Z", "M", ("Y",))])
    assert b.upper - b.lower < 1e-6 and abs(b.lower - est) < 1e-6
    pruned = MissingDataModel(df[["Y"]], graph="dag { Y -> R_Y }", target="Y").bound()
    assert pruned.upper - pruned.lower > 0.3 and pruned.lower < est < pruned.upper
