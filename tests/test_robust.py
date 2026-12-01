"""AIPW (robust.py): doubly robust when the target is missing at random given recorded covariates."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("scipy")

from amr_identifiability.model import MissingDataModel


def simulate(n=40000, seed=0):
    """Y depends on an interaction of A and B that a main-effects outcome model misses; the
    missingness model is main effects, so AIPW stays consistent through the propensity."""
    rng = np.random.default_rng(seed)
    a, b, c = (rng.integers(0, 2, n) for _ in range(3))
    y = (rng.random(n) < 0.1 + 0.1 * a + 0.1 * b + 0.5 * a * b + 0.1 * c).astype(int)
    pmiss = 1 / (1 + np.exp(-(-1.5 + 1.8 * a + 1.2 * b - 0.8 * c)))
    df = pd.DataFrame({"A": a, "B": b, "C": c, "Y": y.astype(float)})
    df.loc[rng.random(n) < pmiss, "Y"] = np.nan
    return df, y.mean()


G = "dag { A -> Y; B -> Y; C -> Y; A -> R_Y; B -> R_Y; C -> R_Y }"


def test_aipw_consistent_with_a_wrong_outcome_model():
    df, truth = simulate()
    m = MissingDataModel(df, graph=G, target="Y")
    e = m.estimate(method="aipw")
    assert e.distribution[1] == pytest.approx(truth, abs=0.01)
    lo, hi = e.intervals[1]
    assert lo <= truth <= hi and hi - lo < 0.03
    assert abs(e.complete_case[1] - truth) > 0.05
    assert sum(e.distribution.values()) == pytest.approx(1)


def test_aipw_bootstrap_and_clusters():
    df, truth = simulate(3000, 1)
    df["site"] = np.arange(len(df)) % 40
    m = MissingDataModel(df, graph=G, target="Y", cluster="site")
    e = m.estimate(method="aipw_interactions", bootstrap=25)
    assert e.intervals[1][0] <= truth <= e.intervals[1][1]


def test_aipw_refuses_mnar():
    df, _ = simulate(2000)
    m = MissingDataModel(df, graph="dag { A -> Y; Y -> R_Y }", target="Y")
    with pytest.raises(ValueError, match="AIPW does not apply"):
        m.estimate(method="aipw")
