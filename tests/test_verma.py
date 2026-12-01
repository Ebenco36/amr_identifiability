"""Verma constraints (Nabi & Bhattacharya 2023): found, calibrated under the null, and powerful."""

import shutil

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("scipy")
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")

from amr_identifiability.adapters import as_mgraph
from amr_identifiability.mgraph import PROXY_SUFFIX, R_PREFIX
from amr_identifiability.simulate import RandomModel
from amr_identifiability.verma import test_verma as run_verma, verma_constraints

# X1 and X2 are independent, but conditioning on R_X2 (which X3, their common child, drives)
# opens the collider: untestable as an ordinary independence, testable in do(R_X2 = 0)
GRAPH = "X1 -> X3\nX2 -> X3\nX3 -> R_X2\nR_X2 -> R_X1\nX1\nX2\nX3\nR_X1\nR_X2\nR_X3"


def sample(g, n, seed):
    m = RandomModel(g, seed=seed)
    p = m.joint()
    rng = np.random.default_rng(seed + 1000)
    idx = rng.choice(len(p), size=n, p=p / p.sum())
    st = m._states()[idx]
    d = {v: st[:, i] for i, v in enumerate(m.nodes)}
    out = {v: d[v].astype(float) for v in g.fully_observed}
    for v in g.partially_observed:
        r = d[R_PREFIX + v]
        out[R_PREFIX + v] = r
        out[v + PROXY_SUFFIX] = np.where(r == 0, d[v], np.nan)
    return pd.DataFrame(out)


def test_the_constraint_is_found_and_is_not_an_ordinary_independence():
    g = as_mgraph(GRAPH)
    vcs = verma_constraints(g)
    assert any(vc.intervene == ("R_X2",) and vc.statement.x | vc.statement.y == {"X1", "X2"} for vc in vcs)
    for vc in vcs:
        assert not g.implies(vc.statement)


def test_size_and_power():
    g = as_mgraph(GRAPH)
    vc = next(v for v in verma_constraints(g) if v.statement.x | v.statement.y == {"X1", "X2"})
    null = [run_verma(sample(g, 6000, s), g, vc).p for s in range(40)]
    assert np.mean(np.array(null) < 0.05) <= 0.15
    g2 = g.with_changes(add=[("X1", "X2")])
    alt = [run_verma(sample(g2, 6000, s), g, vc).p for s in range(15)]
    assert np.mean(np.array(alt) < 0.05) >= 0.6


def test_model_reports_verma_tests_and_full_law_witness():
    from amr_identifiability.model import MissingDataModel

    g = as_mgraph(GRAPH)
    eng = sample(g, 6000, 1)
    df = pd.DataFrame({v: eng[v + PROXY_SUFFIX] for v in ["X1", "X2", "X3"]})
    m = MissingDataModel(df, GRAPH, target="X3")
    ident = m.identify()
    assert ident.full_law is True
    tests = m.test(permutations=0)
    assert any("do(R_X2 = 0)" in t.statement for t in tests)
    sc = MissingDataModel(pd.DataFrame({"Y": [0, 1, np.nan, 1.0]}), "Y -> R_Y\nY", target="Y").identify()
    assert sc.full_law is False and sc.full_law_witnesses[0]["kind"] == "self-censoring"
