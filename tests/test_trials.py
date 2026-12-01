"""The field-trial harness (trials.py) on a synthetic complete table: right graphs pass, a
testable wrong graph is caught, and the scores are computed from the complete table."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("scipy")

from amr_identifiability.trials import binarise, run_scenario, standard_scenarios


@pytest.fixture(scope="module")
def complete():
    rng = np.random.default_rng(0)
    n = 4000
    w = rng.integers(0, 2, n)
    x = (rng.random(n) < 0.3 + 0.4 * w).astype(int)
    y = (rng.random(n) < 0.15 + 0.3 * w + 0.35 * x).astype(int)
    return pd.DataFrame({"W": w, "X": x, "Y": y})


def by_name(name):
    return next(s for s in standard_scenarios() if s.name == name)


@pytest.mark.parametrize("name", ["MAR on W", "MNAR, recoverable", "Self-masking, shadow"])
def test_right_graphs_pass(complete, name):
    r = run_scenario(complete, by_name(name), reps=4, bootstrap=40, permutations=49)
    ok, why = r.verdict()
    assert ok, why
    assert r.truth == pytest.approx(complete["Y"].mean())


def test_testable_wrong_graph_is_caught(complete):
    r = run_scenario(complete, by_name("Wrong graph (MAR told MCAR)"), reps=3, bootstrap=0, permutations=49)
    m = r.metrics()
    assert m["reject_rate"] == 1.0 and abs(m["plugin_bias"]) > 0.03


def test_binarise():
    raw = pd.DataFrame({"a": [1, 2, 3, 4], "b": [0, 0, 5, 1]})
    out = binarise(raw, {"A": ("a", "median"), "B": ("b", lambda s: s > 0)})
    assert out["A"].tolist() == [0, 0, 1, 1] and out["B"].tolist() == [0, 0, 1, 1]
    with pytest.raises(ValueError):
        binarise(pd.DataFrame({"a": [1, None]}), {"A": ("a", 1)})
