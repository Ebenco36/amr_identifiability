"""Nabi & Bhattacharya (2023): Theorems 1-4. Exact laws first, then calibration on simulated data."""

import itertools
import shutil

import numpy as np
import pandas as pd
import pytest

from amr_identifiability import MGraph, MissingDataModel, engine
from amr_identifiability.adapters import as_mgraph
from amr_identifiability.testability import block_parallel_test, criss_cross, sequential_mar_test, sequential_mnar_test

ORDER = ["X1", "X2", "X3"]


def _table(rng, shape):
    return rng.uniform(.15, .85, shape)


def _bern(p, r):
    """P(recorded = r), with p = P(recorded = 1)."""
    return p if r else 1 - p


def exact(model, seed, violate=False):
    """An exact law as a frequency-weighted table, satisfying the model unless `violate`."""
    rng = np.random.default_rng(seed)
    px = rng.dirichlet(np.full(8, 3.0)).reshape(2, 2, 2)
    a, b, c = _table(rng, (2, 2, 2)), _table(rng, (2, 3, 3)), _table(rng, (2, 2, 3, 3))
    bad = _table(rng, (2, 2))
    rows = {}
    for x in itertools.product((0, 1), repeat=3):
        for r in itertools.product((0, 1), repeat=3):
            s1, s2 = x[0] if r[0] else 2, x[1] if r[1] else 2
            if model == "mar":
                p1 = bad[x[1], x[2]] if violate else a[0, 0, 0]
                p2, p3 = b[r[0], s1, 0], c[r[0], r[1], s1, s2]
            elif model == "mnar":
                p1 = a[x[1], x[2], 0]
                p2 = bad[r[0], x[0]] if violate else b[r[0], x[2], 0]
                p3 = c[r[0], r[1], 0, 0]
            else:
                p1, p2, p3 = a[x[1], x[2], 0], b[x[0], x[2], 0], c[x[0], x[1], 0, 0]
                if violate:
                    p2 = bad[r[0], x[0]]
            key = tuple(x[i] if r[i] else np.nan for i in range(3))
            k = tuple("m" if np.isnan(v) else v for v in key)
            rows.setdefault(k, [key, 0.0])[1] += px[x] * _bern(p1, r[0]) * _bern(p2, r[1]) * _bern(p3, r[2])
    d = pd.DataFrame([{"X1": v[0][0], "X2": v[0][1], "X3": v[0][2], "w": v[1] * 1e6} for v in rows.values()])
    return d


CASES = [("mar", sequential_mar_test), ("mnar", sequential_mnar_test), ("block", block_parallel_test)]


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("model, test", CASES)
def test_the_restriction_holds_exactly_in_a_law_of_the_model(model, test, seed):
    d = exact(model, seed)
    out = test(d, ORDER, weights=d["w"].to_numpy())
    assert out.tested and not out.rejected
    for s in out.steps:
        assert s.statistic < 1e-6, s


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("model, test", CASES)
def test_a_law_outside_the_model_is_rejected(model, test, seed):
    d = exact(model, seed, violate=True)
    assert test(d, ORDER, weights=d["w"].to_numpy()).rejected


expit = lambda x: 1 / (1 + np.exp(-x))  # noqa: E731


def substantive(rng, n):
    x1 = rng.random(n) < .45
    x2 = rng.random(n) < expit(-.3 + .9 * x1)
    x3 = rng.random(n) < expit(-.2 + .6 * x1 + .7 * x2)
    return x1.astype(int), x2.astype(int), x3.astype(int)


def frame(x, r):
    return pd.DataFrame({f"X{i + 1}": np.where(r[i], x[i].astype(float), np.nan) for i in range(3)})


def simulate(model, rng, n):
    x = substantive(rng, n)
    if model == "mar":
        r1 = rng.random(n) < .75
        star = np.where(r1, x[0], 2)
        r2 = rng.random(n) < expit(.7 + .5 * r1 + np.select([star == 0, star == 1], [-.4, .5], 0))
        s2 = np.where(r2, x[1], 2)
        r3 = rng.random(n) < expit(.6 + .4 * r1 + .3 * r2 + .5 * (star == 1) - .6 * (s2 == 1))
    elif model == "mnar":
        r1 = rng.random(n) < expit(.8 + .6 * x[1] - .5 * x[2])
        r2 = rng.random(n) < expit(.7 + .4 * r1 + .6 * x[2])
        r3 = rng.random(n) < expit(.8 + .5 * r1 - .3 * r2)
    else:
        r1 = rng.random(n) < expit(.8 + .6 * x[1] - .4 * x[2])
        r2 = rng.random(n) < expit(.9 + .5 * x[0] - .3 * x[2])
        r3 = rng.random(n) < expit(.9 + .4 * x[0] + .4 * x[1])
    return frame(x, (r1, r2, r3))


@pytest.mark.parametrize("model, test", CASES)
def test_the_error_rate_is_near_the_nominal_level(model, test):
    rejected = sum(test(simulate(model, np.random.default_rng([s, 7]), 4000), ORDER).rejected for s in range(200))
    assert rejected / 200 <= .10


def test_repeated_records_of_a_patient_are_one_cluster():
    d = simulate("mar", np.random.default_rng(3), 1500)
    twice = pd.concat([d, d], ignore_index=True)
    ids = np.r_[np.arange(len(d)), np.arange(len(d))]
    plain = sequential_mar_test(d, ORDER).steps[0].statistic
    clustered = sequential_mar_test(twice, ORDER, cluster=ids).steps[0].statistic
    naive = sequential_mar_test(twice, ORDER).steps[0].statistic
    assert clustered == pytest.approx(plain, rel=.05) and naive == pytest.approx(2 * plain, rel=.05)


def test_nothing_is_imputed_and_inputs_are_checked():
    d = simulate("block", np.random.default_rng(1), 300)
    before = d.copy()
    block_parallel_test(d, ORDER)
    pd.testing.assert_frame_equal(d, before)
    with pytest.raises(ValueError, match="not in the data"):
        sequential_mar_test(d, ["X1", "nope"])
    with pytest.raises(ValueError, match="twice"):
        sequential_mnar_test(d, ["X1", "X1"])
    with pytest.raises(ValueError, match="at least two"):
        sequential_mar_test(d, ["X1"])
    with pytest.raises(ValueError, match="covariates must be fully observed"):
        sequential_mar_test(d, ["X1", "X2"], covariates=["X3"])


def test_a_table_with_no_variation_is_not_called_a_pass():
    d = pd.DataFrame({"X1": [0.0, 1.0] * 50, "X2": [1.0, 0.0] * 50})
    out = sequential_mar_test(d, ["X1", "X2"])
    assert not out.tested and out.verdict == "not testable with these data"


def test_a_rejection_stops_the_sequence():
    d = exact("mar", 1, violate=True)
    # X3 is unrelated to the violation at the last step, the violation appears at R_X1
    out = sequential_mar_test(d, ORDER, weights=d["w"].to_numpy())
    assert out.steps[-1].rejected and not out.not_run
    e = exact("mnar", 1, violate=True)
    out = sequential_mnar_test(e, ORDER, weights=e["w"].to_numpy())
    assert out.rejected and sum(s.rejected for s in out.steps) == 1


def test_model_method():
    d = simulate("mar", np.random.default_rng(5), 3000)
    g = as_mgraph("dag { X1 -> X2  X1 -> X3  X2 -> X3  R_X1 -> R_X2  R_X1 -> R_X3  R_X2 -> R_X3 }")
    m = MissingDataModel(d, g, "X3")
    assert m.test_mechanism("sequential_mar", order=ORDER).verdict == "not rejected"
    assert m.test_mechanism("block_parallel").steps
    with pytest.raises(ValueError, match="needs `order`"):
        m.test_mechanism("sequential_mnar")
    with pytest.raises(ValueError, match="kind must be"):
        m.test_mechanism("mar")


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")
@pytest.mark.parametrize("link", ["X1 -> X2", "X2 -> X1", "U [latent] U -> X1 U -> X2"])
def test_criss_cross_is_not_recoverable(link):
    g = as_mgraph(f"dag {{ {link}  X2 -> R_X1  R_X1 -> R_X2  X1 -> R_X2 }}")
    assert criss_cross(g) == [("X1", "X2")]
    r = engine.recover(g, ["X1", "X2"])
    assert r["recoverable"] is False and r["method"] == "criss-cross"


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")
def test_criss_cross_needs_the_pair_to_be_joined_and_covers_only_joint_targets():
    free = as_mgraph("dag { X2 -> R_X1  R_X1 -> R_X2  X1 -> R_X2 }")
    assert criss_cross(free) == [] and engine.recover(free, ["X1", "X2"])["recoverable"] is True
    g = as_mgraph("dag { X1 -> X2  X2 -> R_X1  R_X1 -> R_X2  X1 -> R_X2 }")
    assert engine.recover(g, ["X2"], ["X1"])["method"] != "criss-cross"
