"""Pattern-model (no self-censoring) estimators on data simulated from the model."""

import itertools
import shutil

import numpy as np
import pandas as pd
import pytest

from amr_identifiability.pattern import pattern_distribution, pattern_mean, pattern_weights

V = ["X1", "X2", "X3"]


def simulate(n=60000, seed=0):
    rng = np.random.default_rng(seed)
    x1 = rng.integers(0, 2, n)
    x2 = (rng.random(n) < 0.3 + 0.4 * x1).astype(int)
    x3 = (rng.random(n) < 0.2 + 0.3 * x1 + 0.3 * x2).astype(int)
    X = np.column_stack([x1, x2, x3])
    # P(M | x) ∝ exp(Σ_{S ⊆ M} α_S + β_S · x_{-S}): no variable's own value in its terms
    pats = [S for k in range(4) for S in itertools.combinations(range(3), k)]
    coef = {S: (rng.normal(-1.0, 0.3), rng.normal(0, 0.8, 3)) for S in pats if S}
    logit = np.zeros((n, len(pats)))
    for p, M in enumerate(pats):
        for S in pats:
            if S and set(S) <= set(M):
                a, b = coef[S]
                bb = b.copy()
                bb[list(S)] = 0                     # free of x_S
                logit[:, p] += a + X @ bb
    pr = np.exp(logit - logit.max(1, keepdims=True))
    pr /= pr.sum(1, keepdims=True)
    choice = (pr.cumsum(1) > rng.random(n)[:, None]).argmax(1)
    df = pd.DataFrame(X.astype(float), columns=V)
    for i, p in enumerate(choice):
        for j in pats[p]:
            df.iat[i, j] = np.nan
    return df, X


def test_weights_recover_the_truth():
    df, X = simulate()
    truth = X[:, 2].mean()
    for fit in ("nonparametric", "loglinear"):
        pw = pattern_weights(df, V, fit=fit)
        est = pattern_mean(df, pw, lambda d: d["X3"] == 1)
        assert abs(est - truth) < 0.01, (fit, est, truth)


def test_loglinear_fit_is_exact_for_main_effects_in_population():
    # with a huge sample the main-effects fit and the saturated fit agree closely
    df, X = simulate(n=200000, seed=1)
    a = pattern_mean(df, pattern_weights(df, V, "nonparametric"), lambda d: d["X1"] == 1)
    b = pattern_mean(df, pattern_weights(df, V, "loglinear"), lambda d: d["X1"] == 1)
    assert abs(a - b) < 0.005


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")
def test_nonparametric_weights_equal_the_engine_formula():
    from amr_identifiability.model import MissingDataModel

    df, _ = simulate(n=20000, seed=2)
    # an m-graph whose only route is the full law under no self-censoring (R_X1 -> R_X2, no colluder);
    # the engine's formula is the pattern recursion, whatever other restrictions the graph adds
    text = "X1 -> X3\nX2 -> X3\nX1 -> R_X3\nX2 -> R_X1\nX3 -> R_X1\nX3 -> R_X2\nR_X1 -> R_X2"
    m = MissingDataModel(df, text, target="X3")
    ident = m.identify()
    assert ident.method == "no self-censoring"
    plug = m.estimate().distribution[1.0]
    ipw = pattern_mean(df, pattern_weights(df, V, "nonparametric"), lambda d: d["X3"] == 1)
    assert abs(plug - ipw) < 1e-9


def test_distribution_and_bootstrap():
    df, X = simulate(n=20000, seed=3)
    out = pattern_distribution(df, V, "X2", fit="loglinear", bootstrap=30)
    lo, hi = out["intervals"][1.0]
    assert lo < out["distribution"][1.0] < hi
    assert abs(sum(out["distribution"].values()) - 1) < 1e-9


# ---------------------------------------------------------------- CCMV (Tchetgen Tchetgen, Wang & Sun 2018)

from amr_identifiability.pattern import ccmv_distribution, ccmv_estimate, ccmv_fit  # noqa: E402


def simulate_ccmv(n=80000, seed=0, interaction=0.0, dependent=True):
    """L = (X1, X2, X3) binary; patterns: complete, X3 missing, X1 missing, X1 and X2 missing.
    P(R = r | L) = Odds_r(L_(r)) / (1 + Σ_s Odds_s(L_(s))): the LDCM, i.e. CCMV."""
    rng = np.random.default_rng(seed)
    x1 = rng.integers(0, 2, n)
    x2 = (rng.random(n) < (0.3 + 0.4 * x1 if dependent else 0.5)).astype(int)
    x3 = (rng.random(n) < (0.2 + 0.3 * x1 + 0.3 * x2 if dependent else 0.4)).astype(int)
    odds = np.column_stack([
        np.exp(-1.0 + 0.8 * x1 - 0.6 * x2 + interaction * x1 * x2),   # X3 missing: depends on (X1, X2)
        np.exp(-1.2 + 0.7 * x2 + 0.9 * x3 + interaction * x2 * x3),   # X1 missing: depends on (X2, X3)
        np.exp(-1.5 + 1.0 * x3),                                      # X1, X2 missing: depends on X3
    ])
    pr = np.column_stack([np.ones(n), odds])
    pr /= pr.sum(1, keepdims=True)
    pat = (pr.cumsum(1) > rng.random(n)[:, None]).argmax(1)
    df = pd.DataFrame({"X1": x1.astype(float), "X2": x2.astype(float), "X3": x3.astype(float)})
    df.loc[pat == 1, "X3"] = np.nan
    df.loc[pat == 2, "X1"] = np.nan
    df.loc[pat == 3, ["X1", "X2"]] = np.nan
    return df, np.column_stack([x1, x2, x3])


def test_ccmv_estimators_recover_the_truth():
    df, X = simulate_ccmv()
    f = ccmv_fit(df, V, odds="logistic", cc_model="saturated")
    for est in ("ipw", "pm", "dr"):
        for j, v in enumerate(V):
            got = ccmv_estimate(f, lambda g, v=v: g[v] == 1, est)
            assert abs(got - X[:, j].mean()) < 0.012, (est, v, got, X[:, j].mean())


def test_ccmv_nonparametric_estimators_coincide():
    df, _ = simulate_ccmv(n=20000, seed=1)
    f = ccmv_fit(df, V, odds="nonparametric", cc_model="saturated")
    vals = [ccmv_estimate(f, lambda g: g["X1"] == 1, e) for e in ("ipw", "pm", "dr")]
    assert max(vals) - min(vals) < 1e-10


def test_ccmv_double_robustness():
    # nonresponse model wrong (the true odds have interactions; the fit has main effects only):
    # PM and DR stay consistent, IPW does not
    df, X = simulate_ccmv(n=200000, seed=2, interaction=2.5)
    f = ccmv_fit(df, V, odds="logistic", cc_model="saturated")
    t = X[:, 2].mean()
    e = {k: ccmv_estimate(f, lambda g: g["X3"] == 1, k) for k in ("ipw", "pm", "dr")}
    assert abs(e["dr"] - t) < 0.006 and abs(e["pm"] - t) < 0.006 and abs(e["ipw"] - t) > 2 * abs(e["dr"] - t)
    # complete-case model wrong (independence, but the variables are dependent): IPW and DR stay consistent
    df, X = simulate_ccmv(n=200000, seed=3)
    f = ccmv_fit(df, V, odds="logistic", cc_model="independence")
    t = X[:, 0].mean()
    e = {k: ccmv_estimate(f, lambda g: g["X1"] == 1, k) for k in ("ipw", "pm", "dr")}
    assert abs(e["dr"] - t) < 0.006 and abs(e["ipw"] - t) < 0.006 and abs(e["pm"] - t) > 2 * abs(e["dr"] - t)


def test_ccmv_distribution_bootstrap():
    df, X = simulate_ccmv(n=10000, seed=4)
    out = ccmv_distribution(df, V, "X2", bootstrap=30)
    lo, hi = out["intervals"][1.0]
    assert lo < out["distribution"][1.0] < hi and len(out["patterns"]) == 4
