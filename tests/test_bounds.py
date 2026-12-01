"""Sharp bounds (bounds.py) against Manski's closed forms, on data with known missingness."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("scipy")

from amr_identifiability.bounds import (BoundedOdds, Instrument, MissingAtRandom, MonotoneSelection, WorstCase, bounds,
                                        worst_case_closed_form)


def data(n=4000, seed=0, mnar=1.0):
    rng = np.random.default_rng(seed)
    s = rng.integers(0, 3, n)                       # a fully observed stratum
    z = rng.integers(0, 2, n)                       # an instrument: affects recording, not Y
    y = (rng.random(n) < 0.2 + 0.15 * s).astype(float)
    p_rec = 1 / (1 + np.exp(-(0.3 + 0.8 * z - 0.4 * s + mnar * (y - 0.5))))
    y_obs = np.where(rng.random(n) < p_rec, y, np.nan)
    w = rng.integers(0, 2, n).astype(float)
    w[rng.random(n) < 0.2] = np.nan                 # an incomplete covariate
    return pd.DataFrame({"Y": y_obs, "S": s, "Z": z, "W": w}), y


def test_worst_case_equals_closed_form():
    df, _ = data()
    b = bounds(df, "Y", 1)
    lo, hi = worst_case_closed_form(df, "Y", 1)
    assert b.status == "PARTIALLY_IDENTIFIED"
    assert abs(b.lower - lo) < 1e-9 and abs(b.upper - hi) < 1e-9
    assert abs(b.width - df["Y"].isna().mean()) < 1e-9


def test_extra_incomplete_variable_does_not_change_worst_case():
    df, _ = data()
    a, b = bounds(df, "Y", 1), bounds(df, "Y", 1, variables=["W"])
    assert abs(a.lower - b.lower) < 1e-9 and abs(a.upper - b.upper) < 1e-9


def _strata(df):
    out = []
    for s, g in df.groupby("S"):
        out.append((len(g) / len(df), g["Y"].isna().mean(), g["Y"].dropna().mean()))
    return out


def test_monotone_selection_closed_form():
    df, _ = data()
    st = _strata(df)
    b = bounds(df, "Y", 1, assumptions=[MonotoneSelection("missing_lower", within=["S"])])
    lo = sum(ps * (1 - m) * p for ps, m, p in st)
    hi = sum(ps * p for ps, m, p in st)
    assert abs(b.lower - lo) < 1e-9 and abs(b.upper - hi) < 1e-9
    b2 = bounds(df, "Y", 1, assumptions=[MonotoneSelection("missing_higher", within=["S"])])
    assert abs(b2.lower - hi) < 1e-9 and abs(b2.upper - sum(ps * ((1 - m) * p + m) for ps, m, p in st)) < 1e-9


def test_missing_at_random_is_a_point():
    df, _ = data()
    b = bounds(df, "Y", 1, assumptions=[MissingAtRandom(within=["S"])])
    assert b.status == "IDENTIFIED"
    assert abs(b.lower - sum(ps * p for ps, m, p in _strata(df))) < 1e-9


def test_bounded_odds_closed_form_and_limits():
    df, _ = data()
    st = _strata(df)
    for gamma in (1.0, 2.0, 5.0):
        b = bounds(df, "Y", 1, assumptions=[BoundedOdds(gamma, within=["S"])])
        lo = hi = 0.0
        for ps, m, p in st:
            o = p / (1 - p)
            lo += ps * ((1 - m) * p + m * (o / gamma) / (1 + o / gamma))
            hi += ps * ((1 - m) * p + m * (o * gamma) / (1 + o * gamma))
        assert abs(b.lower - lo) < 1e-9 and abs(b.upper - hi) < 1e-9
    wc = bounds(df, "Y", 1)
    wide = bounds(df, "Y", 1, assumptions=[BoundedOdds(1e6, within=["S"])])
    assert wide.lower >= wc.lower - 1e-9 and wide.upper <= wc.upper + 1e-9 and wide.width > 0.95 * wc.width


def test_instrument_equals_intersection_bounds():
    # binary Y: independence of Z gives Manski's intersection bounds [max_z L(z), min_z U(z)]
    df, _ = data()
    L, U = [], []
    for z, g in df.groupby("Z"):
        lo, hi = worst_case_closed_form(g, "Y", 1)
        L.append(lo)
        U.append(hi)
    b = bounds(df, "Y", 1, assumptions=[Instrument("Z")])
    assert abs(b.lower - max(L)) < 1e-9 and abs(b.upper - min(U)) < 1e-9


def test_bounds_contain_the_truth_and_assumptions_combine():
    df, y = data(n=20000, mnar=0.0)          # recording depends on Z and S only: all assumptions true
    truth = y.mean()
    for a in ([WorstCase()], [Instrument("Z", within=["S"])], [MonotoneSelection("missing_lower", within=["S", "Z"]),
                                                                 MonotoneSelection("missing_higher", within=["S", "Z"])]):
        b = bounds(df, "Y", 1, assumptions=a)
        assert b.lower - 0.02 <= truth <= b.upper + 0.02, (a, b, truth)


def test_contradictory_assumptions_are_reported():
    # MAR given Z fixes P(Y = 1 | z) at the recorded rate in each z; the rates differ, so Y cannot also be independent of Z
    df, _ = data(mnar=3.0)
    b = bounds(df, "Y", 1, assumptions=[MissingAtRandom(within=["Z"]), Instrument("Z")])
    assert b.status == "REFUTED" and b.lower is None


def test_conditional_target_and_bootstrap():
    df, _ = data()
    b = bounds(df, "Y", 1, given={"S": 2}, bootstrap=40)
    lo, hi = worst_case_closed_form(df[df["S"] == 2], "Y", 1)
    assert abs(b.lower - lo) < 1e-9 and abs(b.upper - hi) < 1e-9
    assert b.intervals["lower"][0] <= b.lower <= b.intervals["lower"][1]
    with pytest.raises(ValueError):
        bounds(df, "Y", 1, given={"W": 1})
    with pytest.raises(ValueError):
        bounds(df, "Y", 1, assumptions=[MonotoneSelection(within=["W"])])


# ---------------------------------------------------------------- bilinear (Independence)

from amr_identifiability.bounds import Independence  # noqa: E402


def test_independence_with_a_complete_variable_matches_the_linear_programme():
    # Y independent of a fully observed Z is linear: branch and bound must give the LP's answer
    df, _ = data(n=3000)
    lin = bounds(df, "Y", 1, assumptions=[Instrument("Z")])
    bil = bounds(df, "Y", 1, assumptions=[Independence("Y", "Z")])
    assert abs(lin.lower - bil.lower) < 1e-6 and abs(lin.upper - bil.upper) < 1e-6


def two_incomplete(n=3000, seed=4):
    rng = np.random.default_rng(seed)
    x = rng.integers(0, 2, n)
    y = (rng.random(n) < 0.4).astype(float)            # Y independent of X
    xo = np.where(rng.random(n) < 0.25 + 0.3 * y, np.nan, x.astype(float))
    yo = np.where(rng.random(n) < 0.2 + 0.3 * x, np.nan, y)
    return pd.DataFrame({"X": xo, "Y": yo}), x, y


def test_independence_between_incomplete_variables():
    df, x, y = two_incomplete()
    wc = bounds(df, "Y", 1)
    b = bounds(df, "Y", 1, assumptions=[Independence("X", "Y")])
    assert b.status == "PARTIALLY_IDENTIFIED" and b.inner is not None
    assert b.lower <= b.inner[0] + 1e-9 and b.inner[1] <= b.upper + 1e-9          # certified contains attained
    assert b.upper - b.lower <= wc.upper - wc.lower + 1e-9                         # no wider than worst case
    assert b.inner[0] - b.lower < 1e-3 and b.upper - b.inner[1] < 1e-3             # gap closed
    assert b.lower - 0.02 <= y.mean() <= b.upper + 0.02


def test_certified_bounds_hold_against_random_feasible_points():
    """Multi-start local search for feasible full laws never beats the certified bounds."""
    from scipy.optimize import minimize

    from amr_identifiability.bounds import _Problem, _bilinear, _constraints

    df, _, _ = two_incomplete(n=800, seed=5)
    a = [Independence("X", "Y")]
    b = bounds(df, "Y", 1, assumptions=a)
    prob = _Problem(df, ["Y", "X"])
    bil = _bilinear(prob, a)
    A = np.array([np.bincount(cols, minlength=len(prob.completions)).astype(float) for _, _, cols in prob.cells])
    rhs = np.array([sh for _, sh, _ in prob.cells])
    c, k = prob.mass(lambda f, m: f[0] == 1)
    res = lambda q: [sum(sg * (L1[0] @ q + L1[1]) * (L2[0] @ q + L2[1]) for sg, L1, L2 in eq) for eq in bil]  # noqa: E731
    rng = np.random.default_rng(0)
    for sense in (1, -1):
        for _ in range(25):
            q0 = rng.random(len(prob.completions))
            r = minimize(lambda q: sense * (c @ q), q0, method="SLSQP", bounds=[(0, None)] * len(q0),
                         constraints=[{"type": "eq", "fun": lambda q: A @ q - rhs}, {"type": "eq", "fun": res}])
            if r.success and max(abs(np.array(res(r.x)))) < 1e-8:
                v = c @ r.x + k
                assert b.lower - 1e-7 <= v <= b.upper + 1e-7


def test_incomplete_instrument_lies_between_worst_case_and_complete_instrument():
    df, y = data(n=3000)
    rng = np.random.default_rng(1)
    df2 = df.copy()
    df2.loc[rng.random(len(df)) < 0.05, "Z"] = np.nan
    wc = bounds(df2, "Y", 1)
    full = bounds(df, "Y", 1, assumptions=[Instrument("Z")])
    b = bounds(df2, "Y", 1, assumptions=[Independence("Y", "Z")])
    assert wc.lower < b.lower < full.lower and full.upper < b.upper < wc.upper
    assert abs(b.inner[0] - b.lower) < 1e-6 and abs(b.inner[1] - b.upper) < 1e-6
    assert b.lower <= y.mean() <= b.upper


def test_certified_bounds_are_returned_when_no_feasible_point_is_found():
    """Regression: with several bilinear independences the branch and bound may find no feasible
    full law within its node limit. That is not a refutation: the outer bounds stay certified and
    must be returned (they contain the truth here), not "REFUTED"."""
    import itertools

    rng = np.random.default_rng(0)
    n = 600
    w = rng.integers(0, 2, n)
    x = (rng.random(n) < 0.3 + 0.4 * w).astype(int)
    y = (rng.random(n) < 0.2 + 0.25 * w + 0.35 * x).astype(int)
    full = pd.DataFrame({"W": w, "X": x, "Y": y}).astype(float)
    p_y, p_x = np.where(x == 1, 0.7, 0.2), np.where(w == 1, 0.45, 0.15)
    rows, wts = [], []
    for mx, my in itertools.product((0, 1), (0, 1)):        # the population observed law, exactly
        d = full.copy()
        if mx:
            d["X"] = np.nan
        if my:
            d["Y"] = np.nan
        d["M_X"], d["M_Y"] = mx, my
        rows.append(d)
        wts.append((p_x if mx else 1 - p_x) * (p_y if my else 1 - p_y))
    pop, wt = pd.concat(rows, ignore_index=True), np.concatenate(wts)
    # W -> X, W -> Y, X -> Y, W -> R_X, X -> R_Y: every local independence that involves an indicator
    cons = [Independence("Y", "M_Y", ("W", "X")), Independence("M_X", "M_Y", ("W",)), Independence("M_X", "X", ("W",)),
            Independence("M_X", "Y", ("W",)), Independence("M_Y", "W", ("X",))]
    b = bounds(pop, "Y", 1.0, assumptions=cons, variables=["W", "X", "M_X", "M_Y"], weights=wt)
    assert b.status != "REFUTED"
    assert b.lower - 1e-6 <= y.mean() <= b.upper + 1e-6
