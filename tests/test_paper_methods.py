"""Methods taken from the papers, each checked against the paper's own example or an exact truth:
Mohan & Pearl (2014) Theorem 3 (Table 2) and Lemma 1 (Example 10); Manski's mean and quantile
bounds; the odds-ratio parameterisation of the full law (Nabi, Bhattacharya & Shpitser 2020)."""

import shutil

import numpy as np
import pandas as pd
import pytest

from amr_identifiability.adapters import as_mgraph
from amr_identifiability.bounds import mean_bounds, quantile_bounds
from amr_identifiability.pattern import missingness_law, missingness_odds_ratios, pattern_weights
from amr_identifiability.simulate import RandomModel
from amr_identifiability.testability import binary_independence_check, binary_independence_from_table

# Mohan & Pearl (2014), Table 2: (R_y, X, Y*) -> numerator of the probability
P1 = {(0, 0, 0): 8, (0, 0, 1): 6, (0, 1, 0): 4, (0, 1, 1): 3, (1, 0, None): 20, (1, 1, None): 40}
P2 = {(0, 0, 0): 13, (0, 0, 1): 11, (0, 1, 0): 7, (0, 1, 1): 5, (1, 0, None): 3, (1, 1, None): 2}
P3 = {(0, 0, 0): 100, (0, 0, 1): 5, (0, 1, 0): 7, (0, 1, 1): 3, (1, 0, None): 5, (1, 1, None): 5}


def test_theorem_3_on_table_2():
    # "X ⊥⊥ Y can possibly hold in P1 and P2 because both satisfy condition 3. P3 does not satisfy
    # any of the conditions from 2 to 5" (Example 7)
    for t in (P1, P2):
        c = binary_independence_from_table(t)
        assert c.feasible and c.conditions["(3) bottom side, b = 0"][3]
    c3 = binary_independence_from_table(P3)
    assert not c3.feasible and not any(v[3] for v in c3.conditions.values())


def test_theorem_3_never_refutes_a_law_in_which_the_independence_holds():
    # exact recorded laws in which X ⊥⊥ Y holds, with any missingness of Y (even Y -> R_Y and
    # X -> R_Y): the check must always find them feasible
    r = np.random.default_rng(0)
    for _ in range(500):
        px, py = r.uniform(0.05, 0.95, 2)
        m = r.uniform(0, 0.95, (2, 2))               # P(Y missing | X = i, Y = j)
        rows, w = [], []
        for xi in (0, 1):
            for yj in (0, 1):
                pj = (px if xi else 1 - px) * (py if yj else 1 - py)
                rows += [{"X": xi, "Y": float(yj)}, {"X": xi, "Y": np.nan}]
                w += [pj * (1 - m[xi, yj]), pj * m[xi, yj]]
        assert binary_independence_check(pd.DataFrame(rows), "X", "Y", weights=np.array(w)).feasible


def _sample_fig1(edge: bool, n: int, seed: int):
    # Mohan & Pearl (2014), Figure 1: Z -> X, Z -> Y, X -> R_Z, Y -> R_Z, R_X free; Y fully observed
    r = np.random.default_rng(seed)
    z = (r.random(n) < 0.5).astype(int)
    x = (r.random(n) < 0.2 + 0.6 * z).astype(int)
    y = (r.random(n) < 0.3 + 0.4 * z).astype(int)
    rz = r.random(n) < 0.1 + 0.3 * x + 0.3 * y
    rx = r.random(n) < (np.where(x == 1, 0.6, 0.1) if edge else 0.3)
    return pd.DataFrame({"Z": np.where(rz, np.nan, z), "X": np.where(rx, np.nan, x), "Y": y.astype(float)})


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")
def test_lemma_1_detects_the_edge():
    from amr_identifiability.model import MissingDataModel

    G = "dag { Z -> X; Z -> Y; X -> R_Z; Y -> R_Z; R_X }"
    with_edge = MissingDataModel(_sample_fig1(True, 8000, 1), graph=G, target="X").test_self_masking_edge("X", "Z")
    assert with_edge["applies"] and with_edge["dependent"], with_edge
    assert "Z ⊥⊥ R_X | Y, R_Z = 0" == with_edge["statement"]
    rejections = sum(MissingDataModel(_sample_fig1(False, 4000, s), graph=G, target="X").test_self_masking_edge(
        "X", "Z", permutations=199)["dependent"] for s in range(20))
    assert rejections <= 3                                     # about 5% false alarms
    # a precondition that fails is reported, not silently ignored
    bad = MissingDataModel(_sample_fig1(True, 2000, 2), graph="dag { Z -> X; Z -> R_X; Z -> Y; X -> R_Z; Y -> R_Z }", target="X")
    assert not bad.test_self_masking_edge("X", "Z")["applies"]


def test_manski_quantile_and_mean_bounds_match_brute_force():
    r = np.random.default_rng(0)
    y = r.normal(size=3000)
    yy = np.where(r.random(3000) < 0.2, np.nan, y)
    d = pd.DataFrame({"Y": yy})
    for q in (0.1, 0.25, 0.5, 0.75, 0.9):
        lo, hi = quantile_bounds(d, "Y", q, support=(-1e9, 1e9))   # q <= P(missing): an end of the support
        fl, fh = np.where(np.isfinite(yy), yy, -1e9), np.where(np.isfinite(yy), yy, 1e9)
        k = int(np.ceil(q * len(yy))) - 1
        assert lo == pytest.approx(np.sort(fl)[k]) and hi == pytest.approx(np.sort(fh)[k])
        assert lo <= np.quantile(y, q) <= hi
    lo, hi = mean_bounds(d, "Y", (-5, 5))
    assert lo <= y.mean() <= hi
    with pytest.raises(ValueError):
        mean_bounds(d, "Y", (0, 1))                           # recorded values outside the support


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_odds_ratio_parameterisation_reproduces_the_true_missingness_law(seed):
    g = as_mgraph("dag { X1 -> X2; X1 -> R_X2; X2 -> R_X1; X2 -> X3; X1 -> R_X3; X3 -> R_X1 }")   # no self-censoring
    m = RandomModel(g, seed=seed)
    obs = m.observed()
    rows, w = [], []
    for idx in np.ndindex(*obs.probs.shape):
        p = obs.probs[idx]
        if p <= 0:
            continue
        d = dict(zip(obs.columns, idx))
        rows.append({v: (np.nan if d["R_" + v] == 1 else d[v + "_star"]) for v in ("X1", "X2", "X3")})
        w.append(p)
    pw = pattern_weights(pd.DataFrame(rows), ["X1", "X2", "X3"], weights=np.array(w))
    law = missingness_law(pw)
    truth = m.truth(["R_X1", "R_X2", "R_X3"], ["X1", "X2", "X3"])
    for (r1, r2, r3, x1, x2, x3), p in truth.items():
        pat = ", ".join(v for v, r in (("X1", r1), ("X2", r2), ("X3", r3)) if r) or "none"
        est = law[(law.X1 == x1) & (law.X2 == x2) & (law.X3 == x3) & (law.missing == pat)].probability.iloc[0]
        assert est == pytest.approx(p, abs=1e-9)
    kinds = set(missingness_odds_ratios(pw)["kind"])
    assert {"odds of missing", "odds ratio", "3-way ratio of odds ratios"} <= kinds


def test_quantile_upper_bound_when_exactly_one_minus_q_is_missing():
    # 150 of 600 missing, q = 0.75 = 1 - p: filling the missing values with the top of the support
    # still leaves 450 recorded values at or below the largest recorded one, so that is the quantile
    y = np.linspace(-1, 1, 600)
    y[:150] = np.nan
    lo, hi = quantile_bounds(pd.DataFrame({"Y": y}), "Y", 0.75, support=(-4, 4))
    filled = np.sort(np.where(np.isnan(y), 4, y))
    assert hi == pytest.approx(filled[int(np.ceil(0.75 * 600)) - 1]) == pytest.approx(np.nanmax(y))
    assert lo == pytest.approx(np.sort(np.where(np.isnan(y), -4, y))[449])
