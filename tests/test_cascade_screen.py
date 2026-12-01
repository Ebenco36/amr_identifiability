"""The all-pairs cascade screen: equal to statsmodels' per-pair Mantel-Haenszel computation, finds a
planted cascade, and keeps its false-alarm rate under the null."""

import numpy as np
import pandas as pd
import pytest

from amr_identifiability.amr.cascade_screen import SiteStates, _bh, screen

sm = pytest.importorskip("statsmodels.stats.contingency_tables")


def synthetic(n=6000, k=5, seed=0, cascade=(3, 0)):
    r = np.random.default_rng(seed)
    ctx = pd.DataFrame({"T": r.choice([2018, 2019, 2020], n), "S": r.choice(["Urine", "Blood"], n),
                        "G": r.choice(["a", "b"], n), "A": r.integers(0, 2, n), "H": r.integers(0, 2, n)})
    elig = r.random((n, k)) < 0.9
    base = 0.3 + 0.1 * (ctx["T"].to_numpy() == 2020)[:, None] + 0.1 * (ctx["S"].to_numpy() == "Blood")[:, None]
    rep = (r.random((n, k)) < base) & elig
    res = rep & (r.random((n, k)) < 0.25)
    if cascade:
        d, u = cascade                     # D reported far more often when U is resistant
        boost = res[:, u] & elig[:, d]
        rep[:, d] |= boost & (r.random(n) < 0.6)
        res[:, d] &= rep[:, d]
    names = [f"drug{i}" for i in range(k)]
    return SiteStates("x", names, elig, rep, rep.copy(), res, ctx)


def per_pair(st, i, j, link):
    s_id = pd.factorize(pd.MultiIndex.from_frame(st.context.astype(str)))[0]
    tables = []
    for s in np.unique(s_id):
        rows = s_id == s
        if link == "reporting":
            keep = rows & st.eligible[:, i] & st.eligible[:, j]
            u = st.reported[keep, j]
        else:
            keep = rows & st.eligible[:, i] & st.known[:, j]
            u = st.resistant[keep, j]
        dd = st.reported[keep, i]
        t = np.array([[np.sum(dd & u), np.sum(dd & ~u)], [np.sum(~dd & u), np.sum(~dd & ~u)]], dtype=float)
        if t.sum() > 1:
            tables.append(t)
    return sm.StratifiedTable(tables)


@pytest.mark.parametrize("link", ["reporting", "result"])
def test_equals_statsmodels_per_pair(link):
    st = synthetic()
    res = screen(st, small_cell=1).set_index(["link", "downstream", "upstream"])
    for i, j in [(3, 0), (0, 3), (1, 2), (4, 1)]:
        ref = per_pair(st, i, j, link)
        row = res.loc[(link, st.drugs[i], st.drugs[j])]
        assert row["odds_ratio"] == pytest.approx(ref.oddsratio_pooled, rel=1e-9)
        lo, hi = ref.oddsratio_pooled_confint()
        assert (row["ci_low"], row["ci_high"]) == (pytest.approx(lo, rel=1e-9), pytest.approx(hi, rel=1e-9))
        assert row["p"] == pytest.approx(ref.test_null_odds(correction=False).pvalue, rel=1e-6)


def test_finds_the_planted_cascade_and_little_else():
    res = screen(synthetic(seed=1), small_cell=1)
    r = res[res.link == "result"].set_index(["downstream", "upstream"])
    assert r.loc[("drug3", "drug0"), "q"] < 1e-6 and r.loc[("drug3", "drug0"), "odds_ratio"] > 3
    others = r.drop(index=("drug3", "drug0"))
    assert (others["q"] < 0.05).sum() <= 1


def test_null_false_alarm_rate():
    hits = tests = 0
    for seed in range(10):
        res = screen(synthetic(seed=100 + seed, cascade=None), small_cell=1)
        p = res["p"].dropna()
        hits += (p < 0.05).sum(); tests += len(p)
    assert hits / tests < 0.08


def test_small_cells_are_withheld_and_bh():
    st = synthetic(n=300)
    res = screen(st, small_cell=11)
    w = res[res["withheld"]]
    assert w["odds_ratio"].isna().all() and w["p"].isna().all()
    q = _bh(np.array([0.01, 0.04, 0.03, np.nan, 0.5]))
    assert np.allclose(q[[0, 1, 2, 4]], [0.04, 0.16 / 3, 0.16 / 3, 0.5]) and np.isnan(q[3])
