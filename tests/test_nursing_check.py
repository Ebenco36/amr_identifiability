"""Does nursing-facility history matter where it is recorded? (amr/nursing_check.py)"""

import numpy as np
import pandas as pd
import pytest

from amr_identifiability.amr import meropenem_estimation as E
from amr_identifiability.amr import nursing_check as NC
from amr_identifiability.amr.family import MEROPENEM
from amr_identifiability.amr.synthetic import Scenario, simulate


def test_mantel_haenszel_matches_statsmodels():
    sm = pytest.importorskip("statsmodels.stats.contingency_tables")
    rng = np.random.default_rng(0)
    n = 6000
    s = rng.integers(0, 4, n)
    x = (rng.random(n) < 0.2 + 0.1 * s).astype(int)
    y = (rng.random(n) < 1 / (1 + np.exp(-(-1 + 0.7 * x + 0.3 * s)))).astype(int)
    rows = pd.DataFrame({"x": x, "y": y, "s": s})
    r = NC.mantel_haenszel(rows, "x", "y", ["s"])
    tables = [np.array([[((x == 1) & (y == 1) & (s == k)).sum(), ((x == 1) & (y == 0) & (s == k)).sum()],
                        [((x == 0) & (y == 1) & (s == k)).sum(), ((x == 0) & (y == 0) & (s == k)).sum()]]) for k in range(4)]
    st = sm.StratifiedTable(tables)
    assert r["odds_ratio"] == pytest.approx(st.oddsratio_pooled, rel=1e-10)
    lo, hi = st.oddsratio_pooled_confint()
    assert (r["ci_low"], r["ci_high"]) == (pytest.approx(lo, rel=1e-6), pytest.approx(hi, rel=1e-6))
    assert r["p"] == pytest.approx(st.test_null_odds(correction=False).pvalue, rel=1e-8)


def test_small_cells_are_withheld():
    rows = pd.DataFrame({"x": [1] * 5 + [0] * 500, "y": [1, 0, 1, 0, 1] + [0, 1] * 250, "s": 0})
    r = NC.mantel_haenszel(rows, "x", "y", ["s"])
    assert r["withheld"] and r["odds_ratio"] is None


@pytest.fixture(scope="module")
def frames():
    """N acting on reporting (log-odds 1.5) and absent."""
    out = {}
    for effect in (0.0, 1.5):
        table, _ = simulate(Scenario(prevalence=0.05, nursing_on_reporting=effect), seed=3)
        out[effect] = (table, E.prepare(table))
    return out


def test_reporting_link_is_found_when_n_drives_reporting(frames):
    sel = lambda f: next(r for r in NC.associations(f, MEROPENEM) if r["period"] == "selective" and r["link"] == "reporting")  # noqa: E731
    strong, none = sel(frames[1.5][1]), sel(frames[0.0][1])
    assert strong["odds_ratio"] > 2 and strong["p"] < 0.01
    assert none["withheld"] or none["ci_low"] < 1 < none["ci_high"] or none["p"] > 0.001


def test_leaving_n_out_changes_the_estimate_only_through_n(frames):
    f = frames[0.0][1]
    r1 = E.estimate_site(f, "stanford", "M1", period="selective")
    r0 = E.estimate_site(f, "stanford", "M1", period="selective", omit=("N",))
    assert r1.status == r0.status == "point estimate" and r0.theta != r1.theta
    assert abs(r0.theta - r1.theta) / r1.theta < 0.1            # N acts on nothing here: a small change
    rows = NC.shift(f, MEROPENEM)
    assert {r["period"] for r in rows} == {"routine", "selective", "all"}
    assert all(r["relative_change"] is None or r["within_ci"] in (True, False) for r in rows)


def test_stress_test_reweights_only_stanford(frames):
    f = frames[1.5][1]
    out = NC.stress(f, MEROPENEM, {"ECUH's share (7%)": 0.07})
    assert {r["scenario"] for r in out} == {"ECUH's share (7%)"} and len(out) == 3


def test_report(tmp_path, frames):
    table, _ = frames[1.5]
    assoc, shifts, shares, stressed = NC.check([(MEROPENEM, table)])
    text = NC.write_report(assoc, shifts, shares, stressed, tmp_path).read_text()
    assert ("Stress test" in text) == (len(stressed) > 0)
    assert "## Summary" in text and "Stanford's laboratory is not ECUH's or UTSW's" in text
    assert set(shares["site"]) == {"stanford", "ecuh", "utsw"}
