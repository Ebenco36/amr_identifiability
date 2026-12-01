"""The meropenem pipeline on simulated data with a known truth (amr.synthetic). Fast checks; the full
Monte Carlo validation is scripts/validate_meropenem_pipeline.py."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from amr_identifiability.amr import meropenem as M
from amr_identifiability.amr import meropenem_estimation as E
from amr_identifiability.amr.synthetic import DEFAULT_SITES, Scenario, Site, simulate

SMALL = {s: Site(6000, v.first_year, v.routine_start, v.last_year) for s, v in DEFAULT_SITES.items()}


@pytest.fixture(scope="module")
def data():
    return simulate(Scenario(prevalence=0.02, sites=SMALL), seed=3)


def _validator():
    spec = importlib.util.spec_from_file_location("validate", Path(__file__).resolve().parents[1] / "scripts/validate_meropenem_pipeline.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_simulated_table_has_the_real_format_and_passes_the_contract(data):
    table, _ = data
    assert list(table.columns[:len(E.COLUMNS)]) == E.COLUMNS or set(E.COLUMNS) <= set(table.columns)
    E.validate_contract(table)
    assert table.loc[table.hospital != "stanford", "prior_nursing_365d"].isna().all()


def test_coding_matches_the_hidden_values():
    problems, _ = _validator().check_coding(Scenario(prevalence=0.02, sites=SMALL))
    assert not problems


def test_periods_and_bounds(data):
    table, truth = data
    f = E.prepare(table)
    for s in M.SITES:
        rows = f[f.hospital == s]
        assert E.routine_start(rows) == SMALL[s].routine_start
        for period in ("routine", "selective", "all"):
            b = E.worst_case(rows[E._period_mask(rows, SMALL[s].routine_start, period)])
            assert b["low"] <= truth.prevalence(s, period, "sample") <= b["high"]


def test_the_calibrated_prevalence_is_the_requested_one():
    _, truth = simulate(Scenario(prevalence=0.005, sites=SMALL, year_trend=0.0), seed=1)
    assert truth.prevalence("stanford", "all") == pytest.approx(0.005, rel=0.1)


def test_whole_population_interval_contains_the_supported_interval(data):
    f = E.prepare(data[0])
    r = E.estimate_site(f, "stanford", "M1", period="all")
    assert r.status == "point estimate" and r.outside_support > 0
    assert r.whole_population_low <= r.ci_low <= r.theta <= r.ci_high <= r.whole_population_high
    assert r.whole_population_low == pytest.approx((1 - r.outside_support) * r.ci_low)


def test_primary_refuses_where_n_is_unmeasured(data):
    f = E.prepare(data[0])
    for s in ("ecuh", "utsw"):
        assert E.estimate_site(f, s, "M1").status == "bounds only"
        assert E.estimate_site(f, s, "M1", "restricted").status == "point estimate"


def test_estimate_is_close_to_the_supported_truth(data):
    table, truth = data
    v = _validator()
    f = E.prepare(table)
    risk = pd.Series(truth.hidden.set_index("encounter_id").loc[table["encounter_id"], "target_risk"].to_numpy(), index=table.index)
    starts = {s: SMALL[s].routine_start for s in M.SITES}
    r = E.estimate_site(f, "stanford", "M1", period="routine", routine_starts=starts)
    target = v.supported_truth(f, risk, "stanford", "M1", "routine", starts)
    assert r.ci_low <= target <= r.ci_high


@pytest.mark.parametrize("family", ["1 upstream (ertapenem <- cefepime)", "6 upstream (imipenem <- ceftriaxone, cefazolin, cefepime, ceftazidime, ertapenem, piperacillin/tazobactam)"])
def test_other_downstream_drugs_are_close_to_the_supported_truth(family):
    v = _validator()
    sc = Scenario(prevalence=0.15, sites=SMALL, family=v.FAMILIES[family])
    table, truth = simulate(sc, seed=4)
    f = E.prepare(table, family=sc.family)
    risk = pd.Series(truth.hidden.set_index("encounter_id").loc[table["encounter_id"], "target_risk"].to_numpy(), index=table.index)
    starts = {s: SMALL[s].routine_start for s in M.SITES}
    for site, spec in (("stanford", "primary"), ("ecuh", "restricted")):
        r = E.estimate_site(f, site, "M1", spec, period="routine", routine_starts=starts, family=sc.family)
        assert r.status == "point estimate"
        assert r.ci_low <= v.supported_truth(f, risk, site, "M1", "routine", starts, sc.family) <= r.ci_high


def test_disclosure_on_a_rare_outcome():
    failures, cells, small = _validator().check_disclosure(Scenario(prevalence=0.0004, sites=SMALL), seeds=[1, 2])
    assert not failures and small > 0


def test_same_input_same_output_and_renamed_columns():
    diffs, renamed, n = _validator().check_stability(Scenario(prevalence=0.02, sites=SMALL))
    assert n > 0 and not diffs and not renamed


def test_simulation_is_reproducible():
    a, _ = simulate(Scenario(prevalence=0.01, sites=SMALL), seed=5)
    b, _ = simulate(Scenario(prevalence=0.01, sites=SMALL), seed=5)
    pd.testing.assert_frame_equal(a, b)
    assert not np.array_equal(a["meropenem"].fillna("x").to_numpy(), simulate(Scenario(prevalence=0.01, sites=SMALL), seed=6)[0]["meropenem"].fillna("x").to_numpy())
