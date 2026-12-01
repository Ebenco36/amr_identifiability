"""The cefepime teaching scenarios (amr/teaching.py): every claim the notebooks make, checked."""

import shutil

import numpy as np
import pytest

from amr_identifiability import teaching as T

needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")
S = T.SCENARIOS


def test_exact_truth_matches_large_samples():
    for key in ("mcar", "u_confounded", "complex"):
        _, full = T.simulate(S[key], 400_000, seed=3)
        assert abs(full["B"].mean() - T.exact(S[key])) < 0.003


def test_the_observed_data_hide_what_a_laboratory_would_not_see():
    obs, full = T.simulate(S["u_confounded"], 10_000, seed=1)
    assert "U" not in obs and "R_B" not in obs
    assert obs["B"].isna().sum() == full["R_B"].sum() and (obs["B"].dropna() == full.loc[full.R_B == 0, "B"]).all()


@needs_node
@pytest.mark.parametrize("key, route", [("mcar", "Corollary 2(a)"), ("mar_a", "Theorem 1"), ("sequential", "Theorem 1"),
                                        ("rfact", "R-factorisation"), ("intervention", "intervention"), ("complex", "fixing schedule")])
def test_each_method_recovers_the_truth(key, route):
    from amr_identifiability.model import MissingDataModel

    obs, _ = T.simulate(S[key], 200_000, seed=1)
    m = MissingDataModel(obs, graph=S[key].graph(), target="B")
    ident = m.identify()
    assert ident.method == route
    est = m.estimate(bootstrap=60, seed=1)
    lo, hi = est.intervals[1.0]
    assert lo - 0.002 <= T.exact(S[key]) <= hi + 0.002
    if key != "mcar" and key != "intervention" and key != "complex":
        assert abs(T.naive(obs) - T.exact(S[key])) > 0.1           # the recorded-only answer is far off


@needs_node
def test_unrecoverable_cases_carry_a_counterexample():
    from amr_identifiability.model import MissingDataModel

    obs, _ = T.simulate(S["u_confounded"], 50_000, seed=1)
    m = MissingDataModel(obs, graph=S["u_confounded"].graph(), target="B")
    ident = m.identify()
    assert ident.status.value == "NON_IDENTIFIED" and ident.generic is None        # no shadow
    w = m.counterexample(seed=0)
    assert w.found and w.observed_gap < 1e-8 and w.target_gap > 0.05


@needs_node
def test_shadow_variables_recover_self_masking():
    from amr_identifiability.model import MissingDataModel

    obs, _ = T.simulate(S["self_masking"], 200_000, seed=1)
    m = MissingDataModel(obs, graph=S["self_masking"].graph(), target="B")
    assert set(m.identify().generic["shadow"]) == {"A", "C"}
    assert abs(m.estimate(method="shadow").distribution[1.0] - T.exact(S["self_masking"])) < 0.005


@needs_node
@pytest.mark.parametrize("key, treatment", [("effect_a", "A"), ("effect_b", "B")])
def test_causal_effects_match_the_exact_intervention(key, treatment):
    from amr_identifiability.model import MissingDataModel

    obs, _ = T.simulate(S[key], 200_000, seed=1)
    m = MissingDataModel(obs, graph=S[key].graph(), target="C")
    eff = m.effect([treatment], ["C"])
    assert eff["recoverable"] is True
    for x in (0, 1):
        val, (lo, hi) = T.evaluate_formula(m, eff["expr"], {treatment: x, "C": 1}, bootstrap=60, seed=x)
        assert lo - 0.002 <= T.exact(S[key], "C", do={treatment: x}) <= hi + 0.002


@needs_node
def test_direct_causal_query_survives_self_masking_of_the_treatment():
    from amr_identifiability import engine

    g = T.add_arrows(S["effect_b"], [("B", "R_B")])
    assert engine.recover(g, ["B"], time_limit=30)["recoverable"] is False
    assert engine.effect(g, ["B"], ["C"])["recoverable"] is True


def test_double_sampling_is_unbiased():
    from amr_identifiability.model import MissingDataModel

    obs, full = T.simulate(S["u_confounded"], 100_000, seed=1)
    plan = MissingDataModel(obs, graph=S["u_confounded"].graph(), target="B").validation_plan(["A"], budget=2000)
    draws = [T.validation_estimate(obs, full, "B", ["A"], plan.allocation, seed=k) for k in range(40)]
    assert abs(np.mean(draws) - full["B"].mean()) < 3 * np.std(draws) / np.sqrt(len(draws)) + 0.002
    assert np.isnan(T.validation_estimate(obs, full, "B", ["A"], {(0.0,): 10}, seed=0))    # a stratum left unsampled


def test_tilt_curve_starts_at_the_estimate_and_widens():
    obs, _ = T.simulate(S["mar_a"], 50_000, seed=1)
    c = T.tilt_curve(obs, 0.17, gammas=(1, 2, 5))
    assert c.iloc[0].lower == pytest.approx(0.17) == c.iloc[0].upper
    assert (c.lower.diff().dropna() < 0).all() and (c.upper.diff().dropna() > 0).all()


def test_dsep_table_handles_interventions():
    t = T.dsep_table(S["intervention"].graph(), [("B", "R_B", ["R_C"], "plain"), ("B", "R_B", ["R_C"], "after do", ["R_A"])])
    assert list(t["implied by the graph"]) == [False, True]


def test_the_notebook_generator_builds_without_running(tmp_path, monkeypatch):
    import importlib.util

    spec = importlib.util.spec_from_file_location("build", T.__file__.replace("src/amr_identifiability/teaching.py",
                                                                                "docs/examples/build_cefepime_notebooks.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "OUT", tmp_path)
    assert mod.main(["--no-run"]) == 0
    names = sorted(p.name for p in tmp_path.glob("*.ipynb"))
    assert len(names) == 13 and names[0] == "00_overview.ipynb" and names[-1] == "12_measurement_design.ipynb"
