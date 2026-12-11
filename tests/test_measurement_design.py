"""Measurement design for the cascade models (amr/measurement_design.py)."""

import shutil

import pytest

from amr_identifiability.amr import meropenem as M
from amr_identifiability.amr import measurement_design as D
from amr_identifiability.amr.family import MEROPENEM, Family
from mgraph_explorer.design.measurement import apply


def names(site, revision="drafted", family=MEROPENEM):
    return [s.name for s in D.strategies(site, revision, family)]


def test_strategies_follow_the_graph():
    assert names("ecuh")[:2] == ["N for every episode", "N where recorded, gaps kept"]
    assert "N for every episode" not in names("stanford")                  # N is measured there
    assert "upstream results do not drive each other's reporting" in names("stanford", "full")
    assert "upstream results do not drive each other's reporting" not in names("stanford", "drafted")


def rows(**kw):
    return {(r.site, r.revision, r.model): r for r in D.design(**kw)}


def test_ecuh_and_utsw_plans_as_drafted():
    r = rows(revisions=["drafted"])
    for site in M.N_UNMEASURED_AT:
        m1 = r[(site, "drafted", "M1")]
        assert m1.status_quo is False
        assert [p for p, _ in m1.plans] == [("N not used in target testing",), ("N where recorded, gaps kept",), ("N for every episode",)]
        m4 = r[(site, "drafted", "M4")]
        assert ("N not used in target testing", "N not used in upstream testing") in [p for p, _ in m4.plans]
        assert ("N not used in target testing",) not in [p for p, _ in m4.plans]      # the shared workflow needs both
        for model in ("M2", "M3"):
            assert r[(site, "drafted", model)].plans == []                              # not removable by these strategies
    assert all(r[("stanford", "drafted", m)].status_quo for m in ("M_base", "M0", "M1", "M4"))


def test_the_statement_plan_is_the_restricted_model():
    for site in M.N_UNMEASURED_AT:
        for model in M.MODELS:
            st = next(s for s in D.strategies(site) if s.name == "N not used in target testing")
            g = apply(M.build(model, site=site), [st])
            via_design = M.gated_check(g, model, M.adjustment(model), "history").recovered
            assert via_design == M.gated_recovery(model, site=site, remove=M.RESTRICTION, history=M.adjustment(model),
                                                  covariate_weights="history").recovered


def test_n_for_every_episode_gives_stanford_s_verdicts():
    for model in M.MODELS:
        st = next(s for s in D.strategies("ecuh") if s.name == "N for every episode")
        g = apply(M.build(model, site="ecuh"), [st])
        assert M.gated_check(g, model, M.adjustment(model), "history").recovered == \
            M.gated_recovery(model, site="stanford", history=M.adjustment(model), covariate_weights="history").recovered


def test_partly_recorded_n_becomes_a_partial_covariate():
    st = next(s for s in D.strategies("utsw") if s.name == "N where recorded, gaps kept")
    g = apply(M.build("M1", site="utsw"), [st])
    assert "N" in M.graph_partial_covariates(g) and "N" not in g.latent
    r = M.gated_check(g, "M1", "triggers", "history")
    assert r.recovered and "N*" in r.formula and "R_N = 0" in r.formula


def test_costs_reorder_the_plans():
    r = D.design(sites=["ecuh"], revisions=["drafted"], models=["M1"], costs={"N where recorded, gaps kept": 0.1})[0]
    assert r.plans[0][0] == ("N where recorded, gaps kept",)


def test_plans_do_not_depend_on_the_drugs():
    one = Family("ertapenem", ("cefepime",))
    a = {(k[0], k[2]): [p for p, _ in v.plans] for k, v in rows(revisions=["drafted"]).items()}
    b = {(k[0], k[2]): [p for p, _ in v.plans] for k, v in rows(revisions=["drafted"], family=one).items()}
    assert a == b


def test_command_writes_the_report(tmp_path):
    from amr_identifiability.cli import main

    assert main(["measurement-design", "--revision", "drafted", "--out", str(tmp_path), "--input", str(tmp_path / "none.csv"),
                 "--config", "none"]) == 0
    text = (tmp_path / "design.md").read_text()
    assert "N not used in target testing (cost 0.5)" in text and (tmp_path / "design.csv").exists()
    with pytest.raises(SystemExit):
        main(["measurement-design", "--cost", "bribe the laboratory=1", "--out", str(tmp_path)])


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")
def test_engine_confirms_a_cheapest_plan():
    r = D.design(sites=["ecuh"], revisions=["drafted"], models=["M_base"])
    out = D.confirm_with_engine(r, time_limit=120)
    assert out and out[0]["engine"] == "identified"


def test_with_nursing_history_left_out_every_hospital_looks_like_stanford():
    from amr_identifiability.amr.family import MEROPENEM

    fam = MEROPENEM.with_drop([("ecuh", "N", "rare"), ("utsw", "N", "rare")])
    r = {(x.site, x.model): x for x in D.design(revisions=["drafted"], family=fam)}
    for site in M.SITES:
        assert [r[(site, m)].status_quo for m in M.MODELS] == [True, True, True, False, False, True]
    assert "N for every episode" not in [s.name for s in D.strategies("ecuh", family=fam)]
