"""The analysis configuration (amr/analysis_config.py) and variables left out per hospital."""

import json
import textwrap

import numpy as np
import pytest

from amr_identifiability.amr import analysis_config as AC
from amr_identifiability.amr import meropenem as M
from amr_identifiability.amr import meropenem_estimation as E
from amr_identifiability.amr.family import MEROPENEM, Family
from amr_identifiability.amr.synthetic import Scenario, simulate

PRODUCTION = MEROPENEM.with_drop([("ecuh", "N", "rare"), ("utsw", "N", "rare")])


def write(tmp_path, text, name="analysis.toml"):
    p = tmp_path / name
    p.write_text(textwrap.dedent(text))
    return p


def test_the_production_configuration_is_valid():
    cfg = AC.load("config/analysis.toml")
    assert {(s, v) for s, v, _ in cfg.drop} == {("ecuh", "N"), ("utsw", "N")}
    assert all(r for _, _, r in cfg.drop)
    assert cfg.settings["small_cell"] == 11 and cfg.fingerprint.startswith("cfg-")


@pytest.mark.parametrize("text, message", [
    ("[inputz]\nrecovery = 'x'\n", "unknown sections"),
    ("[inputs]\nrecovry = 'x'\n", "unknown keys"),
    ("[[drop]]\nsites = ['ecuh']\nvariables = ['N']\n", "reason"),
    ("[[drop]]\nsites = ['mars']\nvariables = ['N']\nreason = 'r'\n", "unknown hospital"),
    ("[[drop]]\nvariables = ['T']\nreason = 'r'\n", "cannot be left out"),
    ("[[drop]]\nvariables = ['N']\nreason = 'a'\n[[drop]]\nsites = ['ecuh']\nvariables = ['N']\nreason = 'b'\n", "twice"),
    ("[settings]\nintermediate = 'maybe'\n", "must be one of"),
    ("[settings]\nsmall_cel = 11\n", "unknown keys"),
    ("[routine_start]\nstanford = 'soon'\n", "must be a year"),
])
def test_invalid_configurations_are_refused(tmp_path, text, message):
    with pytest.raises(AC.ConfigError, match=message):
        AC.load(write(tmp_path, text))


def test_fingerprint_tracks_what_changes_results_only(tmp_path):
    a = AC.load(write(tmp_path, "[[drop]]\nsites = ['ecuh']\nvariables = ['N']\nreason = 'one wording'\n", "a.toml"))
    b = AC.load(write(tmp_path, "[[drop]]\nsites = ['ecuh']\nvariables = ['N']\nreason = 'another wording'\n", "b.toml"))
    c = AC.load(write(tmp_path, "[[drop]]\nsites = ['ecuh', 'utsw']\nvariables = ['N']\nreason = 'r'\n", "c.toml"))
    d = AC.load(write(tmp_path, "[settings]\nintermediate = 'missing'\n", "d.toml"))
    assert a.fingerprint == b.fingerprint                      # the wording of a reason changes no result
    assert len({a.fingerprint, c.fingerprint, d.fingerprint, AC.load("none").fingerprint}) == 4


def test_is_current(tmp_path):
    cfg = AC.load("none")
    f = tmp_path / "summary.md"
    assert not AC.is_current(f, cfg)
    f.write_text("# x\n\n" + cfg.stamp())
    assert AC.is_current(f, cfg) and not AC.is_current(f, AC.load("config/analysis.toml"))


def test_command_options_win_over_the_file(tmp_path):
    import argparse

    cfg_path = write(tmp_path, "[inputs]\nrecovery = 'from_file.csv'\n[settings]\nintermediate = 'missing'\n")
    args = argparse.Namespace(config=str(cfg_path), input=None, intermediate="nonresistant", small_cell=None)
    AC.apply(args, {"input": "recovery"})
    assert str(args.input) == "from_file.csv" and args.intermediate == "nonresistant" and args.small_cell == 11


# ---------------------------------------------------------------- left-out variables


def test_left_out_variables_leave_the_graph():
    for site in M.SITES:
        g = M.build("M1", site=site, family=PRODUCTION)
        assert ("N" in g.nodes) == (site == "stanford") and "N" not in g.latent
    left = MEROPENEM.with_drop([("stanford", "C", "test"), ("stanford", "S", "test")])
    g = M.build("M1", site="stanford", family=left)
    assert not {"C", "R_C", "C_star", "S"} & set(g.nodes)
    assert M.partial_covariates("stanford", left) == ("B", "D", "W")


def test_with_n_left_out_ecuh_and_utsw_are_identified_like_stanford():
    t = E.identification_table(revisions=["drafted"], family=PRODUCTION)
    for site in M.SITES:
        got = t[t.site == site].set_index("model")["primary"]
        assert got.to_dict() == {"M_base": True, "M0": True, "M1": True, "M2": False, "M3": False, "M4": True}
        assert (t[t.site == site]["restricted"] == t[t.site == site]["primary"]).all() or site == "stanford"


def test_restriction_and_revisions_skip_arrows_of_left_out_variables():
    for rev in E.REVISIONS:
        add = E.REVISIONS[rev]("ecuh", PRODUCTION)
        assert not any("N" in (a, b) for a, b in add)
        M.build("M4", site="ecuh", family=PRODUCTION, add=add, remove=PRODUCTION.restriction)   # no error


def test_default_family_is_unchanged():
    assert MEROPENEM.drop == () and M.n_latent("ecuh") and "N" in M.build("M1", site="ecuh").latent


@pytest.fixture(scope="module")
def table():
    t, _ = simulate(Scenario(prevalence=0.05), seed=5)
    return t


def test_estimates_with_n_left_out(table):
    f = E.prepare(table, family=PRODUCTION)
    a = E.analyse(f, family=PRODUCTION)
    m1 = {(r.site, r.specification): r for r in a["results"] if r.model == "M1" and r.period == "routine"}
    assert all(m1[(s, "primary")].status == "point estimate" for s in M.SITES)
    assert not any("unverified exclusion" in " ".join(r.flags) for r in a["results"] if r.site != "stanford")


def test_covariate_gaps_ignore_left_out_covariates(table):
    left = MEROPENEM.with_drop([("ecuh", "C", "test")])
    base, dropped = E.prepare(table), E.prepare(table, family=left)
    at = (base["hospital"] == "ecuh").to_numpy()
    only_c = (table.loc[table["eligible_meropenem"].eq(1), ["sex_code", "adi", "care_setting"]].notna().all(axis=1).to_numpy()
              & table.loc[table["eligible_meropenem"].eq(1), "any_prior_comorbidity"].isna().to_numpy())
    assert (dropped["R_P"].to_numpy()[at & only_c] == 0).all() and (base["R_P"].to_numpy()[at & only_c] == 1).all()
    assert (dropped["R_P"].to_numpy()[~at] == base["R_P"].to_numpy()[~at]).all()


def test_report_names_the_left_out_variables_and_why(tmp_path, table):
    fam = MEROPENEM.with_drop([("ecuh", "N", "rarely recorded"), ("utsw", "N", "rarely recorded")])
    a = E.analyse(E.prepare(table, family=fam), family=fam)
    text = E.write_report(a, E.validate_contract(table, fam), tmp_path, stamp="Configuration cfg-test.").read_text()
    assert "## Variables left out" in text and "| ecuh, utsw | N: Nursing-facility documentation | rarely recorded |" in text
    assert "Configuration cfg-test." in text


def test_graph_frame_leaves_out_dropped_variables(table):
    left = MEROPENEM.with_drop([("stanford", "N", "test"), ("stanford", "W", "test")])
    frame, _, _ = E.graph_frame(table, "stanford", left)
    assert "N" not in frame and "W" not in frame and "B" in frame


def test_family_cli_records_the_configuration(tmp_path, table):
    from amr_identifiability.cli import main

    src = tmp_path / "input.csv"
    table[E.input_columns(MEROPENEM)].to_csv(src, index=False)
    cfg = write(tmp_path, "[[drop]]\nsites = ['ecuh', 'utsw']\nvariables = ['N']\nreason = 'rare'\n")
    out = tmp_path / "families"
    args = ["family-analysis", "--target", "meropenem", "--upstream", "ceftriaxone", "cefazolin", "cefepime", "ceftazidime",
            "--input", str(src), "--out", str(out), "--config", str(cfg)]
    assert main(args) == 0
    import argparse

    effective = lambda c: AC.apply(argparse.Namespace(config=c, input=src), {"input": "wide"}).fingerprint  # noqa: E731
    info = json.loads((out / "meropenem" / "family.json").read_text())
    assert info["config"] == effective(str(cfg)) != AC.load(cfg).fingerprint      # the --input override is in the fingerprint
    assert ["ecuh", "N", "rare"] in info["left_out"]
    assert main(args) == 0                                                    # current: skipped
    assert main(args[:-1] + ["none"]) == 0                                    # another configuration: recomputed
    assert json.loads((out / "meropenem" / "family.json").read_text())["config"] == effective("none")
    assert not np.isnan(0.0)


# ---------------------------------------------------------------- fixes from the review of 1 December 2026


def test_every_partly_observed_covariate_left_out_does_not_crash(table):
    fam = MEROPENEM.with_drop([("stanford", v, "test") for v in "BDWC"])
    g = M.gated_recovery("M1", site="stanford", family=fam, covariate_weights="history")
    assert g.recovered and "R_P" not in " ".join(g.conditions) and "R_B" not in (g.formula or "")
    r = E.estimate_site(E.prepare(table, family=fam), "stanford", "M1", period="routine", family=fam)
    assert r.status == "point estimate"


def test_a_mistyped_context_order_is_refused():
    with pytest.raises(ValueError, match="each context variable once"):
        M.build("M1", order=(*M.CONTEXT, "X"))
    left = MEROPENEM.with_drop([("ecuh", "N", "t")])
    M.build("M1", site="ecuh", family=left, order=M.CONTEXT)                     # the full order is fine
    M.build("M1", site="ecuh", family=left, order=tuple(v for v in M.CONTEXT if v != "N"))


def test_a_frame_prepared_for_other_left_out_variables_is_refused(table):
    f = E.prepare(table)
    with pytest.raises(E.ContractError, match="prepared with other left-out variables"):
        E.estimate_site(f, "stanford", "M1", family=MEROPENEM.with_drop([("stanford", "C", "t")]))


def test_inputs_are_part_of_the_fingerprint(tmp_path):
    data = tmp_path / "input.csv"
    data.write_text("a\n1\n")
    cfg = write(tmp_path, f"[inputs]\nrecovery = '{data}'\n")
    first = AC.load(cfg).fingerprint
    data.write_text("a\n1\n2\n")                                                 # rebuilt at the same path
    assert AC.load(cfg).fingerprint != first


def test_parts_carry_their_configuration_even_when_empty(tmp_path):
    import pandas as pd

    cfg = AC.load("none")
    part = tmp_path / "x.csv"
    AC.write_part(pd.DataFrame(columns=E.TEST_COLUMNS), part, cfg, "search 60 s")
    assert AC.is_current(part, cfg, "search 60 s") and not AC.is_current(part, cfg, "search 120 s")
    assert list(AC.read_part(part).columns) == E.TEST_COLUMNS and len(AC.read_part(part)) == 0


def test_small_recorded_shares_are_shown_as_limits():
    import pandas as pd

    from amr_identifiability.amr import nursing_check as NC

    t = pd.DataFrame({"hospital": ["ecuh"] * 678, "eligible_meropenem": 1, "prior_nursing_365d": [1.0] * 3 + [np.nan] * 675})
    r = NC.recorded_share(t, MEROPENEM)[0]
    assert r["recorded"] == "<11" and str(r["recorded_pct"]).startswith("<")         # 3 of 678 could not be recovered
    t2 = t.assign(prior_nursing_365d=[np.nan] * 3 + [0.0] * 675)
    assert str(NC.recorded_share(t2, MEROPENEM)[0]["recorded_pct"]).startswith(">")  # nor 3 unrecorded


def test_screen_episodes_are_rounded_and_blank_when_withheld():
    from amr_identifiability.amr import cascade_screen as C

    rng = np.random.default_rng(1)
    n = 2000
    import pandas as pd

    reported = rng.random((n, 3)) < 0.7
    states = C.SiteStates("stanford", ["a", "b", "c"], np.ones((n, 3), bool), reported, reported, reported & (rng.random((n, 3)) < 0.2),
                          pd.DataFrame({k: ["1"] * n for k in C.DEFAULT_STRATA}))
    out = C.screen(states)
    shown = out[~out["withheld"]]["episodes"]
    assert (shown % 100 == 0).all() and out[out["withheld"]]["episodes"].isna().all()
