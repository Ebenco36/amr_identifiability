"""Layer 2: the six models for any downstream drug, and the choice of its upstream drugs."""

import json
import os

import numpy as np
import pandas as pd
import pytest

from amr_identifiability.amr import family_selection as F
from amr_identifiability.amr import meropenem as M
from amr_identifiability.amr import meropenem_estimation as E
from amr_identifiability.amr.family import CODES, MEROPENEM, Family, field_name, node

AMIKACIN = Family("amikacin", ("gentamicin", "tobramycin", "aztreonam", "levofloxacin"))
ONE = Family("ertapenem", ("cefepime",))


def test_meropenem_family_keeps_the_historical_names():
    assert MEROPENEM.nodes == ("YCTX", "YCFZ", "YFEP", "YCAZ", "YM")
    assert MEROPENEM.restriction == M.RESTRICTION == (("N", "R_YM"),)
    assert E.COLUMNS == E.input_columns(MEROPENEM) and E.UPSTREAM_FIELDS == MEROPENEM.upstream_fields
    assert M.LABELS["YCTX"] == "Ceftriaxone: underlying susceptibility"


def test_codes_are_distinct_and_clear_of_other_nodes():
    assert len(CODES) == 42 and len(set(CODES.values())) == 42
    nodes = {node(d) for d in CODES}
    assert not nodes & set(M.CONTEXT) and all(n.startswith("Y") for n in nodes)
    assert field_name("piperacillin/tazobactam") == "piperacillin_tazobactam"
    assert Family("piperacillin_tazobactam", ("ampicillin",)).target == "piperacillin/tazobactam"


@pytest.mark.parametrize("bad", [("meropenem", ("meropenem",)), ("meropenem", ()), ("meropenem", ("cefepime", "cefepime")),
                                 ("not a drug", ("cefepime",))])
def test_family_rejects_bad_sets(bad):
    with pytest.raises(ValueError):
        Family(*bad)


def _rename(graph, family):
    mapping = dict(zip(family.nodes, MEROPENEM.nodes))
    swap = lambda n: next((n.replace(a, b, 1) for a, b in mapping.items() if n in (a, f"R_{a}", f"{a}_star", f"L_{a}")), n)  # noqa: E731
    return {(swap(a), swap(b)) for a, b in graph.edges}


@pytest.mark.parametrize("model", M.MODELS)
@pytest.mark.parametrize("site", (None, *M.SITES))
def test_a_four_drug_family_is_the_meropenem_graph_with_other_names(model, site):
    g = M.build(model, site=site, family=AMIKACIN)
    assert _rename(g, AMIKACIN) == set(M.build(model, site=site).edges)
    assert g.name.startswith("amikacin ") and "YM" not in g.nodes


@pytest.mark.parametrize("revision", list(E.REVISIONS))
def test_identification_depends_only_on_the_shape(revision):
    a = E.identification_table(revisions=[revision]).drop(columns="fails")
    b = E.identification_table(revisions=[revision], family=AMIKACIN).drop(columns="fails")
    pd.testing.assert_frame_equal(a, b)
    one = E.identification_table(revisions=[revision], family=ONE)
    assert one["primary"].tolist() == a["primary"].tolist()          # one upstream drug: the same verdicts


def test_gated_formula_names_the_target():
    g = M.gated_recovery("M1", site="stanford", family=ONE, covariate_weights="history")
    assert g.recovered and "YETP* = R" in g.formula and "R_YETP = 0" in g.formula
    assert all("YETP" in k for k in list(g.conditions)[:2])


def _table(family, n=600, seed=0):
    r = np.random.default_rng(seed)
    d = {"hospital": np.repeat(list(M.SITES), n // 3), "patient_id": np.arange(n) // 2, "encounter_id": np.arange(n),
         "culture_order_id": np.arange(n), "culture_year": r.choice([2018, 2019, 2020], n), "specimen": r.choice(["Urine", "Blood"], n),
         "age_band": r.choice(["18-44", "45+"], n), "prior_antibiotic_90d": r.integers(0, 2, n), "prior_resistance_365d": r.integers(0, 2, n),
         "R_prior_antibiotic_90d": np.zeros(n, int), "R_prior_resistance_365d": np.zeros(n, int)}
    for name in ("sex_code", "adi", "care_setting", "prior_nursing_365d", "any_prior_comorbidity"):
        v = r.integers(1, 3, n).astype(float) if name != "adi" else r.uniform(1, 100, n)
        miss = r.random(n) < 0.05
        if name == "prior_nursing_365d":
            miss[: 2 * n // 3] = False                                   # recorded at Stanford
        d[name], d[f"R_{name}"] = np.where(miss, np.nan, v), miss.astype(int)
    for drug in family.fields:
        miss = r.random(n) < 0.3
        d[f"eligible_{drug}"] = 1
        d[drug] = np.where(miss, None, r.choice(["S", "R"], n, p=[0.8, 0.2]))
        d[f"R_{drug}"] = miss.astype(int)
    return pd.DataFrame(d)[E.input_columns(family)]


def test_estimates_do_not_depend_on_the_drug_names():
    """The same records under meropenem's columns and under amikacin's give the same analysis."""
    mero = _table(MEROPENEM)
    other = mero.rename(columns={f"{p}{a}": f"{p}{b}" for a, b in zip(MEROPENEM.fields, AMIKACIN.fields)
                                 for p in ("", "eligible_", "R_")})[E.input_columns(AMIKACIN)]
    a = E.analyse(E.prepare(mero), family=MEROPENEM)
    b = E.analyse(E.prepare(other, family=AMIKACIN), family=AMIKACIN)
    for x, y in zip(a["results"], b["results"]):
        assert (x.site, x.model, x.period, x.status) == (y.site, y.model, y.period, y.status)
        assert x.bound_low == y.bound_low and x.bound_high == y.bound_high
        assert x.theta == pytest.approx(y.theta) if x.theta is not None else y.theta is None
    assert any(r.status == "point estimate" for r in b["results"])


def test_report_names_the_family(tmp_path):
    t = _table(ONE)
    analysis = E.analyse(E.prepare(t, family=ONE), family=ONE)
    text = E.write_report(analysis, E.validate_contract(t, ONE), tmp_path).read_text()
    assert text.startswith("# Ertapenem resistance prevalence") and "upstream drugs cefepime (YFEP)" in text
    assert "N -> R_YETP" in text and "R_YM" not in text


def test_contract_reads_the_family_columns():
    t = _table(ONE).drop(columns="R_cefepime")
    with pytest.raises(E.ContractError):
        E.validate_contract(t, ONE)


def test_patient_half_is_fixed_and_keeps_patients_together():
    ids = np.repeat(np.arange(4000), 3)
    h = F.patient_half("stanford", ids)
    assert (F.patient_half("stanford", ids) == h).all()
    assert pd.Series(h).groupby(ids).nunique().max() == 1
    assert 0.45 < h.mean() < 0.55
    assert (F.patient_half("ecuh", ids) != h).any()                  # hospitals hash separately


def _screen(rows):
    base = {"link": "result", "withheld": False, "note": "", "p": 1e-6, "ci_low": None, "ci_high": None, "episodes": 1000}
    return pd.DataFrame([{**base, **dict(zip(("site", "downstream", "upstream", "odds_ratio", "q"), r))} for r in rows])


def test_choose_and_confirm():
    sel = _screen([(s, "D", u, orv, 0.001) for s in ("stanford", "ecuh") for u, orv in (("U1", 10), ("U2", 5), ("U3", 3), ("U4", 2), ("U5", 1.5))]
                  + [("stanford", "D", "U6", 50, 0.001)]                               # one hospital only: not chosen
                  + [(s, "D", "U7", 0.2, 0.001) for s in ("stanford", "ecuh")]         # inverse: not chosen
                  + [(s, "E", "U1", 2, 0.2) for s in ("stanford", "ecuh")])            # not significant
    chosen = F.choose(sel, max_upstream=4)
    assert list(chosen["upstream"]) == ["U1", "U2", "U3", "U4"] and set(chosen["downstream"]) == {"D"}
    conf = _screen([(s, "D", u, 4, 0.5) for s in ("stanford", "ecuh") for u in ("U1", "U2", "U3", "U4")])
    conf["odds_ratio"] = conf["odds_ratio"].astype(float)
    conf.loc[conf["upstream"] == "U3", "odds_ratio"] = 0.9
    conf.loc[(conf["upstream"] == "U4") & (conf["site"] == "ecuh"), "withheld"] = True
    out = F.confirm(chosen, conf)
    assert dict(zip(out["upstream"], out["confirmed"])) == {"U1": True, "U2": True, "U3": False, "U4": False}
    fams = F.families(out.assign(downstream="meropenem", upstream=out["upstream"].map(
        {"U1": "cefazolin", "U2": "ceftriaxone", "U3": "cefepime", "U4": "cefuroxime"})))
    assert [f.upstream for f in fams] == [("cefazolin", "ceftriaxone")]


def test_never_one_without_the_other_counts_as_linked():
    sel = _screen([(s, "D", "U1", None, 0.001) for s in ("stanford", "utsw")])
    sel["note"] = "always together within strata: never one without the other"
    assert list(F.choose(sel)["upstream"]) == ["U1"]


def test_array_task_beyond_the_families_does_nothing(tmp_path, monkeypatch):
    from amr_identifiability.commands import families as cmd

    path = tmp_path / "families.csv"
    F.families_table([ONE]).to_csv(path, index=False)
    args = type("A", (), {"target": None, "upstream": None, "families": path, "index": None, "all": False})()
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "5")
    assert cmd._resolve_families(args) == []
    monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "0")
    assert cmd._resolve_families(args) == [ONE]


def test_family_analysis_command(tmp_path):
    from amr_identifiability.cli import main

    t = _table(ONE)
    src = tmp_path / "input.csv"
    t.to_csv(src, index=False)
    out = tmp_path / "families"
    assert main(["family-analysis", "--target", "ertapenem", "--upstream", "cefepime", "--input", str(src), "--out", str(out),
                 "--tests", "drafted", "--min-test-episodes", "50"]) == 0
    info = json.loads((out / "ertapenem" / "family.json").read_text())
    assert info["upstream"] == ["cefepime"] and info["test_half"] == "all"
    assert (out / "ertapenem" / "graph_tests_drafted.csv").exists() and (out / "ertapenem" / "identification.csv").exists()
    assert main(["family-combine", "--out", str(out), "--input", str(src), "--families", str(tmp_path / "none.csv")]) == 0
    text = (out / "overview.md").read_text()
    assert "The same for every family" in text and "ertapenem" in text
