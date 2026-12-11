"""Denominator and missing-value regressions for the recovery report."""

import pandas as pd
import pytest

pytest.importorskip("duckdb")
pytest.importorskip("plotly")

from amr_identifiability.reporting.missingness import MissingnessReport
from amr_identifiability.reporting.missingness_plots import MissingnessFigures


def source(tmp_path):
    f = pd.DataFrame({
        "hospital": ["a"]*4 + ["b"], "patient_id": ["p1","p1","p2","p3","p4"],
        "encounter_id": list("abcde"), "culture_order_id":list("fghij"),
        "culture_year": [2020,2020,2021,2021,2022], "specimen":["Urine"]*5, "age_band":["65–74"]*5,
        "care_setting":["ward","ward",None,"ward","ward"], "R_care_setting":[0,0,1,0,0],
        "eligible_first":[1,1,1,0,0], "first":["S",None,"I",None,None], "R_first":[0,1,0,None,None],
        "eligible_last":[1,1,1,1,0], "last":[None,None,"R","I",None], "R_last":[1,1,0,0,None],
        "dx_prior_chf":[0,1,None,0,None],
    })
    # The recovery-export contract uses integer indicator codes in the CSV.
    for col in ("R_first","R_last","dx_prior_chf"):
        f[col] = f[col].astype("Int64")
    path = tmp_path/"episodes.csv"
    f.to_csv(path,index=False)
    return path


def test_denominators_and_report(tmp_path):
    report = MissingnessReport(source(tmp_path),target="last",small_cell=2)
    t = report.data.summarize()
    a = t["antibiotics"].set_index(["hospital","antibiotic"])
    assert tuple(a.loc["a","first"][["denominator","missing","observed","ineligible"]]) == (3,1,2,1)
    assert pd.isna(a.loc["b","last"].fraction_missing)
    cohort = t["cohort"].set_index("hospital").loc["a"]
    assert (cohort.patients,cohort.jointly_eligible,cohort.complete_drug_panel,cohort.complete_panel_and_covariates)==(3,3,1,0)
    assert t["patterns"].set_index("pattern").loc["11","episodes"]==1
    assert t["pairs"].iloc[0]["missing"]==1 and t["pairs"].iloc[0].denominator==3
    assert t["cascade"].set_index("upstream_result").loc["I","missing"]==0
    dx = t["diagnoses"].set_index("hospital").loc["a"]
    assert (dx.documented_prior,dx.no_documented_prior,dx.missing)==(1,2,1)
    figures = MissingnessFigures(report.data,t,2)
    assert figures.display(t["diagnoses"]).set_index("hospital").loc["a","annotation"]=="Supp."
    html = report.write(tmp_path/"report",formats=()).read_text()
    assert "Look up a diagnosis" in html and "tables/diagnoses.csv" in html
    assert not any("patient_id" in p.read_text().splitlines()[0] for p in (tmp_path/"report/tables").glob("*.csv"))


def test_invalid_eligibility_rejected(tmp_path):
    path = source(tmp_path)
    f = pd.read_csv(path,dtype=str)
    f.loc[4,"R_last"]="1"
    f.to_csv(path,index=False)
    with pytest.raises(ValueError,match="Invalid eligibility"):
        MissingnessReport(path)


def test_single_drug_without_joint_support(tmp_path):
    path = source(tmp_path)
    f = pd.read_csv(path,dtype=str)
    f["eligible_first"]="0"
    f["first"]=None
    f["R_first"]=None
    f.to_csv(path,index=False)
    report=MissingnessReport(path,drugs=["first"])
    t=report.data.summarize()
    assert t["cohort"].jointly_eligible.sum()==0
    assert t["patterns"].empty and "pairs" not in t
    report.write(tmp_path/"no_support",formats=())
