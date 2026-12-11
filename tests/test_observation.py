"""The observation summary on a small synthetic cohort with known statuses."""

import numpy as np
import pandas as pd
import pytest

from amr_identifiability.amr.observation import AUDITED, observation_summary, write_report

pytest.importorskip("duckdb")


def _files(tmp_path, n=400, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        site = "stanford" if i < n // 2 else "ecuh"
        age = rng.choice(["18-24 years", "65-74 years"])
        r = {"source_site": site, "anon_id": f"p{i // 2}", "pat_enc_csn_id_coded": f"e{i}", "order_proc_id_coded": f"o{i}",
             "order_time_jittered": f"{2015 + i % 6}-03-01 10:00:00"}
        for node, (col, scol, _) in AUDITED.items():
            r[col], r[scol] = "1", ("observed" if col in ("age_category", "gender_source_code", "care_setting", "adi_raw")
                                    else "documented_prior")
        r["age_category"] = age
        r["gender_source_code"] = rng.choice(["Female", "Male"])
        r["care_setting"] = rng.choice(["Inpatient", "Outpatient"])
        r["adi_raw"] = str(rng.integers(1, 100))
        # ADI missing for old patients at Stanford only: 0 vs about 50%, driven by age
        if site == "stanford" and age.startswith("65") and rng.random() < 0.5:
            r["adi_raw"], r["adi_raw_status"] = "", "source_value_missing"
        # nursing unresolved for 90% at ECUH (coded 0, as in the audited files)
        if site == "ecuh" and rng.random() < 0.9:
            r["nursing_prior_365"], r["nursing_status"] = "0", "temporally_unresolved"
        if rng.random() < 0.3:
            r["med_prior_90"], r["med_status"] = "0", "no_qualifying_record"
        rows.append(r)
    c = pd.DataFrame(rows)
    out = []
    for _, r in c.iterrows():
        for ab in ("ceftriaxone", "cefepime"):
            tested = rng.random() < (0.9 if ab == "ceftriaxone" else (0.2 if r["care_setting"] == "Outpatient" else 0.8))
            out.append({**{k: r[k] for k in ("source_site", "anon_id", "pat_enc_csn_id_coded", "order_proc_id_coded")},
                        "antibiotic": ab, "outcome_class": rng.choice(["s", "r"]) if tested else "absent_sir"})
    cp, op = tmp_path / "cohort.csv", tmp_path / "outcomes.csv"
    c.to_csv(cp, index=False)
    pd.DataFrame(out).to_csv(op, index=False)
    return cp, op


def test_roles_issues_and_drivers(tmp_path):
    cp, op = _files(tmp_path)
    s = observation_summary(cp, op, sites=["stanford", "ecuh"])
    role = {(r["node"], r["site"]): r["suggested"] for _, r in s.nodes.iterrows()}
    assert role[("G", "stanford")] == "fully observed"
    assert role[("D", "stanford")] == "partially observed" and role[("D", "ecuh")] == "fully observed"
    assert role[("N_rec", "ecuh")] == "partially observed" and role[("N_rec", "stanford")] == "fully observed"
    # a measured "no" is not missing
    a = s.nodes[(s.nodes["node"] == "A_rec") & (s.nodes["site"] == "stanford")].iloc[0]
    assert a["absent"] > 0 and a["unknown"] == 0
    assert any("N_rec" in i and "ECUH" in i and "unresolved records" in i for i in s.issues)
    # ADI missingness at Stanford is driven by age, not by sex
    v = s.driver_strength.set_index(["node", "site", "factor"])["cramers_v"]
    assert v[("D", "stanford", "G")] > 0.3 > v[("D", "stanford", "B")]
    # cefepime reporting depends on care setting; ceftriaxone's hardly does
    ab = s.antibiotic_drivers.set_index(["site", "antibiotic", "factor"])["cramers_v"]
    assert ab[("ecuh", "cefepime", "W")] > 0.4 > ab[("ecuh", "ceftriaxone", "W")]
    rep = s.antibiotics.set_index(["site", "antibiotic"])["share_reported"]
    assert 0.8 < rep[("stanford", "ceftriaxone")] < 1.0


def test_report_suppresses_small_counts(tmp_path):
    cp, op = _files(tmp_path, n=60)
    s = observation_summary(cp, op, sites=["stanford", "ecuh"], small_cell=11)
    path = write_report(s, tmp_path / "out")
    text = path.read_text()
    assert "## 1. Every node at every site" in text and "<11" in text
    assert (tmp_path / "out" / "nodes.csv").exists() and (tmp_path / "out" / "antibiotics.csv").exists()


def test_structural_eligibility_and_outcome_definitions(tmp_path):
    from amr_identifiability.amr.data import armd_frame

    cp, op = _files(tmp_path, n=12)
    data = pd.read_csv(op)
    drug = data.query("antibiotic == 'cefepime'").copy()
    drug["outcome_class"] = ["s", "i", "r", "conflict", "absent_sir", "s"] * 2
    # One episode has no eligible drug, another has downstream eligibility only.
    other = data.query("antibiotic != 'cefepime'").iloc[2:]
    pd.concat([drug.iloc[1:], other]).to_csv(op, index=False)
    s = observation_summary(cp, op, sites=["stanford", "ecuh"])
    row = s.antibiotics.set_index(["site", "antibiotic"]).loc["stanford", "cefepime"]
    assert (row.ineligible, row.any_sir, row.resolved_sir, row.resolved_sr, row.absent_sir) == (1, 4, 3, 2, 1)
    kept, _ = armd_frame(cp, op, downstream="cefepime")
    assert len(kept) == 12 and "N_rec" in kept
    assert kept.loc[0, "Yk_result_class"] == "ineligible"
    assert not kept.loc[1, "Yj_eligible"] and kept.loc[1, "Yk_result_class"] == "i"
    assert pd.isna(kept.loc[1, "Yk"])
    assert kept.loc[3, "Yk_result_class"] == "conflict" and pd.isna(kept.loc[3, "Yk"])
    pd.concat([drug, drug]).to_csv(op, index=False)
    with pytest.raises(ValueError, match="Duplicate opportunity"):
        observation_summary(cp, op, sites=["stanford", "ecuh"])


def test_matched_context_can_be_unknown(tmp_path, monkeypatch):
    from amr_identifiability.amr import data

    cp, op = _files(tmp_path, n=12)
    c = pd.read_csv(cp, dtype=str)
    context = c[data.KEY].assign(S="Urine", K=1., PR_rec=0.)
    context.loc[0, ["K", "PR_rec"]] = np.nan
    monkeypatch.setattr(data, "armd_context", lambda path, site: context[context.source_site == site])
    s = observation_summary(cp, op, raw_root=tmp_path, sites=["stanford"])
    assert s.context.set_index("node").unknown.to_dict() == {"K": 1, "PR_rec": 1, "S": 0}


def test_component_values_and_source_coverage(tmp_path):
    import duckdb
    from amr_identifiability.amr.comorbidity import export_comorbidities

    cp, _ = _files(tmp_path, n=12)
    c = pd.read_csv(cp, dtype=str)
    c["comorbidity_source_row_present"] = "1"
    c.to_csv(cp, index=False)
    rows = []
    for i, label, start, end in [(0, "Diabetes, complicated", 5, None), (0, "CHF", None, None),
                                 (1, "CHF", 0, 0), (2, "CHF", 2, 8), (3, None, None, None),
                                 (4, "CHF", 4, None), (4, None, None, None)]:
        rows.append({**c.loc[i, ["anon_id", "pat_enc_csn_id_coded", "order_proc_id_coded"]].to_dict(),
                     "comorbidity_component": label, "comorbidity_component_start_days_culture": start,
                     "comorbidity_component_end_days_culture": end})
    (tmp_path / "armd").mkdir()
    pd.DataFrame(rows).to_csv(tmp_path / "armd/microbiology_cultures_comorbidity.csv", index=False)
    export_comorbidities(cp, tmp_path, ["stanford"], tmp_path)
    with duckdb.connect() as con:
        vals = con.read_parquet(str(tmp_path / "comorbidity_values.parquet")).df()
        eps = con.read_parquet(str(tmp_path / "comorbidity_episodes.parquet")).df()
    assert len(eps) == 6 and eps.comorbidity_source_row_present.sum() == 5
    assert vals.query("component == 'CHF'").recorded_prior_value.isna().sum() == 2
    comp = pd.read_csv(tmp_path / "comorbidity_components.csv").set_index("component")
    assert tuple(comp.loc["CHF", ["recorded_prior", "no_documented_prior", "unknown_prior"]]) == (1, 2, 3)
    assert tuple(comp.loc["Diabetes, complicated", ["recorded_prior", "no_documented_prior", "unknown_prior"]]) == (1, 3, 2)


def test_pathogen_cli_filters_both_inputs_and_prior_history(tmp_path):
    from amr_identifiability.amr.data import KEY
    from amr_identifiability.cli import main

    cp, op = _files(tmp_path, n=12)
    c = pd.read_csv(cp, dtype=str).query("source_site == 'stanford'").copy()
    c["pathogen"] = "K. pneumoniae"
    c["comorbidity_source_row_present"] = "1"
    c["gender_source_code"] = "1"
    # A second organism on the same order must not enter either join.
    pd.concat([c, c.assign(pathogen="Escherichia coli")]).to_csv(cp, index=False)
    o = pd.read_csv(op, dtype=str).query("source_site == 'stanford' and antibiotic == 'cefepime'").copy()
    o["organism"] = "K. pneumoniae"
    o["antibiotic"] = "test/a"
    o["outcome_class"] = ["s", "i", "conflict", "absent_sir", "r", "s"]
    pd.concat([o, o.assign(organism="Escherichia coli", outcome_class="r")]).to_csv(op, index=False)

    folder = tmp_path / "raw's data" / "armd"
    folder.mkdir(parents=True)
    diagnoses = c[KEY[1:]].assign(comorbidity_component="CHF", comorbidity_component_start_days_culture="2",
                                    comorbidity_component_end_days_culture="")
    diagnoses.to_csv(folder / "microbiology_cultures_comorbidity.csv", index=False)
    raw = c[KEY[1:]].assign(order_time_jittered_utc="2020-06-02", culture_description="URINE",
                              organism="K. pneumoniae", antibiotic="test/a", susceptibility="Susceptible")
    earlier = raw.iloc[[0, 2]].copy()
    earlier["order_time_jittered_utc"] = "2020-06-01"
    earlier["order_proc_id_coded"] = ["prior_a", "prior_b"]
    earlier["susceptibility"] = "Resistant"
    earlier["organism"] = ["K. pneumoniae", "Escherichia coli"]
    pd.concat([raw, earlier]).to_csv(folder / "microbiology_cultures_cohort.csv", index=False)

    out = tmp_path / "my exports" / "kp.csv"
    audit = tmp_path / "checks"
    args = ["--pathogen", "KP", "--cohort", str(cp), "--outcomes", str(op), "--raw-root", str(folder.parent),
            "--sites", "stanford", "--drugs", "test/a", "--prior-drugs", "test/a"]
    assert main(["recovery-input", *args, "--out", str(out), "--audit-dir", str(audit)]) == 0
    result = pd.read_csv(out).set_index("culture_order_id")
    assert len(result) == 6 and result.dx_prior_chf.eq(1).all()
    assert result.loc["o0", "prior_resistance_365d"] == 1 and result.loc["o2", "prior_resistance_365d"] == 0
    assert result.loc["o1", "test_a"] == "I" and result.loc["o2", "R_test_a"] == 1
    assert "Klebsiella pneumoniae" in (audit / "summary.md").read_text()
    assert out.with_name("kp_diagnosis_columns.csv").exists()
    assert main(["observation-summary", *args, "--out", str(tmp_path / "separate audit")]) == 0
    # A different organism name uses the same workflow, without a registry entry.
    assert main(["episode-input", *args, "--pathogen", "Example organism", "--pathogen-alias", "K. pneumoniae",
                 "--out", str(tmp_path / "episodes.csv")]) == 0
    assert set(pd.read_csv(tmp_path / "episodes.csv").pathogen) == {"Example organism"}


def test_pathogen_selection_rejects_unlabelled_non_ecoli(tmp_path, capsys):
    from amr_identifiability.cli import main

    cohort, outcomes = _files(tmp_path, n=12)
    dest = tmp_path / "kp.csv"
    result = main(["recovery-input", "--pathogen", "KP", "--cohort", str(cohort),
                   "--outcomes", str(outcomes), "--out", str(dest)])
    assert result == 2 and not dest.exists()
    assert "legacy unlabelled inputs are E. coli only" in capsys.readouterr().err
