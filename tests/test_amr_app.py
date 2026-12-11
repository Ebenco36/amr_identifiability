"""Parts of the application that ran inside the tool's tests before mgraph-explorer moved to its own
repository: the analysis table (from test_data_check.py), the meropenem family in the explorer (from
test_viz.py), and the amr-mdag command."""

import json

import numpy as np
import pandas as pd

import amr_identifiability  # noqa: F401  (registers the AMR models with the explorer)
from mgraph_explorer.viz import Explorer


def candidate(n=8):
    rows = {
        "anon_id": [f"P{i // 2}" for i in range(n)],
        "A90_recorded_any": [True, False] * (n // 2),
        "comorbidity__has_source_rows": [False, True] * (n // 2),
        "organism_history__has_source_rows": [False] * n,
        "nursing_visits__has_source_rows": [True] * n,
        "S": ["Urine", "Blood", "Respiratory", "Other"] * (n // 4),
        "W_IP": ["1", "0", "0", "0"] * (n // 4), "W_OP": ["0", "1", "0", "0"] * (n // 4),
        "W_ER": ["0", "0", "1", "0"] * (n // 4), "W_ICU": ["0", "0", "0", "1"] * (n // 4),
        "T_star_year": [2020, 2022, 2021, 2023] * (n // 4),
        "D_national_recorded": ["10", "30.5", "60", "99"] * (n // 4),
        "R_B": [0] * n, "B_star": ["Female", "Male"] * (n // 2),
        "R_G": [0] * (n - 1) + [1], "G_star": ["18", "39", "40", "74", "75", "87", "60", None][:n],
        "comorbidity__records_json": [None] * n,
        "organism_history__records_json": [None] * n,
    }
    # Elixhauser categories recorded more than 90 days before the culture count; later records
    # (inside the exposure window) and other conditions do not
    elix = ["Congestive heart failure", "Renal failure", "Obesity", "Depression", "Hypothyroidism", "Liver disease"]
    rec = lambda names, days: json.dumps([{"comorbidity_component": c, "comorbidity_component_start_days_culture": d}  # noqa: E731
                                          for c, d in zip(names, days)])
    rows["comorbidity__records_json"][1] = rec([elix[0], elix[1], "Abdominal pain"], ["400", "30", "500"])   # 1 counted
    rows["comorbidity__records_json"][3] = rec(elix[:5], ["91"] * 5)                                         # 5 counted
    rows["comorbidity__records_json"][5] = rec(elix[:3] + [elix[0]], ["200"] * 4)                            # 3 counted
    rows["organism_history__has_source_rows"] = [False, False, True, False, True, False, False, False][:n]
    rows["organism_history__records_json"][2] = json.dumps([{"prior_infecting_organism_days_to_culture": "200"}])
    rows["organism_history__records_json"][4] = json.dumps([{"prior_infecting_organism_days_to_culture": "10"}])
    for k, cat in enumerate(["resistant", "susceptible", "intermediate", None]):
        p = f"ast_00{k + 1}"
        cats = [cat, "resistant", None, "susceptible"] * (n // 4)
        rows[f"{p}__category_star"] = cats
        rows[f"{p}__R_SIR"] = [0 if c else 1 for c in cats]
        rows[f"{p}__R_binary"] = [0 if c in ("resistant", "susceptible") else 1 for c in cats]
        rows[f"{p}__Y_star"] = [1.0 if c == "resistant" else 0.0 if c == "susceptible" else np.nan for c in cats]
    return pd.DataFrame(rows)


PREFIXES = {"a": "ast_001", "b": "ast_002", "c": "ast_003", "d": "ast_004"}


def test_analysis_table_codes_every_node():
    from amr_identifiability.analysis_table import build, measured_nodes, one_per_patient

    t = build(candidate(), PREFIXES, upstream=["a", "b", "c"], downstream="d")
    # the order without an age is left out: sex and age are fully observed in the graphs
    assert len(t) == 7 and t.attrs["excluded"] == 1 and "R_G" not in t and "G_star" not in t
    assert list(t["S"][:4]) == [0, 1, 2, 3] and list(t["W"][:4]) == [0, 1, 2, 3]
    assert list(t["T"][:4]) == [0, 1, 0, 1] and list(t["D_star"][:4]) == [0, 1, 2, 3] and (t["R_D"] == 0).all()
    assert list(t["G"]) == [0, 0, 0, 2, 3, 3, 1] and list(t["B"]) == [0, 1] * 3 + [0]
    assert list(t["C"]) == [0, 1, 0, 3, 0, 2, 0] and t.attrs["comorbidity"] == "Elixhauser count"
    assert list(t["H"]) == [0, 0, 1, 0, 0, 0, 0]   # the prior organism 10 days before is in the exposure window
    # intermediate counts as a non-resistant result by default
    assert t["R_Yj3"][0] == 0 and t["Yj3_star"][0] == 0
    assert measured_nodes(t) >= {"A", "B", "G", "C", "D", "H", "N", "S", "T", "W", "Yj1", "Yj2", "Yj3", "Yk"}
    assert len(one_per_patient(t)) == 4


def test_analysis_table_intermediate_as_missing():
    from amr_identifiability.analysis_table import build

    t = build(candidate(), PREFIXES, upstream=["a", "b", "c"], downstream="d", intermediate="missing")
    assert t["R_Yj3"][0] == 1 and np.isnan(t["Yj3_star"][0])


def test_meropenem_family_in_the_explorer():
    from amr_identifiability.amr import meropenem as mp

    ex = Explorer()
    by_key = {m["key"]: m for m in ex.models}
    for m in mp.MODELS:
        drawn, g = by_key[f"mero-{m}-drawn"], mp.build(m, context="as_drawn")
        assert {tuple(e) for e in drawn["edges"]} == set(g.edges), m      # exactly the supplied drawing
        assert drawn["variantLabel"] == "as drawn" and drawn["title"].startswith(m)
        assert all(n["x"] is not None for n in drawn["nodes"])
        ecuh = by_key[f"mero-{m}-ecuh"]
        assert any(n["id"] == "N" and n["latent"] for n in ecuh["nodes"]), m   # nursing unmeasured at ECUH
        assert {tuple(e) for e in ecuh["edges"]} == set(mp.build(m, site="ecuh").edges)
    desc = {n["id"]: n["description"] for n in by_key["mero-M1-stanford"]["nodes"]}
    assert desc["YM"] == "Meropenem: underlying susceptibility"
    assert desc["R_YM"].startswith("missingness of Meropenem") and desc["C_star"].endswith("as recorded")


def test_amr_mdag_runs_mgraph_commands_on_the_amr_models(capsys):
    from amr_identifiability.cli import main

    assert main(["recover", "--model", "M1", "--target", "Yk"]) == 0
    out = capsys.readouterr().out
    assert "Yk" in out and "recoverable" in out.lower()
