"""The meropenem HPC stages: graph frames, claim kinds, revisions and their identification verdicts."""

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from amr_identifiability.amr import meropenem as M
from amr_identifiability.amr import meropenem_estimation as E

ROOT = Path(__file__).resolve().parents[1]
needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")


def _table(n=60, seed=0):
    r = np.random.default_rng(seed)
    d = {"hospital": np.repeat(list(M.SITES), n // 3), "patient_id": np.arange(n), "encounter_id": np.arange(n),
         "culture_order_id": np.arange(n), "culture_year": r.choice([2018, 2019], n), "specimen": r.choice(["Urine", "Blood"], n),
         "age_band": r.choice(["18-44", "45+"], n), "prior_antibiotic_90d": r.integers(0, 2, n), "prior_resistance_365d": r.integers(0, 2, n),
         "R_prior_antibiotic_90d": np.zeros(n, int), "R_prior_resistance_365d": np.zeros(n, int)}
    for name in ("sex_code", "adi", "care_setting", "prior_nursing_365d", "any_prior_comorbidity"):
        v = r.integers(1, 3, n).astype(float) if name != "adi" else r.uniform(1, 100, n)
        miss = r.random(n) < 0.1
        d[name], d[f"R_{name}"] = np.where(miss, np.nan, v), miss.astype(int)
    for drug in (*E.UPSTREAM_FIELDS.values(), E.TARGET_FIELD):
        miss = r.random(n) < 0.3
        d[f"eligible_{drug}"] = 1
        d[drug] = np.where(miss, None, r.choice(["S", "R"], n))
        d[f"R_{drug}"] = miss.astype(int)
    d["eligible_ceftazidime"] = np.where(np.arange(n) % 20 == 0, 0, 1)
    d["ceftazidime"] = np.where(d["eligible_ceftazidime"] == 0, None, d["ceftazidime"])
    d["R_ceftazidime"] = np.where(d["eligible_ceftazidime"] == 0, np.nan, d["R_ceftazidime"])
    return pd.DataFrame(d)[E.COLUMNS]


def test_graph_frame_codes_without_filling():
    df = _table()
    frame, patients, dropped = E.graph_frame(df, "ecuh")
    assert "N" not in frame                                   # unmeasured at ECUH: left out, latent
    assert "N" in E.graph_frame(df, "stanford")[0]
    assert dropped >= 1 and len(frame) == len(patients)       # ineligible for an upstream drug: not "missing"
    src = df[df.hospital.eq("ecuh")]
    src = src[src.eligible_ceftazidime.eq(1)]
    assert frame["YM"].isna().sum() == src["R_meropenem"].sum()
    assert set(frame["YM"].dropna()) <= {0.0, 1.0}


def test_claim_kinds():
    assert E.claim_kind("R_B _||_ R_C | I, T") == "covariate missingness"
    assert E.claim_kind("R_W _||_ R_YCTX | A, G, I, T") == "drug-result missingness"
    assert E.claim_kind("R_D _||_ YCAZ | I, R_YCAZ, T") == "drug results"
    assert E.claim_kind("X1 ⊥⊥ X2 | R_X1 in p(· | do(R_X2 = 0))") == "Verma constraint"


@pytest.mark.parametrize("revision", list(E.REVISIONS))
@pytest.mark.parametrize("site", M.SITES)
def test_revised_graphs_are_valid_m_graphs(revision, site):
    g = M.build("M1", site=site, add=E.REVISIONS[revision](site))
    assert g.validate() == []
    if revision != "drafted":
        assert "UR" in g.latent


def test_the_full_revision_breaks_the_gated_formula_at_stanford():
    # covariates driving each other's gaps, or a shared cause of covariate gaps and testing, break
    # (p, v, l) _||_ R_P | c; the covariate-missingness arrows alone do not
    t = E.identification_table(sites=["stanford"], models=["M1"])
    v = dict(zip(t["revision"], t["primary"]))
    assert v == {"drafted": True, "covariates": True, "full": False}


def test_submit_script_dry_run(tmp_path):
    if shutil.which("bash") is None:
        pytest.skip("no bash")
    out = subprocess.run(["bash", str(ROOT / "scripts/submit_meropenem_hpc.sh"), "--dry-run", "--skip-install", "--skip-preflight",
                          "--config", "none", "--out", str(tmp_path / "res"), "--notebooks", str(tmp_path / "nb")],
                         capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr
    assert "amr_tests" in out.stderr and "amr_identify" in out.stderr
    assert "--dependency=afterok:DRY_tests,afterany:DRY_identify" in out.stderr       # a timed-out search never blocks combine
    assert "--kill-on-invalid-dep=yes" in out.stderr and "Dry run" in out.stdout
    run = next(line.split("Run folder: ")[1].strip() for line in out.stdout.splitlines() if "Run folder: " in line)
    assert Path(run).parent == ROOT / "logs" / "meropenem" and (Path(run) / "analysis.toml").exists()
    shutil.rmtree(run)                                   # only this run's folder: other runs' logs stay


@pytest.mark.parametrize("site", M.SITES)
@pytest.mark.parametrize("model", ["M_base", "M0", "M1", "M4"])
def test_history_weights_are_valid_wherever_context_weights_are(site, model):
    cov = ("B", "C", "D", "W")
    graphs = [(), E.covariate_missingness_arrows(site),
              E.covariate_missingness_arrows(site) + [(f"R_{y}", f"R_{p}") for y in M.UPSTREAM for p in cov],
              E.covariate_missingness_arrows(site) + [("UR", f"R_{y}") for y in M.UPSTREAM],
              E.covariate_missingness_arrows(site) + [(a, f"R_{b}") for a in M.UPSTREAM for b in M.UPSTREAM if a != b]]
    for add in graphs:
        ctx = M.gated_recovery(model, site=site, add=add, covariate_weights="context").recovered
        hist = M.gated_recovery(model, site=site, add=add, covariate_weights="history").recovered
        assert hist or not ctx, add


def test_history_weights_survive_testing_driving_covariate_recording():
    add = E.covariate_missingness_arrows("stanford") + [(f"R_{y}", f"R_{p}") for y in M.UPSTREAM for p in ("B", "C", "D", "W")]
    assert not M.gated_recovery("M1", site="stanford", add=add, covariate_weights="context").recovered
    assert M.gated_recovery("M1", site="stanford", add=add, covariate_weights="history").recovered
