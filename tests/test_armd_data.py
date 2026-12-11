"""The ARMD adapter on the real files (skipped where the raw and audited files are not present)."""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT.parent / "amr_cascade_platform/data/raw"
COHORT = ROOT / "reports/audit/step05c1_v1/integrated_clinical_cohort.csv"
OUTCOMES = ROOT / "reports/audit/step05c3d_v1/antibiotic_outcomes_provisional.csv"

pytestmark = pytest.mark.skipif(not (RAW.exists() and COHORT.exists() and OUTCOMES.exists()),
                                reason="ARMD raw and audited files are local only")


def test_context_columns_and_identification():
    from amr_identifiability.amr import armd_frame, build
    from mgraph_explorer.analysis.model import MissingDataModel, Status

    df, absent = armd_frame(COHORT, OUTCOMES, upstream=["ceftriaxone"], downstream="meropenem", site="utsw",
                            raw_root=RAW, cluster=True, unknown="drop")
    assert set(df["S"].unique()) <= {"Urine", "Blood", "Respiratory"}
    assert set(df["K"].unique()) <= {0, 1, 2, 3}
    assert set(df["PR_rec"].unique()) <= {0, 1}
    assert not {"S", "K", "PR_rec"} & set(absent)
    # nursing records at UTSW have no time offset: N_rec is not measured there, so it is left out
    # (latent), never coded 0; M1 then has a latent path between Yk and R_Yk
    assert "N_rec" not in df and "high missingness at utsw" in absent["N_rec"]
    m = MissingDataModel(df, build("M1", 1), target="Yk", given={"I": "utsw"}, cluster="anon_id")
    assert m.problems == [] and m.identify(time_limit=120).status is Status.NON_IDENTIFIED


def test_no_imputation_and_stanford_identification():
    from amr_identifiability.amr import armd_frame, build
    from mgraph_explorer.analysis.model import MissingDataModel, Status

    df, absent = armd_frame(COHORT, OUTCOMES, upstream=["ceftriaxone"], downstream="cefepime", site="stanford",
                            raw_root=RAW, cluster=True, unknown="drop")
    assert "N_rec" in df and "dropped" in absent["W"]
    for v in ("G", "W", "A_rec", "H_rec", "N_rec", "C_rec"):
        assert df[v].notna().all(), v          # unknown values were dropped, not filled
    kept, _ = armd_frame(COHORT, OUTCOMES, upstream=["ceftriaxone"], downstream="cefepime", site="stanford",
                         raw_root=RAW, unknown="keep")
    assert kept["W"].isna().sum() > 1000      # with unknown="keep" they stay unknown
    m = MissingDataModel(df, build("M1", 1), target="Yk", given={"I": "stanford"}, cluster="anon_id")
    assert m.problems == [] and m.identify(time_limit=120).status is Status.IDENTIFIED
