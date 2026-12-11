"""The meropenem model family: the graphs equal the supplied files, and the gated recovery formula
equals the exact truth on small models enumerated here, independently of the identification engine."""

import itertools
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest

from mgraph_explorer.io import as_mgraph
from amr_identifiability.amr import meropenem as M
from mgraph_explorer.io.dagitty import parse_dagitty

ROOT = Path(__file__).resolve().parents[1]
needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")


def test_comments_are_ignored_but_not_inside_labels():
    g = parse_dagitty('dag {\n# a comment -> ignored\nA [label="Item #1"] # trailing\nA -> B # A -> C\n}')
    assert set(g.edges) == {("A", "B")}


DRAFTS = ROOT / "m_DAG" / "meropenem" / "drafts"


@pytest.mark.parametrize("model", M.MODELS)
def test_spec_equals_the_supplied_file(model):
    drawn, built = as_mgraph((DRAFTS / f"{model}.txt").read_text()), M.build(model, context="as_drawn")
    assert drawn.edges == built.edges and drawn.nodes == built.nodes and drawn.latent == built.latent


def test_annotated_m1_is_m1():
    # Ms.txt is M1 with longer comments
    a, b = as_mgraph((DRAFTS / "Ms.txt").read_text()), as_mgraph((DRAFTS / "M1.txt").read_text())
    assert a.edges == b.edges and a.nodes == b.nodes and a.latent == b.latent


@pytest.mark.parametrize("model", M.MODELS)
@pytest.mark.parametrize("site", [None, *M.SITES])
def test_analysis_graphs_are_valid_m_graphs(model, site):
    g = M.build(model, site=site)
    assert g.validate() == []
    assert not g.is_d_separated("I", "D", set()), "the context must not be claimed independent"
    assert ("N" in g.latent) == (site in M.N_UNMEASURED_AT)
    assert ("C" in g.partially_observed) == (site is not None)


@pytest.mark.parametrize("model, expected", [("M_base", True), ("M0", True), ("M1", True), ("M2", False), ("M3", False), ("M4", True)])
def test_gated_formula_conditions(model, expected):
    assert M.gated_recovery(model).recovered is expected
    assert M.gated_recovery(model, site="stanford").recovered is expected
    assert M.gated_recovery(model, site="ecuh").recovered is False      # N is unmeasured


def test_what_restores_recovery_where_n_is_unmeasured():
    no_n_to_rm = [("N", "R_YM")]
    for m in ("M_base", "M0", "M1"):
        assert M.gated_recovery(m, site="utsw", remove=no_n_to_rm).recovered
    # with shared workflow, conditioning on upstream availability opens N -> R_Yj <- UW -> R_YM
    assert not M.gated_recovery("M4", site="utsw", remove=no_n_to_rm).recovered
    both = no_n_to_rm + [("N", f"R_{y}") for y in M.UPSTREAM]
    assert M.gated_recovery("M4", site="utsw", remove=both).recovered


@pytest.mark.parametrize("model", M.MODELS)
@pytest.mark.parametrize("site", [None, *M.SITES])
def test_primary_models_keep_every_drawn_arrow(model, site):
    """Corrections add context arrows and change measurement roles; they never delete a candidate mechanism."""
    assert M.build(model, context="as_drawn").edges <= M.build(model, site=site).edges
    assert ("N", "R_YM") in M.build(model, site=site).edges
    assert ("N", "R_YM") not in M.build(model, site=site, remove=M.RESTRICTION).edges


# ---------------------------------------------------------------------- exact enumeration


def bern(rng, shape):
    return rng.uniform(0.08, 0.92, shape)


def exact_law(mechanism, seed):
    """The joint law of a small model: context c, partly observed covariate p, shared biology u,
    two upstream drugs y1, y2, target ym, indicators rp, r1, r2, rm (1 = missing)."""
    rng = np.random.default_rng(seed)
    p_c, p_u, p_extra = bern(rng, ()), bern(rng, ()), bern(rng, ())
    p_p = bern(rng, 2)
    p_y1, p_y2 = bern(rng, (2, 2, 2)), bern(rng, (2, 2, 2))
    p_ym = bern(rng, (2, 2, 2, 2))                 # c, p, u, extra (UC)
    p_rp = bern(rng, 2)
    p_r1, p_r2 = bern(rng, (2, 2, 2)), bern(rng, (2, 2, 2))   # c, p, extra (UW)
    p_rm = bern(rng, (2, 2, 2, 2, 2, 2, 2, 2))     # c, p, r1, r2, t1, t2, extra, ym
    f = lambda q, v: q if v else 1 - q             # noqa: E731
    uses_extra = mechanism in ("M2", "M4")
    law = {}
    for c, p, u, e, y1, y2, ym, rp, r1, r2, rm in itertools.product((0, 1), repeat=11):
        if e and not uses_extra:
            continue
        pe = f(p_extra, e) if uses_extra else 1.0
        if mechanism == "M_base":
            a, b = 0, 0
            k1, k2 = 0, 0
        elif mechanism == "M0":
            a, b, k1, k2 = r1, r2, 0, 0
        elif mechanism == "M1_envelope":                # a missing result can still act
            a, b, k1, k2 = r1, r2, y1, y2
        else:                                           # the gate: only a recorded result acts
            a, b, k1, k2 = r1, r2, (1 - r1) * y1, (1 - r2) * y2
        ec = e if mechanism == "M2" else 0              # UC -> YM, R_YM
        ew = e if mechanism == "M4" else 0              # UW -> all indicators
        erm = ec or ew
        q_rm = p_rm[c, p, a, b, k1, k2, erm, ym if mechanism == "M3" else 0]
        prob = (f(p_c, c) * f(p_p[c], p) * f(p_u, u) * pe * f(p_y1[c, p, u], y1) * f(p_y2[c, p, u], y2)
                * f(p_ym[c, p, u, ec], ym) * f(p_rp[c], rp) * f(p_r1[c, p, ew], r1) * f(p_r2[c, p, ew], r2) * f(q_rm, rm))
        law[(c, p, y1, y2, ym, rp, r1, r2, rm)] = law.get((c, p, y1, y2, ym, rp, r1, r2, rm), 0.0) + prob
    return law


def observed_law(law):
    """Only what a dataset shows: a missing value is None."""
    out = defaultdict(float)
    for (c, p, y1, y2, ym, rp, r1, r2, rm), q in law.items():
        out[(c, None if rp else p, rp, None if r1 else y1, r1, None if r2 else y2, r2, None if rm else ym, rm)] += q
    return out


def gated_functional(obs):
    """sum_c P(c) sum_{p,v,l} P(p*, v, l | c, R_P = 0) P(YM* = 1 | c, p*, v, l, R_YM = 0, R_P = 0)."""
    trig = lambda y: 1 if y == 1 else 0                 # noqa: E731
    pc, c0, cell, rec, res = defaultdict(float), defaultdict(float), defaultdict(float), defaultdict(float), defaultdict(float)
    for (c, p, rp, y1, r1, y2, r2, ym, rm), q in obs.items():
        pc[c] += q
        if rp:
            continue
        key = (c, p, r1, r2, trig(y1), trig(y2))
        c0[c] += q
        cell[key] += q
        if not rm:
            rec[key] += q
            res[key] += q * (ym == 1)
    return sum(pc[k[0]] * cell[k] / c0[k[0]] * res[k] / rec[k] for k in cell)


def envelope_functional(obs):
    """sum P(c) P(p* | c, R_P = 0) P(y* | c, p*, R_up = 0, R_P = 0) P(YM* = 1 | c, p*, y*, all R = 0)."""
    pc, a, b, d, e, f = (defaultdict(float) for _ in range(6))
    for (c, p, rp, y1, r1, y2, r2, ym, rm), q in obs.items():
        pc[c] += q
        if rp:
            continue
        a[c] += q
        b[(c, p)] += q
        if r1 or r2:
            continue
        d[(c, p)] += q
        e[(c, p, y1, y2)] += q
    for (c, p, rp, y1, r1, y2, r2, ym, rm), q in obs.items():
        if not (rp or r1 or r2 or rm):
            f[(c, p, y1, y2, ym)] += q
    total = 0.0
    for (c, p, y1, y2), q in e.items():
        hit, seen = f.get((c, p, y1, y2, 1), 0.0), f.get((c, p, y1, y2, 1), 0.0) + f.get((c, p, y1, y2, 0), 0.0)
        total += pc[c] * b[(c, p)] / a[c] * q / d[(c, p)] * hit / seen
    return total


def truth(law):
    return sum(q for k, q in law.items() if k[4] == 1)


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("mechanism", ["M_base", "M0", "M1", "M4"])
def test_gated_formula_equals_the_truth(mechanism, seed):
    law = exact_law(mechanism, seed)
    assert sum(law.values()) == pytest.approx(1.0)
    assert gated_functional(observed_law(law)) == pytest.approx(truth(law), abs=1e-10)


@pytest.mark.parametrize("mechanism", ["M2", "M3", "M1_envelope"])
def test_gated_formula_fails_when_its_assumptions_fail(mechanism):
    gaps = [abs(gated_functional(observed_law(exact_law(mechanism, s))) - truth(exact_law(mechanism, s))) for s in range(8)]
    assert max(gaps) > 1e-3


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("mechanism", ["M1_envelope", "M1", "M4"])
def test_five_drug_complete_case_formula_holds_on_the_envelope(mechanism, seed):
    law = exact_law(mechanism, seed)
    assert envelope_functional(observed_law(law)) == pytest.approx(truth(law), abs=1e-10)


@needs_node
@pytest.mark.parametrize("text", ["YM -> R_YM\nYM", "dag { UC [latent]\nUC -> YM\nUC -> R_YM }"])
def test_non_identification_witness_embeds_in_m2_and_m3(text):
    """A witness on the sub-model with every other arrow switched off is a witness for M2, M3."""
    from mgraph_explorer.identification.witness import counterexample

    w = counterexample(as_mgraph(text), ["YM"])
    assert w.found and np.max(np.abs(w.model_a.observed().probs - w.model_b.observed().probs)) < 1e-8
    assert max(abs(w.truth_a[k] - w.truth_b[k]) for k in w.truth_a) >= 0.02


# ---------------------------------------------------------------------- the framework against the data

RECOVERY = ROOT / "data/analysis/ecoli_recovery_input.csv"
COHORT = ROOT / "reports/audit/step05c1_v1/integrated_clinical_cohort.csv"
FRAMEWORK = ROOT / "docs/meropenem_framework.tex"
local_data = pytest.mark.skipif(not (RECOVERY.exists() and COHORT.exists() and FRAMEWORK.exists()),
                                reason="ARMD files and the framework document are local only")


@local_data
def test_comorbidity_unknowns_reconcile_across_status_export_and_framework():
    """Unknown C = unknown start + unlabelled possibly prior record, never a stored 0."""
    import duckdb
    import pandas as pd

    from amr_identifiability.amr.observation import STATUS_KIND, comorbidity_status

    con = duckdb.connect()
    try:
        c = con.execute(f"""SELECT source_site, comorbidity_status, comorbidity_blank_diagnosis_present
                            FROM read_csv('{COHORT}', all_varchar=true)""").df()
        exported = con.execute(f"""SELECT hospital, count(*) n, sum(R_any_prior_comorbidity)::BIGINT n_unknown
                                   FROM read_csv('{RECOVERY}') GROUP BY 1""").df().set_index("hospital")
    finally:
        con.close()
    c["status"] = comorbidity_status(c)
    assert set(c["status"].map(STATUS_KIND)) == {"value", "absent", "unresolved"}
    by_status = pd.crosstab(c["source_site"], c["status"])
    expected = {"stanford": (0, 334), "ecuh": (0, 3377), "utsw": (918, 3169)}
    text = FRAMEWORK.read_text()
    for site, (start, label) in expected.items():
        assert by_status.loc[site].get("unknown_start_only", 0) == start
        assert by_status.loc[site, "unresolved_prior_label"] == label
        assert exported.loc[site, "n_unknown"] == start + label
        assert f"{100 * (start + label) / exported.loc[site, 'n']:.2f}\\%" in text


@local_data
def test_framework_site_table_uses_the_unique_result_contract():
    import duckdb

    con = duckdb.connect()
    try:
        rows = con.execute(f"""SELECT hospital, count(*),
              100.0 * avg((meropenem IS NOT NULL)::INT),
              100.0 * avg((meropenem IS NOT NULL)::INT) FILTER (WHERE ceftriaxone = 'R'),
              100.0 * avg((meropenem IS NOT NULL)::INT) FILTER (WHERE ceftriaxone = 'S')
              FROM read_csv('{RECOVERY}') GROUP BY 1""").fetchall()
    finally:
        con.close()
    names = {"stanford": "Stanford", "ecuh": "ECUH", "utsw": "UTSW"}
    text = FRAMEWORK.read_text()
    for site, n, recorded, resistant, susceptible in rows:
        assert f"{names[site]} &{n:,}&{recorded:.2f}\\%&{resistant:.2f}\\%&{susceptible:.2f}\\%" in text


# ---------------------------------------------------------------------- the gated estimator

from amr_identifiability.amr import meropenem_estimation as E  # noqa: E402


def synthetic_table(n=4000, seed=0, risk=0.2, gate=True):
    """A table in the recovery-input schema where meropenem reporting follows a recorded ceftriaxone R."""
    import pandas as pd

    rng = np.random.default_rng(seed)
    site = np.array(M.SITES)[rng.integers(0, 3, n)]
    u = rng.random(n) < 0.3
    ctx = (rng.random(n) < 0.15 + 0.5 * u).astype(int)
    ym = rng.random(n) < risk * (0.3 + 1.4 * u)
    r_ctx = rng.random(n) < 0.3
    observed_r = (~r_ctx) & (ctx == 1)
    driver = observed_r if gate else (ctx == 1)
    r_ym = rng.random(n) >= np.where(driver, 0.95, 0.35)
    df = pd.DataFrame({"hospital": site, "patient_id": np.arange(n), "encounter_id": np.arange(n), "culture_order_id": np.arange(n),
                       "culture_year": 2020 + rng.integers(0, 2, n), "specimen": "Urine", "age_band": "45-54", "sex_code": 0.0, "R_sex_code": 0,
                       "adi": 50.0, "R_adi": 0, "care_setting": "inpatient", "R_care_setting": 0, "prior_antibiotic_90d": 0,
                       "R_prior_antibiotic_90d": 0, "prior_resistance_365d": 0, "R_prior_resistance_365d": 0, "prior_nursing_365d": 0.0,
                       "R_prior_nursing_365d": 0, "any_prior_comorbidity": 1.0, "R_any_prior_comorbidity": 0})
    for drug in ("ceftriaxone", "cefazolin", "cefepime", "ceftazidime", "meropenem"):
        df[f"eligible_{drug}"], df[drug], df[f"R_{drug}"] = 1, "S", 0.0
    df["ceftriaxone"] = np.where(r_ctx, None, np.where(ctx == 1, "R", "S"))
    df["R_ceftriaxone"] = r_ctx.astype(float)
    df["meropenem"] = np.where(r_ym, None, np.where(ym, "R", "S"))
    df["R_meropenem"] = r_ym.astype(float)
    return df, float(ym.mean()), site, ym


@pytest.mark.parametrize("change, message", [
    (lambda d: d.__setitem__("eligible_ceftazidime", 2), "not 0 or 1"),
    (lambda d: d.loc.__setitem__((0, "R_meropenem"), 1.0), "missing but has a value"),
    (lambda d: (d.loc.__setitem__((0, "eligible_cefepime"), 0)), "ineligible but has a value"),
    (lambda d: d.loc.__setitem__((1, "patient_id"), d.loc[0, "patient_id"]) or d.loc.__setitem__((1, "encounter_id"), d.loc[0, "encounter_id"])
     or d.loc.__setitem__((1, "culture_order_id"), d.loc[0, "culture_order_id"]) or d.loc.__setitem__((1, "hospital"), d.loc[0, "hospital"]), "duplicated"),
])
def test_contract_violations_stop_the_analysis(change, message):
    df, *_ = synthetic_table(50)
    df["meropenem"] = "S"
    df["R_meropenem"] = 0.0
    change(df)
    with pytest.raises(E.ContractError, match=message):
        E.validate_contract(df)


def test_three_upstream_states_and_the_trigger():
    state = E.upstream_state([0, 1, 1, 1, 1], [None, None, "S", "I", "R"], [None, 1, 0, 0, 0])
    assert state.tolist() == [E.INELIGIBLE, E.MISSING, E.NOT_RESISTANT, E.NOT_RESISTANT, E.RESISTANT]
    df, *_ = synthetic_table(300)
    df.loc[:9, "eligible_ceftazidime"], df.loc[:9, "ceftazidime"], df.loc[:9, "R_ceftazidime"] = 0, None, np.nan
    frame = E.prepare(df)
    assert set(frame.loc[frame.index[:10], "state_YCAZ"]) == {E.INELIGIBLE} and frame.loc[frame.index[:10], "L_YCAZ"].sum() == 0
    missing = df["R_ceftriaxone"].eq(1).to_numpy()
    assert frame["L_YCTX"].to_numpy()[missing].sum() == 0
    assert (frame["L_YCTX"].to_numpy() == df["ceftriaxone"].eq("R").to_numpy()).all()


def test_no_point_estimate_without_a_verified_formula():
    df, *_ = synthetic_table(1500)
    f = E.prepare(df)
    for model, site, spec in [("M2", "stanford", "primary"), ("M3", "stanford", "primary"), ("M1", "ecuh", "primary"), ("M4", "utsw", "restricted")]:
        r = E.estimate_site(f, site, model, spec)
        assert r.status == "bounds only" and r.theta is None and r.bound_low <= r.bound_high
    assert E.estimate_site(f, "stanford", "M1").status == "point estimate"
    assert E.estimate_site(f, "ecuh", "M1", "restricted").status == "point estimate"


def _population_frame(mechanism, seed):
    """An enumerated law as a weighted table: the estimator with saturated propensities must equal the truth."""
    import pandas as pd

    law = exact_law(mechanism, seed)
    rows, weights = [], []
    for (c, p, y1, y2, ym, rp, r1, r2, rm), q in law.items():
        state = lambda y, r: E.MISSING if r else (E.RESISTANT if y else E.NOT_RESISTANT)  # noqa: E731
        rows.append({"hospital": "stanford", "patient_id": len(rows), "T": str(c), "S": "u", "G": "a", "A": "0", "H": "0", "N": 0.0,
                     "B": 0.0, "D": np.nan if rp else float(p), "W": "w", "C": 1.0, "R_P": rp,
                     "state_YCTX": state(y1, r1), "state_YCFZ": state(y2, r2), "state_YFEP": E.NOT_RESISTANT, "state_YCAZ": E.NOT_RESISTANT,
                     "avail_YCTX": E.MISSING if r1 else "recorded", "avail_YCFZ": E.MISSING if r2 else "recorded",
                     "avail_YFEP": "recorded", "avail_YCAZ": "recorded", "R_Y": rm, "Y": 0 if rm else ym})
        weights.append(q)
    return pd.DataFrame(rows), np.array(weights), truth(law)


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("mechanism, model", [("M_base", "M_base"), ("M0", "M0"), ("M1", "M1"), ("M4", "M4")])
def test_estimator_equals_the_truth_on_the_exact_law(mechanism, model, seed):
    frame, weights, theta = _population_frame(mechanism, seed)
    r = E.estimate_site(frame, "stanford", model, propensity="saturated", min_propensity=1e-9, frame_weights=weights)
    assert r.status == "point estimate" and r.outside_support == 0
    assert r.theta == pytest.approx(theta, abs=1e-9)


def test_bounds_are_sharp_and_pool_by_eligible_episodes():
    df, *_ = synthetic_table(3000)
    f = E.prepare(df)
    batch = [E.estimate_site(f, s, "M1", "primary") for s in M.SITES]
    for r in batch:
        x = f[f.hospital == r.site]
        assert r.bound_low == pytest.approx(x.Y.mean()) and r.bound_high == pytest.approx((x.Y + x.R_Y).mean())
    p = E.pooled(batch)
    assert p["status"] == "bounds only" and p["theta"] is None              # ECUH and UTSW have no formula
    assert p["bound_low"] == pytest.approx(f.Y.mean()) and p["bound_high"] == pytest.approx((f.Y + f.R_Y).mean())
    q = E.pooled([E.estimate_site(f, s, "M1", "restricted") for s in M.SITES])
    assert q["status"] == "point estimate"


def test_sensitivity_follows_the_framework_formula_and_is_not_falsely_flat():
    df, *_ = synthetic_table(6000, risk=0.002)
    df["culture_year"] = np.where(np.arange(len(df)) % 2 == 0, 2015, 2020)
    # routine from 2020: everything recorded; before it, half the results are missing and none is resistant
    late = df["culture_year"].eq(2020)
    df.loc[late & df["R_meropenem"].eq(1), "meropenem"] = "S"
    df.loc[late, "R_meropenem"] = 0.0
    early_recorded = (~late) & df["R_meropenem"].eq(0)
    df.loc[early_recorded, "meropenem"] = "S"
    f = E.prepare(df)
    x = f[f.hospital == "stanford"]
    assert E.routine_start(x) == 2020
    curve = E.sensitivity(f, "stanford")
    values = [c["theta"] for c in curve]
    assert values == sorted(values) and values[-1] > 2 * values[3], "a stratum with no resistance must still respond to the tilt"
    assert all(c["ci_low"] <= c["theta"] <= c["ci_high"] for c in curve)
    z = (x["T"].astype(int) >= 2020).to_numpy(int) * 2 + (x[[f"L_{y}" for y in M.UPSTREAM]].sum(axis=1) > 0).to_numpy(int)
    n, r, k = (np.bincount(z, v, 4) for v in (np.ones(len(z)), (x.R_Y == 0).to_numpy(float), x.Y.to_numpy(float)))
    risk = (k + 0.5) / (r + 1)
    assert curve[3]["delta"] == 0 and curve[3]["theta"] == pytest.approx(np.sum(n / n.sum() * risk), abs=1e-12)


def test_period_summary_separates_routine_testing():
    df, *_ = synthetic_table(3000)
    df["culture_year"] = np.where(np.arange(len(df)) % 2 == 0, 2015, 2020)
    df.loc[df["culture_year"].eq(2020) & df["R_meropenem"].eq(1), "meropenem"] = "S"
    df.loc[df["culture_year"].eq(2020), "R_meropenem"] = 0.0
    rows = E.period_summary(E.prepare(df))
    assert {r["period"] for r in rows} == {"selective", "routine"}
    for r in rows:
        if r["period"] == "routine":
            assert r["bound_low"] == pytest.approx(r["bound_high"])


def test_gated_estimate_recovers_a_planted_truth_where_complete_cases_do_not():
    df, _, site, ym = synthetic_table(60000, seed=4)
    f = E.prepare(df)
    r = E.estimate_site(f, "stanford", "M1")
    truth_site = ym[site == "stanford"].mean()
    assert r.ci_low <= truth_site <= r.ci_high
    x = f[(f.hospital == "stanford") & (f.R_Y == 0)]
    assert abs(x.Y.mean() - truth_site) > 3 * (r.ci_high - r.ci_low) / 3.92


def test_public_rows_suppress_small_counts():
    df, *_ = synthetic_table(400, risk=0.02)
    f = E.prepare(df)
    rows = E.public_rows([E.estimate_site(f, s, "M1") for s in M.SITES], small_cell=11)
    for row in rows:
        if isinstance(row["n_resistant"], str):
            assert row["n_resistant"] == "<11" and str(row["bound_low"]).startswith("<")


def test_dosearch_outcomes_are_never_read_as_verdicts():
    from mgraph_explorer.adapters.dosearch import dosearch_outcome

    assert dosearch_outcome({"identifiable": True}, 10) == "identified"
    assert dosearch_outcome({"error": "The inputs imply a graph with more than 30 nodes."}, 10) == "size_limit"
    assert dosearch_outcome({"identifiable": False, "elapsed_ms": 10001}, 10) == "timeout"
    assert dosearch_outcome({"identifiable": False, "elapsed_ms": 50}, 10) == "search_exhausted"
    assert dosearch_outcome({"identifiable": False}, 10) == "timeout"


def test_context_arrows_cover_every_pair_and_do_not_change_verdicts():
    pairs = M.context_pairs()
    assert len(pairs) == 55 and sum(p["direction"] == "defended" for p in pairs) == 38
    defended = {(p["a"], p["b"]) for p in pairs if p["direction"] == "defended"}
    for order in M.alternative_orders(5):
        edges = M.build("M1", order=order).edges
        assert defended <= edges
        for model in M.MODELS:
            assert (M.gated_recovery(model, history=M.adjustment(model), order=order).recovered
                    == M.gated_recovery(model, history=M.adjustment(model)).recovered)


def test_rare_interval_reduces_to_the_exact_poisson_interval_with_equal_weights():
    from scipy.stats import chi2

    w, x = 1e-4, 7
    low, high = E.weighted_rare_interval(x * w, x * w ** 2, w)
    assert low == pytest.approx(w * chi2.ppf(0.025, 2 * x) / 2, rel=1e-9)
    assert high == pytest.approx(w * chi2.ppf(0.975, 2 * (x + 1)) / 2, rel=1e-9)
    assert E.weighted_rare_interval(0.0, 0.0, w) == (0.0, pytest.approx(w * chi2.ppf(0.975, 2) / 2, rel=1e-9))


def test_small_counts_cannot_be_recovered_by_subtraction():
    periods = [{"site": "stanford", "period": "selective", "first_routine_year": 2017, "years": "2007-2016", "n_eligible": 1000,
                "n_recorded": 200, "n_resistant": 2, "recorded_only": 0.01, "bound_low": 0.002, "bound_high": 0.802},
               {"site": "stanford", "period": "routine", "first_routine_year": 2017, "years": "2017-2024", "n_eligible": 2000,
                "n_recorded": 1999, "n_resistant": 15, "recorded_only": 15 / 1999, "bound_low": 0.0075, "bound_high": 0.008}]
    shown = E.public_periods(periods)
    # one hospital: its total is the public pooled total, so the other period must be hidden too
    assert [r["n_resistant"] for r in shown] == ["<11", ">=11"]
    assert shown[0]["bound_low_pct"].startswith("<") and shown[0]["recorded_only_pct"].startswith("<")
    assert float(shown[1]["bound_low_pct"]) != pytest.approx(0.75)


def test_an_upper_bound_is_never_displayed_below_its_value():
    assert E._pct_up(0.00233) == "0.24" and E._pct_up(0.0020) == "0.20" and E._pct_up(1.0) == "100.00"


def test_every_line_of_the_table_hides_two_cells_or_none():
    counts = {("a", "routine"): 20, ("a", "selective"): 4, ("a", "all"): 24, ("b", "routine"): 3, ("b", "selective"): 0, ("b", "all"): 3,
              ("c", "routine"): 30, ("c", "selective"): 6, ("c", "all"): 36}
    hidden = E.protected_cells(counts)
    assert {("a", "selective"), ("b", "routine"), ("b", "all"), ("c", "selective")} <= hidden
    assert ("a", "routine") not in hidden and ("c", "routine") not in hidden and ("pooled", "all") not in hidden
    names, periods = ("a", "b", "c", "pooled"), ("routine", "selective", "all")
    for line in [[(s, p) for p in periods] for s in names] + [[(s, p) for s in names] for p in periods]:
        assert sum(c in hidden for c in line) != 1


def _two_period_frame(n=6000, seed=1):
    df, *_ = synthetic_table(n, seed=seed, risk=0.1)
    df["culture_year"] = np.where(np.arange(n) % 2 == 0, 2015, 2020)
    late = df["culture_year"].eq(2020)
    df.loc[late & df["R_meropenem"].eq(1), "meropenem"] = "S"
    df.loc[late, "R_meropenem"] = 0.0
    return E.prepare(df)


def test_periods_partition_the_episodes_and_combine_to_all_years():
    f = _two_period_frame()
    parts = {p: E.estimate_site(f, "stanford", "M1", period=p, propensity="main") for p in E.PERIODS}
    assert parts["routine"].n_eligible + parts["selective"].n_eligible == parts["all"].n_eligible
    assert parts["routine"].n_resistant + parts["selective"].n_resistant == parts["all"].n_resistant
    n = parts["all"].n_eligible
    assert parts["all"].bound_low == pytest.approx(sum(parts[p].n_eligible / n * parts[p].bound_low for p in ("routine", "selective")))
    a, b = parts["routine"], parts["selective"]
    mass = [x.n_eligible / n * (1 - x.outside_support) for x in (a, b)]
    assert parts["all"].theta == pytest.approx((mass[0] * a.theta + mass[1] * b.theta) / sum(mass))


def test_a_laboratory_start_year_overrides_the_data():
    f = _two_period_frame()
    assert E.estimate_site(f, "stanford", "M1", period="routine", propensity="main").n_eligible == int(((f.hospital == "stanford") & (f["T"] == "2020")).sum())
    with pytest.raises(E.ContractError, match="no routine"):
        E.estimate_site(f, "stanford", "M1", period="routine", routine_starts={"stanford": 2030})


def test_report_never_shows_a_protected_value():
    f = _two_period_frame(1500)
    analysis = E.analyse(f, propensity="main")
    hidden = E.protected_cells({(r.site, r.period): r.n_resistant for r in analysis["results"]})
    rows = E.public_rows(analysis["results"], hidden=hidden)
    for r, d in zip(analysis["results"], rows):
        if 0 < r.n_resistant < E.SMALL_CELL:
            assert d["n_resistant"] == "<11" and d["theta"] is None and str(d["bound_low"]).startswith("<")
        elif (r.site, r.period) in hidden:
            assert d["n_resistant"] == ">=11"


def test_load_table_reads_renamed_columns(tmp_path):
    df, *_ = synthetic_table(60)
    path = tmp_path / "hospital.csv"
    df.rename(columns={"meropenem": "MEM_result", "culture_year": "year"}).to_csv(path, index=False)
    with pytest.raises(E.ContractError, match="meropenem: no column"):
        E.load_table(path)
    table = E.load_table(path, columns={"meropenem": "MEM_result", "culture_year": "year"})
    assert list(table.columns) == E.COLUMNS and E.validate_contract(table)
    with pytest.raises(E.ContractError, match="not standard"):
        E.load_table(path, columns={"MEM": "MEM_result"})
