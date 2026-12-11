"""The audited ARMD E. coli files as a MissingDataModel data frame, in the node names of
amr/graphs.py.

    from amr_identifiability.amr import armd_frame
    df, absent = armd_frame("reports/audit/step05c1_v1/integrated_clinical_cohort.csv",
                            "reports/audit/step05c3d_v1/antibiotic_outcomes_provisional.csv",
                            upstream=["ceftriaxone"], downstream="meropenem", site="stanford", unknown="drop")

One row per eligible culture order (episode key: site, patient, encounter, order). Columns:

    I        source_site
    T        era: the year of order_time_jittered cut at `eras` (per site; default: the meropenem
             panel eras of the data summary, Section 4)
    G        age_category                          B   gender_source_code (NaN when null)
    D        adi_raw in quintile groups (NaN when missing)
    W        care_setting (NaN for an unavailable setting)
    A_rec    med_prior_90       H_rec   organism_prior_365      N_rec   nursing_prior_365
             (every value is coded from its audited status: an empty field or an unresolved record
             is unknown, never 0; only a measured "no" is 0. No imputation)
    C_rec    recorded prior comorbidity (1, 0 or unknown); the observation report exports diagnosis-specific values
    PR_rec   historical_resistance_prior_365 at Stanford only (it leaks the index culture at ECUH
             and UTSW, so it is absent there until it is rebuilt from days 1-365)
    Yj..., Yk  resistance (1 = R, 0 = S) from outcome_class; NaN when absent_sir; intermediates by
             `intermediate` ("missing" -> NaN by default, "nonresistant" -> 0); conflicts -> NaN

The outcome file's r_sir = 1 means *observed*; that convention is not used: missingness is NaN.

With `raw_root` (the folder holding armd/, armd_ecuh/, armd_utsw/), specimen S, record depth K
and prior resistance PR_rec come from the raw cohort files (armd_context): S from
culture_description; K as days since the patient's first culture order at the site, in bands;
PR_rec as an earlier E. coli culture, 1-365 days before, resistant to ceftriaxone, cefepime or a
carbapenem: the laboratory's own earlier results, so its provenance is clear at every site (the
audited historical-resistance table stays quarantined). Without `raw_root`, `absent` lists the
graph's observed nodes the files do not provide (S, K, and PR_rec outside Stanford);
MissingDataModel then treats them as latent, and identify() says what that implies.

The default unknown="keep" retains all cohort episodes, coded episode keys, partially
observed columns and per-drug eligibility/result classes. Use these columns to
distinguish ineligible opportunities from missing results before fitting a model.
unknown="drop" requests a model-fitting restriction to
joint drug eligibility, usable context and complete included covariates. That mode
can omit a covariate if a site's unknown fraction exceeds latent_share.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

KEY = ["source_site", "anon_id", "pat_enc_csn_id_coded", "order_proc_id_coded"]
# the audited status column of each node (amr/observation.py classifies the statuses)
STATUS = {"G": "age_category_status", "B": "gender_source_code_status", "W": "care_setting_status", "D": "adi_raw_status",
          "A_rec": "med_status", "H_rec": "organism_status", "N_rec": "nursing_status", "C_rec": "comorbidity_status"}
OBSERVED_WITH_STATUS = ("G", "B", "W", "A_rec", "H_rec", "N_rec", "C_rec")
MEROPENEM_ERAS = {"stanford": [2017], "ecuh": [2020], "utsw": [2012]}


def armd_frame(cohort_csv, outcomes_csv, upstream: Sequence[str] = ("ceftriaxone",), downstream: str = "meropenem",
               site: str | None = None, eras: Mapping[str, Sequence[int]] | None = None,
               intermediate: str = "missing", raw_root=None, cluster: bool = False, unknown: str = "keep",
               latent_share: float = 0.5, pathogen=None, prior_drugs=None):
    import duckdb
    import pandas as pd

    from amr_identifiability.amr.observation import STATUS_KIND, comorbidity_status

    # keep preserves the audit population and raw outcome classes; drop restricts
    # model fitting to joint eligibility before complete-covariate selection.
    if intermediate not in ("nonresistant", "missing"):
        raise ValueError('intermediate must be "nonresistant" or "missing"')
    if unknown not in ("drop", "keep"):
        raise ValueError('unknown must be "drop" or "keep"')
    calendar_only = eras is None and pathogen is not None and pathogen.name != "Escherichia coli"
    eras = dict(eras or MEROPENEM_ERAS)
    # every connection is closed here: DuckDB segfaults when one is left to the interpreter's
    # finaliser (seen as exit code 139 after a full test run)
    con = duckdb.connect()
    where = "WHERE source_site = ?" if site else ""
    drugs = list(upstream) + [downstream]
    from .opportunities import load_opportunities, validate_cohort

    if len(set(drugs)) != len(drugs):
        raise ValueError("Each selected antibiotic must be distinct")
    try:
        c = con.execute(f"SELECT * FROM read_csv(?, all_varchar=true) {where}", [str(cohort_csv), *([site] if site else [])]).df()
        validate_cohort(c, [site] if site else [])
        load_opportunities(con, outcomes_csv, c, drugs)
        o = con.execute("SELECT * FROM eligible").df()
    finally:
        con.close()
    code = {"s": 0.0, "r": 1.0, "i": 0.0 if intermediate == "nonresistant" else np.nan}
    names = ["Yj"] if len(upstream) == 1 else [f"Yj{i}" for i in range(1, len(upstream) + 1)]
    variables = names + ["Yk"]
    wide = o.pivot(index=KEY, columns="antibiotic", values="outcome_class").reindex(columns=drugs)
    wide.columns = variables
    df = c.merge(wide.reset_index(), on=KEY, how="left", validate="one_to_one")
    num = lambda s: pd.to_numeric(s, errors="coerce")  # noqa: E731
    out = pd.DataFrame({"I": df["source_site"]})
    if unknown == "keep":
        for key in KEY:
            out[key] = df[key]
    year = num(df["order_time_jittered"].str[:4])
    out["T"] = [int(np.searchsorted(eras.get(s, []), y, side="right")) if np.isfinite(y) else np.nan for s, y in zip(df["source_site"], year)]
    if calendar_only:
        out["T"] = year
    out["G"] = df["age_category"].str.replace(" years", "", regex=False)
    out["B"] = df["gender_source_code"].replace("", np.nan)
    adi = num(df["adi_raw"])
    out["D"] = np.where(adi.notna(), np.ceil(adi.clip(1, 100) / 20), np.nan)
    out["W"] = df["care_setting"].replace("", np.nan)
    out["A_rec"] = num(df["med_prior_90"])
    out["H_rec"] = num(df["organism_prior_365"])
    out["N_rec"] = num(df["nursing_prior_365"])
    out["C_rec"] = num(df["comorbidity_prior_ever"])
    # no imputation: a value is known only when its status says so. An empty field, or a record that
    # cannot be placed before the culture (no date, no label), is unknown (NaN), never 0; only a
    # measured "no" (no qualifying record) is 0
    if "comorbidity_status" in df:
        df["comorbidity_status"] = comorbidity_status(df)
    for v, scol in STATUS.items():
        if scol in df:
            known = df[scol].map(lambda st: STATUS_KIND.get(st, "other") in ("value", "absent")).to_numpy()
            out.loc[~known, v] = np.nan
    stanford = df["source_site"] == "stanford"
    legacy_history = pathogen is None or pathogen.name == "Escherichia coli"
    out["PR_rec"] = np.where(stanford & legacy_history, num(df["historical_resistance_prior_365"]), np.nan)
    for y in names + ["Yk"]:
        out[y + "_eligible"] = df[y].notna()
        out[y + "_result_class"] = df[y].fillna("ineligible")
        out[y] = df[y].map(code)
    absent = {"S": "specimen is not in the audited cohort file (add it from the culture description)",
              "K": "record depth is not constructed yet (docs/m_graph_design.md, Section 10)"}
    if raw_root is None and not legacy_history:
        absent["PR_rec"] = "Raw cultures are required for pathogen-specific prior resistance"
    if raw_root is not None:
        # specimen, record depth and prior resistance from the raw cohort files (armd_context)
        sites = [site] if site else sorted(df["source_site"].unique())
        ctx = pd.concat([armd_context(raw_root, s, pathogen, prior_drugs) for s in sites], ignore_index=True)
        m = df[KEY].merge(ctx, on=KEY, how="left", indicator=True, validate="one_to_one")
        out["S"], out["K"] = m["S"].to_numpy(), m["K"].to_numpy()
        out["PR_rec"] = m["PR_rec"].to_numpy()
        absent = {}
        found = (m["_merge"] == "both").to_numpy()
        if (~found).sum():
            absent["episodes"] = f"{int((~found).sum())} episodes without a matching raw order"
        other = found & out["S"].isna().to_numpy()
        if other.sum():
            absent["S"] = (f"{int(other.sum())} episodes with a specimen other than urine, blood or respiratory "
                           "have unknown S")
        no_time = found & out["K"].isna().to_numpy()
        if no_time.sum():
            absent["K"] = f"{int(no_time.sum())} episodes whose order has no usable time have unknown record depth"
    if cluster:
        out["anon_id"] = df["anon_id"].to_numpy()
    if raw_root is not None and unknown == "drop":
        out = out[out["S"].notna() & out["K"].notna()]
    # nodes the graph treats as fully observed: not measured at a site -> latent (left out);
    # otherwise episodes with an unknown value are dropped (a stated population restriction) or kept
    # as NaN (unknown="keep": give the node an indicator R_X in the graph)
    tracked = OBSERVED_WITH_STATUS + (("PR_rec",) if raw_root is not None else ())
    if unknown == "drop":
        eligible = out[[y + "_eligible" for y in variables]].all(axis=1)
        if not eligible.all():
            absent["eligibility"] = f"{int((~eligible).sum())} episodes outside joint drug eligibility were dropped"
            out = out[eligible]
    for v in (tracked if unknown == "drop" else ()):
        share = out.groupby("I")[v].apply(lambda x: x.isna().mean())
        bad = share[share > latent_share]
        if len(bad):
            out = out.drop(columns=[v])
            absent[v] = ("high missingness at " + ", ".join(f"{s} ({x:.0%} unknown)" for s, x in bad.items())
                         + ": left out, so the model treats it as latent")
    if unknown == "drop":
        for v in tracked:
            if v in out and out[v].isna().any():
                n = int(out[v].isna().sum())
                out = out[out[v].notna()]
                absent[v] = f"{n} episodes with an unknown {v} were dropped (a population restriction, not imputation)"
    out = out.reset_index(drop=True)
    if unknown == "drop" and raw_root is None and (out["I"] != "stanford").any():
        # fully observed in the graph, so it cannot be partly missing: analyse sites separately, or
        # rebuild it from days 1-365 at ECUH and UTSW
        out = out.drop(columns=["PR_rec"])
        absent["PR_rec"] = "prior resistance leaks the index culture outside Stanford; rebuild it from days 1-365"
    return out, absent


# ---------------------------------------------------------------------- specimen, record depth, prior resistance

RAW_COHORT = {"stanford": ("armd/microbiology_cultures_cohort.csv", "order_time_jittered_utc"),
              "ecuh": ("armd_ecuh/00_microbiology_cultures_cohort.csv", "order_time_jittered"),
              "utsw": ("armd_utsw/microbiology_cultures_cohort.csv", "order_time_jittered")}
ECOLI_RE = r"^(esbl\s+)?(escherichia\s+coli|e\.\s*coli)(\W|$)"
PRIOR_DRUGS = ("ceftriaxone", "cefepime", "meropenem", "ertapenem", "imipenem")
DEPTH_BANDS = (1, 366, 1826)          # days: 0 = first culture; 1-365; 366-1825; 1826 or more


def armd_context(raw_root, site: str, pathogen=None, prior_drugs=None):
    """Per culture order of one site, from the raw cohort file (one row per order):

        S        specimen: Urine, Blood or Respiratory (culture_description)
        K        record depth: days since the patient's first culture order at the site, banded
                 0 (first culture), 1 (1-365 days), 2 (366-1825), 3 (1826 or more)
        PR_rec   1 when an earlier E. coli culture of the patient, 1-365 days before, was resistant
                 to ceftriaxone, cefepime or a carbapenem (the laboratory's own earlier results;
                 same-day results excluded); 0 when no resistant result falls in the window; unknown
                 (NaN) when the order has no usable time, or when no placed result is resistant but
                 a resistant result of another order has no usable time (no imputation)

    Jittered dates are shifted per patient, so differences within a patient are exact.
    """
    import duckdb
    from pathlib import Path

    rel, tcol = RAW_COHORT[site]
    f = str(Path(raw_root) / rel)
    history_drugs = [d.lower() for d in (prior_drugs or PRIOR_DRUGS)]
    from .pathogens import Pathogen

    target = pathogen or Pathogen.parse("Escherichia coli")
    pattern = target.pattern
    if target.name == "Escherichia coli":
        pattern = "(" + ECOLI_RE + ")|(" + pattern + ")"
    view = f"""CREATE TEMP VIEW c AS SELECT anon_id, pat_enc_csn_id_coded, order_proc_id_coded,
                    TRY_CAST({tcol} AS TIMESTAMPTZ) AS t, upper(trim(culture_description)) AS spec,
                    lower(trim(organism)) AS organism, antibiotic, susceptibility
                    FROM raw_cultures"""
    q = f"""
    WITH orders AS (
        SELECT anon_id, pat_enc_csn_id_coded, order_proc_id_coded, min(t) AS t, any_value(spec) AS spec
        FROM c GROUP BY 1, 2, 3),
    first AS (SELECT anon_id, min(t) AS first_t FROM orders GROUP BY 1),
    res AS (SELECT DISTINCT anon_id, order_proc_id_coded, t FROM c
            WHERE susceptibility = 'Resistant' AND regexp_matches(organism, ?) AND EXISTS
                (SELECT 1 FROM unnest(?) AS panel(drug) WHERE contains(lower(antibiotic), panel.drug))),
    prior AS (
        SELECT o.anon_id, o.pat_enc_csn_id_coded, o.order_proc_id_coded, 1 AS pr
        FROM orders o JOIN res r ON r.anon_id = o.anon_id AND r.order_proc_id_coded <> o.order_proc_id_coded
        WHERE date_diff('day', r.t, o.t) BETWEEN 1 AND 365
        GROUP BY 1, 2, 3),
    -- a resistant result of another order with no usable time might fall in the window: unknown
    unplaced AS (
        SELECT o.anon_id, o.pat_enc_csn_id_coded, o.order_proc_id_coded, 1 AS u
        FROM orders o JOIN res r ON r.anon_id = o.anon_id AND r.order_proc_id_coded <> o.order_proc_id_coded
        WHERE r.t IS NULL
        GROUP BY 1, 2, 3)
    SELECT o.anon_id, o.pat_enc_csn_id_coded, o.order_proc_id_coded, o.spec,
           date_diff('day', f.first_t, o.t) AS depth_days,
           CASE WHEN o.t IS NULL THEN NULL          -- the order itself cannot be placed in time
                WHEN p.pr IS NOT NULL THEN 1        -- a placed resistant result in days 1-365
                WHEN u.u IS NOT NULL THEN NULL      -- none placed, but an unplaced one exists
                ELSE 0 END AS pr                    -- a measured no: no resistant result in the window
    FROM orders o JOIN first f USING (anon_id)
    LEFT JOIN prior p USING (anon_id, pat_enc_csn_id_coded, order_proc_id_coded)
    LEFT JOIN unplaced u USING (anon_id, pat_enc_csn_id_coded, order_proc_id_coded)"""
    con = duckdb.connect()
    try:
        con.read_csv(f, all_varchar=True, quotechar='"', escapechar='"').create_view("raw_cultures")
        con.execute(view)
        d = con.execute(q, [pattern, history_drugs]).df()
    finally:
        con.close()
    d["source_site"] = site
    d["S"] = d["spec"].map({"URINE": "Urine", "BLOOD": "Blood", "RESPIRATORY": "Respiratory"})
    days = d["depth_days"].astype(float)
    d["K"] = np.where(days.isna(), np.nan, np.searchsorted(DEPTH_BANDS, days.fillna(0), side="right"))
    d["PR_rec"] = d["pr"].astype(float)
    return d[KEY + ["S", "K", "PR_rec"]]
