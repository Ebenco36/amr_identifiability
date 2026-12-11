#!/usr/bin/env python3
"""Aggregate summary of the audited E. coli cohort (stages 2-7), for defining the m-DAG.

Reads only the audited outputs:

    reports/audit/step02/eligible_opportunities.csv        eligible episode x antibiotic opportunities
    reports/audit/step05c1_v1/integrated_clinical_cohort.csv  one row per eligible episode
    reports/audit/step05c3d_v1/antibiotic_outcomes_provisional.csv  outcome classes

and writes aggregate tables only (counts and shares, no identifiers) to --out:

    cohort_by_site.csv            episodes, patients, episodes per patient
    episodes_by_site_year.csv     episodes by calendar year
    covariates_by_site.csv        every baseline / history variable: level, episodes, share
    ast_by_site_antibiotic.csv    eligible, observed S/I/R, S, I, R, conflict, % observed, % R among S/R
    ast_by_site_year.csv          the same for selected antibiotics by calendar year
    cascade_pair_observation.csv  P(downstream observed | upstream S or R) for selected pairs
    summary.md                    the main tables in Markdown

Cells are counts of episodes; small cells are not suppressed here, so check the data-use
agreement before sharing outside the team.

    uv run --with pandas --with duckdb python scripts/summarize_cohort.py --out reports/summary
"""

from __future__ import annotations

import argparse
from pathlib import Path

import duckdb
import pandas as pd

KEY = ["source_site", "anon_id", "pat_enc_csn_id_coded", "order_proc_id_coded"]
SITES = ["stanford", "ecuh", "utsw"]
FOCUS = ["ampicillin", "cefazolin", "ceftriaxone", "cefepime", "ciprofloxacin", "levofloxacin",
         "trimethoprim/sulfamethoxazole", "nitrofurantoin", "gentamicin", "piperacillin/tazobactam",
         "ertapenem", "meropenem"]
PAIRS = [("ceftriaxone", "meropenem"), ("ceftriaxone", "ertapenem"), ("ceftriaxone", "cefepime"),
         ("ampicillin", "ceftriaxone"), ("ciprofloxacin", "ceftriaxone"),
         ("trimethoprim/sulfamethoxazole", "ceftriaxone"), ("cefazolin", "ceftriaxone")]


def pct(a, b):
    return round(100 * a / b, 2) if b else None


def cohort_tables(path: Path) -> dict[str, pd.DataFrame]:
    c = pd.read_csv(path, dtype=str, keep_default_na=False)
    out = {}
    g = c.groupby("source_site")
    cohort = pd.DataFrame({"episodes": g.size(), "patients": g["anon_id"].nunique()})
    cohort["episodes_per_patient"] = (cohort["episodes"] / cohort["patients"]).round(2)
    cohort.loc["all"] = [len(c), c.groupby("source_site")["anon_id"].nunique().sum(), round(len(c) / c.groupby("source_site")["anon_id"].nunique().sum(), 2)]
    out["cohort_by_site"] = cohort.reindex(SITES + ["all"]).reset_index(names="site")

    c["year"] = c["order_time_jittered"].str[:4]
    out["episodes_by_site_year"] = c.groupby(["source_site", "year"]).size().rename("episodes").reset_index()

    rows = []

    def add(variable, values):
        for site in SITES:
            v = values[c["source_site"].eq(site)]
            n = len(v)
            for level, k in v.replace("", "<missing>").value_counts().sort_index().items():
                rows.append({"site": site, "variable": variable, "level": level, "episodes": int(k), "share_pct": pct(k, n)})

    add("age_category", c["age_category"])
    add("sex_source_code", c["gender_source_code"])
    add("care_setting", c["care_setting"])
    adi = pd.to_numeric(c["adi_raw"], errors="coerce")
    add("adi_recorded", adi.notna().map({True: "recorded", False: "<missing>"}))
    for status in ["med_status", "organism_status", "procedure_status", "comorbidity_status", "nursing_status",
                   "historical_resistance_status"]:
        add(status, c[status])
    for flag in ["med_prior_90", "med_prior_365", "organism_prior_90", "organism_prior_365", "procedure_prior_90",
                 "comorbidity_prior_90", "comorbidity_prior_365", "nursing_prior", "historical_resistance_prior",
                 "historical_resistance_same_day"]:
        add(flag, c[flag])
    out["covariates_by_site"] = pd.DataFrame(rows)

    adi_rows = []
    for site in SITES:
        a = adi[c["source_site"].eq(site)].dropna()
        adi_rows.append({"site": site, "recorded": len(a), "min": a.min(), "p10": a.quantile(.1), "median": a.median(),
                         "p90": a.quantile(.9), "max": a.max()})
    out["adi_by_site"] = pd.DataFrame(adi_rows)
    return out


def ast_tables(outcomes: Path) -> dict[str, pd.DataFrame]:
    con = duckdb.connect()
    con.execute(f"""CREATE VIEW o AS SELECT source_site, antibiotic, substr(order_time_jittered, 1, 4) AS year,
                    anon_id, pat_enc_csn_id_coded, order_proc_id_coded, outcome_class
                    FROM read_csv('{outcomes}', all_varchar=true)""")
    agg = """count(*) AS eligible,
             count(*) FILTER (WHERE outcome_class <> 'absent_sir') AS observed_sir,
             count(*) FILTER (WHERE outcome_class = 's') AS s,
             count(*) FILTER (WHERE outcome_class = 'i') AS i,
             count(*) FILTER (WHERE outcome_class = 'r') AS r,
             count(*) FILTER (WHERE outcome_class = 'conflict') AS conflict"""
    by = con.execute(f"SELECT source_site AS site, antibiotic, {agg} FROM o GROUP BY 1, 2 ORDER BY 1, 2").df()
    by_year = con.execute(f"SELECT source_site AS site, antibiotic, year, {agg} FROM o WHERE antibiotic IN "
                          f"({', '.join(repr(d) for d in FOCUS)}) GROUP BY 1, 2, 3 ORDER BY 1, 2, 3").df()
    for t in (by, by_year):
        t["observed_pct"] = (100 * t["observed_sir"] / t["eligible"]).round(2)
        t["resistant_pct_of_sr"] = (100 * t["r"] / (t["r"] + t["s"])).where(t["r"] + t["s"] > 0).round(2)

    pair_rows = []
    for up, down in PAIRS:
        q = f"""
        WITH u AS (SELECT source_site, anon_id, pat_enc_csn_id_coded, order_proc_id_coded, outcome_class AS up
                   FROM o WHERE antibiotic = '{up}'),
             d AS (SELECT source_site, anon_id, pat_enc_csn_id_coded, order_proc_id_coded, outcome_class AS down
                   FROM o WHERE antibiotic = '{down}')
        SELECT u.source_site AS site, u.up AS upstream_result, count(*) AS episodes,
               count(*) FILTER (WHERE d.down <> 'absent_sir') AS downstream_observed
        FROM u JOIN d USING (source_site, anon_id, pat_enc_csn_id_coded, order_proc_id_coded)
        WHERE u.up IN ('s', 'r') GROUP BY 1, 2 ORDER BY 1, 2"""
        t = con.execute(q).df()
        t.insert(1, "pair", f"{up} -> {down}")
        pair_rows.append(t)
    pairs = pd.concat(pair_rows, ignore_index=True)
    pairs["downstream_observed_pct"] = (100 * pairs["downstream_observed"] / pairs["episodes"]).round(2)
    return {"ast_by_site_antibiotic": by, "ast_by_site_year": by_year, "cascade_pair_observation": pairs}


def markdown(tables: dict[str, pd.DataFrame]) -> str:
    def md(df):
        cols = list(df.columns)
        lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
        for row in df.itertuples(index=False):
            lines.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |")
        return "\n".join(lines)

    ast = tables["ast_by_site_antibiotic"]
    focus = ast[ast["antibiotic"].isin(FOCUS)]
    parts = ["# E. coli cohort summary (aggregates)", "", "## Cohort", md(tables["cohort_by_site"]), "",
             "## ADI by site (raw score)", md(tables["adi_by_site"]), "",
             "## AST availability and resistance, selected antibiotics", md(focus), "",
             "## Downstream availability by upstream result", md(tables["cascade_pair_observation"])]
    return "\n".join(parts) + "\n"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--cohort", type=Path, default=Path("reports/audit/step05c1_v1/integrated_clinical_cohort.csv"))
    p.add_argument("--outcomes", type=Path, default=Path("reports/audit/step05c3d_v1/antibiotic_outcomes_provisional.csv"))
    p.add_argument("--out", type=Path, default=Path("reports/summary"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    tables = cohort_tables(args.cohort) | ast_tables(args.outcomes)
    for name, df in tables.items():
        df.to_csv(args.out / f"{name}.csv", index=False)
    (args.out / "summary.md").write_text(markdown(tables))
    print(f"Wrote {len(tables)} tables and summary.md to {args.out}")


if __name__ == "__main__":
    main()
