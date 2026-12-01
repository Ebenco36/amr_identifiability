"""What is fully observed, partially observed or not measured, for every node of the ARMD m-graphs,
at every site: the evidence for each node's role.

    from amr_identifiability.amr.observation import observation_summary, write_report
    s = observation_summary(COHORT, OUTCOMES, raw_root=RAW)
    write_report(s, "reports/observation_summary")          # summary.md and one CSV per table

or from the command line:

    amr-mdag observation-summary --out reports/observation_summary

Every audited field carries a status column (`*_status`) that says why a value is present or not.
Each status is one of four kinds:

    value       a recorded value
    absent      a measured "no": no qualifying record exists (the recorded-history variables are
                defined this way, so 0 is a real measurement)
    unresolved  a record exists but cannot be used: no valid date relative to the culture, or no
                label. The audited files code these as 0, so they hide inside the zeros
    missing     the source field is empty

Every nonzero unknown count is reported. Thresholds flag levels of missingness for
review and do not change the cohort or assign graph roles.

Counts from 1 to `small_cell - 1` are suppressed in the Markdown report (shown as "<11"); the CSV
files keep exact counts with a `small_cell` flag and stay on this computer (reports/ is git-ignored).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

KEY = ["source_site", "anon_id", "pat_enc_csn_id_coded", "order_proc_id_coded"]
SITES = ("stanford", "ecuh", "utsw")
SITE_LABEL = {"stanford": "Stanford", "ecuh": "ECUH", "utsw": "UTSW"}

# node -> (audited column, status column, what the node is)
AUDITED = {
    "G": ("age_category", "age_category_status", "Age band"),
    "B": ("gender_source_code", "gender_source_code_status", "Sex"),
    "W": ("care_setting", "care_setting_status", "Care setting"),
    "D": ("adi_raw", "adi_raw_status", "Area deprivation index"),
    "A_rec": ("med_prior_90", "med_status", "Recorded antibiotics, days 1-90"),
    "H_rec": ("organism_prior_365", "organism_status", "Recorded prior organism, days 1-365"),
    "N_rec": ("nursing_prior_365", "nursing_status", "Recorded nursing-facility visit, days 1-365"),
    "C_rec": ("comorbidity_prior_ever", "comorbidity_status", "Recorded comorbidity, before the culture"),
    "PC_rec": ("procedure_prior_90", "procedure_status", "Recorded procedure, days 1-90"),
    "PR_rec (audited)": ("historical_resistance_prior_365", "historical_resistance_status",
                         "Audited historical resistance, days 1-365 (quarantined: leaks the index culture outside Stanford)"),
}

STATUS_KIND = {
    "observed": "value",
    "invalid_only": "unresolved",
    "post_only": "absent",
    "no_prior_start": "absent",
    "unresolved_prior_label": "unresolved",
    "source_value_missing": "missing",
    "documented_prior": "value",
    "documented_prior_resistance_record": "value",
    "no_qualifying_record": "absent",
    "no_qualifying_complete_prior_record": "absent",
    "no_named_record": "absent",
    "no_linked_source_record": "absent",
    "same_day_only": "absent",                 # a record on the culture day only: not "prior" by definition
    "temporally_unresolved": "unresolved",
    "unusable_or_unlabelled": "unresolved",
    "no_valid_prior_start": "absent",          # every record starts on the culture day: not "before" by definition
    "unknown_start_only": "unresolved",
    "insufficient_historical_information": "unresolved",
}

STATUS_NOTE = {
    "observed": "recorded",
    "unresolved_prior_label": "a potentially prior record has no diagnosis label",
    "invalid_only": "invalid timing without confirmed prior documentation",
    "source_value_missing": "the source field is empty",
    "documented_prior": "a qualifying record before the culture",
    "documented_prior_resistance_record": "a resistant result before the culture",
    "no_qualifying_record": "no record in the window",
    "no_qualifying_complete_prior_record": "no complete earlier result in the window",
    "no_named_record": "no named diagnosis",
    "no_linked_source_record": "no linked record",
    "same_day_only": "records on the culture day only",
    "no_valid_prior_start": "named diagnoses without a qualifying prior start",
    "temporally_unresolved": "a linked record with no time offset: before or after the culture is unknown",
    "unusable_or_unlabelled": "records without a usable label",
    "unknown_start_only": "diagnoses with an unknown start date only",
    "insufficient_historical_information": "earlier results that cannot be placed in the window",
}

FACTORS = {"year": "Year", "G": "Age", "B": "Sex", "W": "Care setting", "D": "ADI quintile", "S": "Specimen", "K": "Record depth"}


@dataclass
class ObservationSummary:
    nodes: "object"                 # one row per node x site: counts by kind, share unknown, suggested role
    status: "object"                # one row per node x site x status
    drivers: "object"               # missingness of each not-fully-observed node by factor level
    driver_strength: "object"       # Cramér's V of each node's missingness with each factor
    antibiotics: "object"           # per site x antibiotic: eligible, reported, resistant
    antibiotic_drivers: "object"    # per site x antibiotic x factor: Cramér's V of reporting
    antibiotic_years: "object"      # per site x antibiotic x year: share reported
    context: "object"               # raw-file nodes: S, K, PR_rec coverage
    issues: list = field(default_factory=list)
    settings: dict = field(default_factory=dict)
    values: object = None


def comorbidity_status(frame):
    """Older extracts collapsed unlabelled rows into no_named_record/no_valid_prior_start.

    They retain a blank-label flag but omit that row's timing. Treat its prior
    status as uncertain unless another row establishes a positive. New extracts
    distinguish a definitely non-prior blank label using no_prior_start.
    """
    status = frame["comorbidity_status"].copy()
    if "comorbidity_blank_diagnosis_present" in frame:
        ambiguous = frame["comorbidity_blank_diagnosis_present"].eq("1")
        status.loc[ambiguous & status.isin(["no_valid_prior_start", "no_named_record"])] = "unresolved_prior_label"
    return status


def _kind(status: str) -> str:
    return STATUS_KIND.get(status, "other")


def _suggest(n, unknown, drop_share, latent_share):
    if not n:
        return "no episodes", "no denominator"
    if not unknown:
        return "fully observed", "every episode has a classified value"
    if unknown == n:
        return "entirely unknown", "no classified values in these episodes"
    share = unknown / n
    if share > latent_share:
        reason = "high missingness; assess site-specific support"
    elif share <= drop_share:
        reason = "low missingness; retain the unknown indicator"
    else:
        reason = "retain the unknown indicator"
    return "partially observed", reason


def _cramers_v(miss: np.ndarray, level: np.ndarray) -> tuple[float, int]:
    """Cramér's V between a binary indicator and a categorical factor (rows with a level only)."""
    import pandas as pd

    ok = pd.notna(level)
    if ok.sum() == 0:
        return float("nan"), 0
    t = pd.crosstab(level[ok], miss[ok])
    if t.shape[0] < 2 or t.shape[1] < 2:
        return float("nan"), int(ok.sum())
    n = t.to_numpy().sum()
    expected = np.outer(t.sum(1), t.sum(0)) / n
    chi2 = float(((t.to_numpy() - expected) ** 2 / expected).sum())
    return float(np.sqrt(chi2 / (n * (min(t.shape) - 1)))), int(n)


def observation_summary(cohort_csv, outcomes_csv, raw_root=None, sites: Sequence[str] = SITES,
                        drop_share: float = 0.01, latent_share: float = 0.5, small_cell: int = 11,
                        min_level: int = 50, pathogen=None, prior_drugs=None) -> ObservationSummary:
    import duckdb

    # closed here: DuckDB segfaults when a connection is left to the interpreter's finaliser
    con = duckdb.connect()
    try:
        return _observation_summary(con, cohort_csv, outcomes_csv, raw_root, sites, drop_share, latent_share,
                                    small_cell, min_level, pathogen, prior_drugs)
    finally:
        con.close()


def _observation_summary(con, cohort_csv, outcomes_csv, raw_root, sites, drop_share, latent_share, small_cell,
                         min_level, pathogen=None, prior_drugs=None) -> ObservationSummary:
    import pandas as pd

    from amr_identifiability.amr.data import PRIOR_DRUGS, armd_context
    from .opportunities import validate_cohort, load_opportunities

    pathogen_name = pathogen.name if pathogen else "Escherichia coli"
    site_list = ", ".join(repr(s) for s in sites)
    c = con.execute(f"""SELECT * FROM read_csv(?, all_varchar=true)
                        WHERE source_site IN ({site_list})""", [str(cohort_csv)]).df()
    c["comorbidity_status"] = comorbidity_status(c)
    validate_cohort(c, sites)
    load_opportunities(con, outcomes_csv, c)
    c["year"] = pd.to_numeric(c["order_time_jittered"].str[:4], errors="coerce")
    adi = pd.to_numeric(c["adi_raw"], errors="coerce")
    fac = pd.DataFrame({"source_site": c["source_site"], "year": c["year"],
                        "G": c["age_category"].replace("", np.nan), "B": c["gender_source_code"].replace("", np.nan),
                        "W": c["care_setting"].replace("", np.nan),
                        "D": np.where(adi.notna(), np.ceil(adi.clip(1, 100) / 20), np.nan)})

    # ---- raw-file nodes: specimen, record depth, prior resistance
    context_rows, issues = [], []
    if raw_root is not None:
        ctx = pd.concat([armd_context(raw_root, s, pathogen, prior_drugs) if pathogen or prior_drugs else armd_context(raw_root, s) for s in sites], ignore_index=True)
        m = c[KEY].merge(ctx, on=KEY, how="left", indicator=True, validate="one_to_one")
        fac["S"], fac["K"] = m["S"].to_numpy(), m["K"].to_numpy()
        for s in sites:
            ms = m[m["source_site"] == s]
            n = len(ms)
            not_found = int((ms["_merge"] == "left_only").sum())
            other_spec = int(((ms["_merge"] == "both") & ms["S"].isna()).sum())
            context_rows += [
                {"node": "S", "site": s, "episodes": n, "unknown": not_found + other_spec,
                 "note": f"{not_found} episodes not in the raw cohort file; {other_spec} with a specimen other than urine, blood or respiratory"},
                {"node": "K", "site": s, "episodes": n, "unknown": int(ms["K"].isna().sum()),
                 "note": "days since the patient's first culture at the site; unknown when the order or time is unavailable"},
                {"node": "PR_rec", "site": s, "episodes": n, "unknown": int(ms["PR_rec"].isna().sum()),
                 "note": f"prior resistant {pathogen_name} culture, days 1-365, from the laboratory's own results: {ms['PR_rec'].mean():.1%} positive. "
                         f"0 includes patients with no earlier culture ({(ms['K'] == 0).mean():.0%} are first cultures)"},
            ]
    else:
        issues.append("No raw_root: specimen (S), record depth (K) and rebuilt prior resistance (PR_rec) are not summarised.")
    context = pd.DataFrame(context_rows)

    # ---- audited nodes: kinds, shares and suggested roles
    status_rows, node_rows, missing = [], [], {}
    value_rows = []
    for node, (col, scol, label) in AUDITED.items():
        for s in sites:
            sub = c[c["source_site"] == s]
            n = len(sub)
            statuses = sub[scol].fillna("(none)").copy()
            lacks_value = sub[col].isna() & statuses.map(_kind).isin(["value", "absent"])
            statuses.loc[lacks_value] = "source_value_missing"
            counts = statuses.value_counts()
            value_counts = sub.assign(kind=statuses.map(_kind)).groupby(["kind", col], dropna=False).size()
            for (kind, value), count in value_counts.items():
                value_rows.append(dict(node=node, site=s, kind=kind, stored_value=value, episodes=count))
            kinds = {"value": 0, "absent": 0, "unresolved": 0, "missing": 0, "other": 0}
            for st, k in counts.items():
                kinds[_kind(st)] += int(k)
                status_rows.append({"node": node, "site": s, "status": st, "kind": _kind(st), "episodes": int(k),
                                    "share": k / n, "small_cell": 0 < k < small_cell})
            unknown = kinds["missing"] + kinds["unresolved"] + kinds["other"]
            role, why = _suggest(n, unknown, drop_share, latent_share)
            node_rows.append({"node": node, "label": label, "site": s, "episodes": n, **kinds,
                              "unknown": unknown, "share_unknown": unknown / n if n else np.nan, "suggested": role, "reason": why})
            miss = statuses.map(lambda st: _kind(st) in ("missing", "unresolved", "other")).to_numpy()
            missing[(node, s)] = miss
    for r in context_rows:
        n, unknown = r["episodes"], r["unknown"]
        role, why = _suggest(n, unknown, drop_share, latent_share)
        node_rows.append({"node": r["node"], "label": {"S": "Specimen", "K": "Record depth", "PR_rec": "Prior resistance, rebuilt from raw"}[r["node"]],
                          "site": r["site"], "episodes": n, "value": n - unknown, "absent": 0,
                          "unresolved": 0, "missing": unknown, "other": 0, "unknown": unknown, "share_unknown": unknown / n if n else np.nan,
                          "suggested": role, "reason": f"{why}. {r['note']}"})
    for site, sub in c.groupby("source_site"):
        for node, label, column in [("I", "Institution", "source_site"), ("T", "Calendar year of culture", "year")]:
            unknown = int(sub[column].isna().sum())
            n = len(sub)
            role, reason = _suggest(n, unknown, drop_share, latent_share)
            node_rows.append(dict(node=node, label=label, site=site, episodes=n, value=n-unknown,
                                  absent=0, unresolved=0, missing=unknown, other=0, unknown=unknown,
                                  share_unknown=unknown/n, suggested=role, reason=reason))
    nodes = pd.DataFrame(node_rows)
    status = pd.DataFrame(status_rows)

    # ---- what the missingness of each not-fully-observed node depends on
    drv_rows, strength_rows = [], []
    for (node, s), miss in missing.items():
        if not miss.any():
            continue
        f = fac[fac["source_site"] == s]
        for fk in FACTORS:
            if fk not in f or fk == node:
                continue
            lv = f[fk].to_numpy()
            v, n = _cramers_v(miss, lv)
            strength_rows.append({"node": node, "site": s, "factor": fk, "cramers_v": v, "episodes": n})
            g = pd.DataFrame({"level": lv, "miss": miss}).dropna(subset=["level"]).groupby("level")["miss"].agg(["size", "sum"])
            for lvl, row in g.iterrows():
                drv_rows.append({"node": node, "site": s, "factor": fk, "level": lvl, "episodes": int(row["size"]),
                                 "unknown": int(row["sum"]), "share_unknown": row["sum"] / row["size"],
                                 "small_cell": 0 < row["sum"] < small_cell or row["size"] < small_cell})
    drivers, driver_strength = pd.DataFrame(drv_rows), pd.DataFrame(strength_rows)

    # ---- antibiotic results
    con.register("fac", pd.concat([c[KEY], fac.drop(columns=["source_site"])], axis=1))
    con.execute(f"""CREATE TEMP TABLE o AS
        SELECT o.source_site, o.antibiotic, o.outcome_class, f.year, f.G, f.B, f.W, f.D
               {', f.S, f.K' if raw_root is not None else ''}
        FROM eligible o JOIN fac f USING ({', '.join(KEY)})
        WHERE o.source_site IN ({site_list})""")
    antibiotics = con.execute("""
        SELECT source_site AS site, antibiotic, count(*) AS eligible,
               count(*) FILTER (WHERE outcome_class IN ('s', 'r', 'i')) AS reported,
               count(*) FILTER (WHERE outcome_class = 'r') AS resistant,
               count(*) FILTER (WHERE outcome_class = 'i') AS intermediate,
               count(*) FILTER (WHERE outcome_class = 'conflict') AS conflicting
        FROM o GROUP BY ALL ORDER BY site, antibiotic""").df()
    grid = pd.MultiIndex.from_product([sites, sorted(antibiotics["antibiotic"].unique())], names=["site","antibiotic"])
    antibiotics = antibiotics.set_index(["site","antibiotic"]).reindex(grid, fill_value=0).reset_index()
    antibiotics["cohort_episodes"] = antibiotics["site"].map(c["source_site"].value_counts())
    antibiotics["ineligible"] = antibiotics["cohort_episodes"] - antibiotics["eligible"]
    antibiotics["any_sir"] = antibiotics["reported"] + antibiotics["conflicting"]
    antibiotics["resolved_sir"] = antibiotics["reported"]
    antibiotics["resolved_sr"] = antibiotics["reported"] - antibiotics["intermediate"]
    antibiotics["susceptible"] = antibiotics["resolved_sr"] - antibiotics["resistant"]
    antibiotics["absent_sir"] = antibiotics["eligible"] - antibiotics["any_sir"]
    antibiotics["share_reported"] = antibiotics["reported"] / antibiotics["eligible"]
    antibiotics["share_resistant"] = antibiotics["resistant"] / antibiotics["reported"].replace(0, np.nan)
    antibiotics["small_cell"] = antibiotics["resistant"].between(1, small_cell - 1) | antibiotics["conflicting"].between(1, small_cell - 1)
    antibiotic_years = con.execute("""
        SELECT source_site AS site, antibiotic, year, count(*) AS eligible,
               count(*) FILTER (WHERE outcome_class IN ('s', 'r', 'i')) AS reported
        FROM o GROUP BY ALL ORDER BY site, antibiotic, year""").df()
    antibiotic_years["share_reported"] = antibiotic_years["reported"] / antibiotic_years["eligible"]
    ab_rows = []
    factors = [f for f in FACTORS if f in ("year", "G", "B", "W", "D") or raw_root is not None]
    for fk in factors:
        t = con.execute(f"""SELECT source_site AS site, antibiotic, {fk} AS level, count(*) AS n,
                                   count(*) FILTER (WHERE outcome_class IN ('s', 'r', 'i')) AS rep
                            FROM o WHERE {fk} IS NOT NULL GROUP BY ALL""").df()
        for (s, ab), g in t.groupby(["site", "antibiotic"]):
            n, rep = g["n"].to_numpy(float), g["rep"].to_numpy(float)
            N = n.sum()
            if len(g) < 2 or N == 0 or rep.sum() in (0, N):
                v = float("nan")
            else:
                obs = np.column_stack([rep, n - rep])
                exp = np.outer(n, [rep.sum(), N - rep.sum()]) / N
                v = float(np.sqrt(((obs - exp) ** 2 / exp).sum() / N))
            big = n >= max(min_level, small_cell)
            lo, hi = ((rep[big] / n[big]).min(), (rep[big] / n[big]).max()) if big.any() else (np.nan, np.nan)
            ab_rows.append({"site": s, "antibiotic": ab, "factor": fk, "cramers_v": v, "lowest_share": lo, "highest_share": hi})
    antibiotic_drivers = pd.DataFrame(ab_rows)

    # ---- issues that need a decision
    for _, row in nodes[nodes["unresolved"] > 0].iterrows():
        issues.append(f"**{row['node']}** at {SITE_LABEL[row['site']]} has unresolved records. "
                      "Read the status alongside the stored value before interpreting a zero.")
    settings = {"pathogen": pathogen_name, "prior_drugs": list(prior_drugs or PRIOR_DRUGS), "min_level": min_level, "drop_share": drop_share, "latent_share": latent_share, "small_cell": small_cell, "sites": list(sites),
                "cohort": str(cohort_csv), "outcomes": str(outcomes_csv), "raw_root": str(raw_root) if raw_root else None}
    return ObservationSummary(nodes, status, drivers, driver_strength, antibiotics, antibiotic_drivers, antibiotic_years,
                              context, issues, settings, pd.DataFrame(value_rows))


# ---------------------------------------------------------------------- report

def _count(k, small):
    return f"<{small}" if 0 < k < small else f"{int(k):,}"


def _share(k, n, small, digits=1):
    if 0 < k < small:
        return f"<{small}/{int(n):,}"
    if n and k and 100 * k / n < 10 ** -digits:
        return f"<{10 ** -digits:g}%"
    return f"{k / n:.{digits}%}" if n else "-"


def _table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(out)


def write_report(s: ObservationSummary, out_dir, drugs: Sequence[str] = ("ceftriaxone", "cefepime", "meropenem")) -> Path:
    """summary.md plus one CSV per table in `out_dir`."""
    from tempfile import TemporaryDirectory

    target = Path(out_dir)
    target.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target) as staging:
        _write_tables(s, Path(staging), drugs)
        for site in SITES:
            filename = f"comorbidity_records_{site}.parquet"
            if not (Path(staging) / filename).exists():
                (target / filename).unlink(missing_ok=True)
        for file in Path(staging).iterdir():
            if file.suffix == ".parquet":
                file.chmod(0o600)
            file.replace(target / file.name)
        if not s.settings["raw_root"]:
            for filename in ("comorbidity_fields.csv", "comorbidity_coverage.csv", "comorbidity_components.csv", "comorbidity_values.parquet",
                             "comorbidity_unlabelled.parquet", "comorbidity_episodes.parquet"):
                (target / filename).unlink(missing_ok=True)
    return target / "summary.md"


def _write_tables(s, out, drugs):
    import json

    metadata = {"pathogen": s.settings["pathogen"], "sites": s.settings["sites"],
                "cohort": s.settings.get("source_cohort", s.settings["cohort"]),
                "outcomes": s.settings.get("source_outcomes", s.settings["outcomes"]),
                "prior_drugs": s.settings["prior_drugs"]}
    (out / "cohort.json").write_text(json.dumps(metadata, indent=2) + "\n")
    for name in ("nodes", "status", "drivers", "driver_strength", "antibiotics", "antibiotic_drivers", "antibiotic_years", "context", "values"):
        df = getattr(s, name)
        if df is not None:
            df.to_csv(out / f"{name}.csv", index=False)
    small = s.settings["small_cell"]
    sites = s.settings["sites"]
    L = ["# Observation summary: what each m-graph node's data look like",
         "",
         f"Pathogen: {s.settings['pathogen']}. Sources: `{s.settings.get('source_cohort', s.settings['cohort'])}`, "
         f"`{s.settings.get('source_outcomes', s.settings['outcomes'])}`" + (f", raw files in `{s.settings['raw_root']}`" if s.settings["raw_root"] else "") + ".",
         f"Counts from 1 to {small - 1} are shown as <{small}. Exact counts are in the CSV files next to this report; "
         "they contain small cells, so check the data-use agreements before sharing them.",
         "",
         "## How to read this",
         "",
         "Each audited field has a status column. Each status is one of four kinds:",
         "",
         "- **value**: a recorded value;",
         "- **absent**: a measured 'no' (no qualifying record; the recorded-history variables are defined this way);",
         "- **unresolved**: a record exists but has no usable date or label; the audited files code it 0;",
         "- **missing**: the source field is empty.",
         "",
         "Unknown includes empty values, unresolved records and unrecognized statuses. A partial field has both known and unknown values. All episodes remain in this audit.",
         "",
         "## 1. Every node at every site",
         ""]
    rows = []
    for node, g in s.nodes.groupby("node", sort=False):
        cells = []
        for site in sites:
            r = g[g["site"] == site]
            if not len(r):
                cells.append("-")
                continue
            r = r.iloc[0]
            cells.append(f"{_share(r['unknown'], r['episodes'], small)} unknown: **{r['suggested']}**")
        rows.append([f"{node}", g.iloc[0]["label"], *cells])
    L += [_table(["Node", "What", *[SITE_LABEL[x] for x in sites]], rows), ""]

    L += ["## 2. Decisions this raises", ""]
    L += [f"- {i}" for i in s.issues] or ["- None."]
    L += ["", "## 3. Status of every audited field", ""]
    for node, g in s.status.groupby("node", sort=False):
        rows = []
        for st, gs in g.groupby("status", sort=False):
            row = [st, gs.iloc[0]["kind"], STATUS_NOTE.get(st, "")]
            for site in sites:
                r = gs[gs["site"] == site]
                row.append(_count(r.iloc[0]["episodes"], small) if len(r) else "-")
            rows.append(row)
        L += [f"**{node}** ({AUDITED[node][2]}; `{AUDITED[node][0]}`)", "", _table(["Status", "Kind", "Meaning", *[SITE_LABEL[x] for x in sites]], rows), ""]

    if len(s.context):
        L += ["## 4. Nodes built from the raw files", ""]
        L += [_table(["Node", "Site", "Episodes", "Unknown", "Note"],
                     [[r["node"], SITE_LABEL[r["site"]], f"{r['episodes']:,}", _count(r["unknown"], small), r["note"]] for _, r in s.context.iterrows()]), ""]

    L += ["## 5. Site-specific associations with missingness", "",
          "Cramér's V between 'unknown' and each factor, within a site (0: no association; 0.1 small, 0.3 moderate, 0.5 large). "
          f"The range is the lowest and highest share unknown across levels of at least {max(small, s.settings['min_level'])} episodes. "
          "Year uses jittered dates (shifted per patient).", ""]
    if len(s.driver_strength):
        for node, g in s.driver_strength.groupby("node", sort=False):
            rows = []
            for fk, gf in g.groupby("factor", sort=False):
                row = [FACTORS[fk]]
                for site in sites:
                    r = gf[gf["site"] == site]
                    if not len(r):
                        row.append("-")
                        continue
                    d = s.drivers[(s.drivers["node"] == node) & (s.drivers["site"] == site) & (s.drivers["factor"] == fk)]
                    big = d[d["episodes"] >= max(small, s.settings["min_level"])]
                    rng = f"{big['share_unknown'].min():.1%} to {big['share_unknown'].max():.1%}" if len(big) else "-"
                    row.append(f"V = {r.iloc[0]['cramers_v']:.2f} ({rng})")
                rows.append(row)
            L += [f"**{node}**", "", _table(["Factor", *[SITE_LABEL[x] for x in sites]], rows), ""]

    L += ["## 6. Antibiotic results (Y)", "",
          "Reported means one uniquely resolved S, I or R among eligible opportunities. antibiotics.csv also gives any S/I/R including conflicts, resolved S/R only, absent results and ineligible episodes.", ""]
    rows = []
    for ab, g in s.antibiotics.groupby("antibiotic"):
        row = [ab]
        for site in sites:
            r = g[g["site"] == site]
            if not len(r):
                row.append("-")
                continue
            r = r.iloc[0]
            if not r["eligible"]:
                row.append("no eligible episodes")
                continue
            row.append(f"{r['share_reported']:.0%} of {r['eligible']:,}; R {_share(r['resistant'], r['reported'], small)}")
        rows.append(row)
    L += [_table(["Antibiotic", *[SITE_LABEL[x] for x in sites]], rows), ""]
    L += ["### What reporting depends on, for the analysis drugs", "",
          f"Cramér's V between 'reported' and each factor (with the lowest and highest share reported across levels of at least "
          f"{max(small, s.settings['min_level'])} opportunities). Year mostly reflects the laboratory eras.", ""]
    for ab in drugs:
        g = s.antibiotic_drivers[s.antibiotic_drivers["antibiotic"] == ab]
        if not len(g):
            continue
        rows = []
        for fk, gf in g.groupby("factor", sort=False):
            row = [FACTORS[fk]]
            for site in sites:
                r = gf[gf["site"] == site]
                row.append(f"V = {r.iloc[0]['cramers_v']:.2f} ({r.iloc[0]['lowest_share']:.0%} to {r.iloc[0]['highest_share']:.0%})"
                           if len(r) and np.isfinite(r.iloc[0]["lowest_share"]) else "-")
            rows.append(row)
        L += [f"**{ab}**", "", _table(["Factor", *[SITE_LABEL[x] for x in sites]], rows), ""]
    L += ["Reporting by year for every antibiotic is in `antibiotic_years.csv` (for the laboratory eras).", ""]
    if s.settings["raw_root"]:
        from .comorbidity import export_comorbidities
        export_comorbidities(s.settings["cohort"], s.settings["raw_root"], sites, out)
        import pandas as pd
        coverage = pd.read_csv(out / "comorbidity_coverage.csv").set_index("source_site")
        audited = s.nodes[s.nodes["node"] == "C_rec"].set_index("site")
        for site in sites:
            counts = coverage.loc[site, ["episodes", "recorded_prior", "unknown_prior"]].tolist()
            if counts != audited.loc[site, ["episodes", "value", "unknown"]].tolist():
                raise ValueError(f"Raw comorbidity evidence and audited episode classifications disagree at {site}")
        L += ["## 7. Comorbidity values", "",
              "comorbidity_coverage.csv audits linkage and reconciles episode-level prior status. comorbidity_fields.csv reports the distribution of each documentation field and its stored values.",
              "comorbidity_episodes.parquet contains every episode, the original documentation fields, source linkage rebuilt from raw rows, and a nullable recorded-prior value.",
              "comorbidity_records_SITE.parquet preserves every linked raw row, including duplicate records, the original diagnosis label and the original start and end offsets. The episode keys link these files to the full cohort.",
              "comorbidity_values.parquet contains one row per linked episode and named source label. It preserves positive, same-day, later and unresolved timing evidence. Unnamed rows are in comorbidity_unlabelled.parquet.",
              "comorbidity_components.csv gives cohort denominators for every site and diagnosis label. Positive means at least one valid start strictly before culture. Uncertain timing or a potentially prior unnamed record gives unknown unless a positive is documented. A missing end alone permits a prior start and leaves activity at culture uncertain.",
              "Zero means no documented qualifying diagnosis. For labels with zero linked episodes at a site, coverage of that label requires independent confirmation before a cross-site comparison.",
              "Episode-level files contain local coded identifiers and are for local analysis.", ""]
    p = out / "summary.md"
    p.write_text("\n".join(L))
    return p


def roles_text(s: ObservationSummary, drugs: Sequence[str] = ("ceftriaxone", "cefepime", "meropenem")) -> str:
    rows = ["Site       Variable                   Observability           Unknown / episodes"]
    small = s.settings["small_cell"]
    for site in s.settings["sites"]:
        for r in s.nodes[s.nodes["site"] == site].itertuples():
            rows.append(f"{SITE_LABEL[site]:10} {r.node:26} {r.suggested:22} {_count(r.unknown, small)} / {r.episodes:,}")
        for r in s.antibiotics.query("site == @site and antibiotic in @drugs").itertuples():
            rows.append(f"{SITE_LABEL[site]:10} {r.antibiotic:26} {'unresolved or absent':22} "
                        f"{_count(r.eligible-r.reported, small)} / {r.eligible:,} eligible")
    return "\n".join(rows)
