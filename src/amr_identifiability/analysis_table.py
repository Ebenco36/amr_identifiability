"""The m-graph's variables from a processed E. coli analysis table.

Reads `ecoli_analysis_candidate.parquet` and `preprocessing_report.json` from a processed
folder (one row per culture order) and returns one column per recorded node of M1–M3:

    A          recorded antibiotic exposure in the 90 days before the culture (0/1)
    B          sex (0/1 as released; ARMD does not say which code is female), fully observed
    G          age group (age_cuts; ages or ARMD age bands), fully observed
    C          baseline comorbidity burden: Elixhauser categories recorded before the exposure
               window (0 none, 1: 1-2, 2: 3-4, 3: 5 or more); no comorbidity record counts as none.
               Data without Elixhauser category names fall back to any record (0/1).
    H          a prior infecting organism recorded before the exposure window (0/1)
    N          a nursing-facility visit recorded before the culture day (0/1). The source value is a
               day offset; ECUH and UTSW give every episode a row and leave the offset empty when there
               was no visit, so "has a row" is not a visit.
    D_star     area deprivation group (adi_cuts: deciles or percentiles), with R_D (partially
               observed: ADI is not linked for every order)
    S          specimen in the order of `specimens` (default 0 urine, 1 blood, 2 respiratory,
               3 other); any other label is coded as the last
    W          care setting (0 inpatient, 1 outpatient, 2 emergency department, 3 ICU, 4 none
               recorded); when several are flagged WARD_PRECEDENCE decides (ICU, then emergency
               department, inpatient, outpatient), so an order admitted through the emergency
               department is coded as emergency department
    T          calendar period: how many of `period_breaks` the recorded order year has reached
    Yj1_star.. recorded resistance to each upstream drug (1 resistant), with R_Yj1 ..
    Yk_star    recorded resistance to the downstream drug, with R_Yk

Coding follows Mohan & Pearl: R = 1 means missing, and a proxy is empty exactly when its
indicator is 1. The patient id is kept as `anon_id` for cluster resampling. Orders without a
sex or age value are left out (they are fully observed in the graphs); the number left out is
in `table.attrs["excluded"]`.

Intermediate results: with `intermediate="nonresistant"` (default) a reported result is
observed and resistance means "resistant" against "susceptible or intermediate", so R is
the result's absence (R_SIR). With `intermediate="missing"` intermediate results count as
missing (R_binary). That second coding makes missingness depend on the result itself (only a
non-resistant isolate can be intermediate), an edge Y -> R_Y that the graphs do not have.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np

AGE_BINS = (18, 45, 65, 75)        # groups 18–44, 45–64, 65–74, 75+ (they do not split ARMD's age bins)
ADI_BINS = (25, 50, 75)            # national percentile groups ≤25, 25–50, 50–75, >75
ADI_DECILE_BINS = (3, 5, 7)        # decile groups 1–3, 4–5, 6–7, 8–10 (ARMD releases deciles)
PERIOD_START = 2022
SPECIMENS = ("Urine", "Blood", "Respiratory", "Other")
WARDS = ("IP", "OP", "ER", "ICU")
WARD_PRECEDENCE = ("ICU", "ER", "IP", "OP")   # when several flags are set, the first of these wins
WARD_UNRECORDED = 4
UPSTREAM = ("ampicillin", "ceftriaxone", "ciprofloxacin", "trimeth-sulfamethoxazole")
BASELINE_DAYS = 90       # baseline history is recorded before the antibiotic-exposure window
COMORBIDITY_CUTS = (1, 3, 5)   # Elixhauser category counts 0, 1-2, 3-4, 5+
ELIXHAUSER = (
    "Congestive heart failure", "Cardiac arrhythmias", "Valvular disease", "Pulmonary circulation disorders",
    "Peripheral vascular disorders", "Hypertension, uncomplicated", "Hypertension, complicated", "Paralysis",
    "Other neurological disorders", "Chronic pulmonary disease", "Diabetes, uncomplicated", "Diabetes, complicated",
    "Hypothyroidism", "Renal failure", "Liver disease", "Peptic ulcer disease excluding bleeding", "AIDS/HIV", "Lymphoma",
    "Metastatic cancer", "Solid tumor without metastasis", "Rheumatoid arthritis/collagen vascular diseases", "Coagulopathy",
    "Obesity", "Weight loss", "Fluid and electrolyte disorders", "Blood loss anemia", "Deficiency anemia", "Alcohol abuse",
    "Drug abuse", "Psychoses", "Depression",
)
DOWNSTREAM = "meropenem"



def drug_prefixes(folder: Path) -> dict[str, str]:
    """Canonical antibiotic name -> column prefix (e.g. "meropenem" -> "ast_004")."""
    report = json.loads((Path(folder) / "preprocessing_report.json").read_text())
    return {d["canonical_antibiotic"]: d["prefix"] for d in report["drug_mapping"]}


def _flag(series) -> np.ndarray:
    text = series.astype(str).str.lower()
    bad = ~text.isin(["true", "false", "1", "0"])
    if bad.any():
        raise ValueError(f"{series.name}: values other than true/false: {sorted(text[bad].unique())[:5]}")
    return text.isin(["true", "1"]).astype(int).to_numpy()


def _bins(values: np.ndarray, cuts: Sequence[float], right: bool) -> np.ndarray:
    return np.digitize(values, cuts, right=right)


def _age_lower_bound(series) -> np.ndarray:
    """Ages as numbers: an age ("67"), or the lower bound of a band ("65-74 years", "above 90")."""
    text = series.astype("string").str.strip().str.lower()
    num = pd_to_numeric(text)
    band = text.str.extract(r"(\d+(?:\.\d+)?)", expand=False)
    return np.where(np.isnan(num), pd_to_numeric(band), num)


def _records(series) -> list[list[dict]]:
    out = []
    for v in series:
        try:
            out.append(json.loads(v) if isinstance(v, str) and v else [])
        except ValueError:
            out.append([])
    return out


def _days(rec: dict, keys: Sequence[str]) -> float | None:
    for k in keys:
        if rec.get(k) not in (None, ""):
            try:
                return float(rec[k])
            except (TypeError, ValueError):
                return None
    return None


def baseline_flag(candidate, source: str, day_keys: Sequence[str], window: int = BASELINE_DAYS) -> np.ndarray:
    """1 when the source has a record more than `window` days before the culture (positive days
    count backwards from the culture). Without per-record JSON, any record counts."""
    col = f"{source}__records_json"
    if col not in candidate:
        return _flag(candidate[f"{source}__has_source_rows"])
    return np.array([int(any((_days(r, day_keys) or 0) > window for r in recs)) for recs in _records(candidate[col])])


def comorbidity_burden(candidate, window: int = BASELINE_DAYS) -> tuple[np.ndarray, str]:
    """Elixhauser categories recorded before the exposure window, grouped by COMORBIDITY_CUTS;
    orders without comorbidity records count as none. Falls back to any record (0/1) when the
    data carry no Elixhauser category names. Returns the codes and which definition was used."""
    col = "comorbidity__records_json"
    if col not in candidate:
        return _flag(candidate["comorbidity__has_source_rows"]), "any record"
    recs = _records(candidate[col])
    names = set(ELIXHAUSER)
    if not any(r.get("comorbidity_component") in names for rr in recs for r in rr):
        return _flag(candidate["comorbidity__has_source_rows"]), "any record"
    counts = np.array([len({r["comorbidity_component"] for r in rr if r.get("comorbidity_component") in names
                            and (_days(r, ("comorbidity_component_start_days_culture",)) or 0) > window}) for rr in recs])
    return np.digitize(counts, COMORBIDITY_CUTS, right=False), "Elixhauser count"


def pd_to_numeric(series) -> np.ndarray:
    import pandas as pd

    return pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)


def build(candidate, prefixes: dict[str, str], upstream: Sequence[str] = UPSTREAM, downstream: str = DOWNSTREAM,
          intermediate: str = "nonresistant", age_cuts: Sequence[float] = AGE_BINS, adi_cuts: Sequence[float] | str = "auto",
          period_breaks: Sequence[int] = (PERIOD_START,), specimens: Sequence[str] = SPECIMENS):
    """The analysis table (pandas DataFrame) from the candidate table.

    age_cuts       lower bounds of the age groups after the first (ages or ARMD bands)
    adi_cuts       group boundaries for the ADI value, or "auto": deciles (1–10) get
                   ADI_DECILE_BINS, percentiles get ADI_BINS. An empty ADI stays empty.
    period_breaks  T counts how many of these years the order's year has reached
    specimens      specimen labels in code order; any other label is coded as the last ("Other")
    """
    import pandas as pd

    if intermediate not in ("nonresistant", "missing"):
        raise ValueError('intermediate must be "nonresistant" or "missing"')
    c = candidate
    out = pd.DataFrame({"anon_id": c["anon_id"].to_numpy()})
    if c["A90_recorded_any"].isna().all():
        raise ValueError("A90_recorded_any is empty: the preprocessing needs --relative-days "
                         "(positive-before when exposure times count days before the culture)")
    out["A"] = _flag(c["A90_recorded_any"])
    out["C"], comorbidity_definition = comorbidity_burden(c)
    out["H"] = baseline_flag(c, "organism_history", ("prior_infecting_organism_days_to_culture", "prior_infecting_organism_days_to_culutre"))
    out["N"] = baseline_flag(c, "nursing_visits", ("nursing_home_visit_culture",), window=0)

    known = {v.lower(): i for i, v in enumerate(specimens)}
    other = known.get("other", len(specimens) - 1)
    s = c["S"].astype("string").str.strip().str.lower()
    out["S"] = s.map(lambda v: known.get(v, other) if isinstance(v, str) else other).to_numpy(dtype=int)

    # an order can carry several ward flags (ARMD: admitted through the emergency department is
    # IP and ER); the most specific setting wins, and an order with none is "unrecorded"
    ward = np.column_stack([_flag(c[f"W_{w}"]) for w in WARDS])
    code = np.full(len(c), WARD_UNRECORDED)
    for w in WARD_PRECEDENCE[::-1]:
        code = np.where(ward[:, WARDS.index(w)] == 1, WARDS.index(w), code)
    out["W"] = code

    year = pd.to_numeric(c["T_star_year"], errors="coerce").to_numpy()
    if np.isnan(year).any():
        raise ValueError(f"T: {int(np.isnan(year).sum())} orders have no year")
    out["T"] = np.digitize(year, sorted(period_breaks), right=False)

    adi = pd.to_numeric(c["D_national_recorded"], errors="coerce").to_numpy()
    cuts = adi_cuts
    if cuts == "auto":
        cuts = ADI_DECILE_BINS if np.nanmax(adi) <= 10 else ADI_BINS
    out["R_D"] = np.isnan(adi).astype(int)
    out["D_star"] = np.where(np.isnan(adi), np.nan, _bins(np.nan_to_num(adi), cuts, right=True))

    gender = c["B_star"].astype("string").str.strip().str.lower().map({"female": 0, "male": 1, "0": 0, "1": 1}).to_numpy(dtype=float)
    age = _age_lower_bound(c["G_star"])
    out["B"] = gender
    out["G"] = np.where(np.isnan(age), np.nan, np.clip(_bins(np.nan_to_num(age), age_cuts, right=False) - 1, 0, None))

    names = list(upstream)
    labels = ["Yj"] if len(names) == 1 else [f"Yj{i}" for i in range(1, len(names) + 1)]
    for label, drug in zip(labels + ["Yk"], names + [downstream]):
        if drug not in prefixes:
            raise KeyError(f"no columns for {drug}; the report maps {sorted(prefixes)}")
        p = prefixes[drug]
        category = c[f"{p}__category_star"].astype(str).str.lower()
        if intermediate == "nonresistant":
            r = c[f"{p}__R_SIR"].astype(int).to_numpy()
            y = (category == "resistant").astype(float).to_numpy()
        else:
            r = c[f"{p}__R_binary"].astype(int).to_numpy()
            y = pd.to_numeric(c[f"{p}__Y_star"], errors="coerce").to_numpy()
        out[f"R_{label}"] = r
        out[f"{label}_star"] = np.where(r == 0, y, np.nan)

    check_missingness(out)
    keep = ~(out["B"].isna() | out["G"].isna())
    excluded = int((~keep).sum())
    out = out[keep].reset_index(drop=True)
    out[["B", "G"]] = out[["B", "G"]].astype(int)
    out.attrs.update({"excluded": excluded, "excluded_reason": "sex or age not recorded",
                      "comorbidity": comorbidity_definition, "baseline_days": BASELINE_DAYS})
    return out


def check_missingness(table) -> None:
    """Every proxy is empty exactly when its indicator is 1."""
    for col in table.columns:
        if col.startswith("R_"):
            star = col[2:] + "_star"
            if star in table:
                empty = table[star].isna().to_numpy()
                if not (empty == (table[col].to_numpy() == 1)).all():
                    raise ValueError(f"{star} is not empty exactly when {col} = 1")


def load(folder: str | Path, upstream: Sequence[str] = UPSTREAM, downstream: str = DOWNSTREAM,
         intermediate: str = "nonresistant"):
    """Read a processed folder and return the analysis table."""
    import pandas as pd

    folder = Path(folder)
    candidate = pd.read_parquet(folder / "ecoli_analysis_candidate.parquet")
    return build(candidate, drug_prefixes(folder), upstream, downstream, intermediate)


def one_per_patient(table, seed: int = 0, cluster: str = "anon_id"):
    """One order chosen at random for each patient.

    The independence tests treat rows as independent. Orders from one patient share the
    patient's age, gender and unrecorded traits, so with every order the tests count each
    patient several times and reject too often.
    """
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(table))
    first = table.iloc[order].drop_duplicates(cluster)
    return first.sort_index()


def measured_nodes(table) -> set[str]:
    """The substantive variables the table has (proxies count for their variable)."""
    out = set()
    for col in table.columns:
        if col == "anon_id" or col.startswith("R_"):
            continue
        out.add(col[: -len("_star")] if col.endswith("_star") else col)
    return out
