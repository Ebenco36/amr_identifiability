"""Gated estimation of meropenem resistance prevalence, with bounds and sensitivity analysis.

The order of work is enforced:

    1. validate_contract  eligibility, observation indicators and triggers, or stop with an error
    2. prepare            three upstream states; a trigger only for an eligible, recorded R result
    3. estimate_site      a point estimate only if meropenem.gated_recovery verifies the formula
    4. worst_case         sharp bounds, always
    5. sensitivity        how far the answer moves if missing results differ from recorded ones
    6. analyse            each testing period and hospital, then an eligible-episode-weighted summary

Testing periods. Routine-testing years are the primary analysis: nearly every eligible isolate has a
result. Selective-testing years are secondary, because testing there depended on earlier findings.
All years combine the two.

Estimator. With c the fully observed context, p the partly observed covariates, h the upstream
history the model conditions on (meropenem.adjustment), and z = (c, p, h):

    theta = E[ 1{R_P = 0} 1{R_YM = 0} Y / (pi_P(c) pi_M(z)) ]

    pi_P(c) = P(R_P = 0 | c),    pi_M(z) = P(R_YM = 0 | z, R_P = 0)

This equals the gated formula under its three d-separations. It is normalised (Hajek), and it needs
no model for resistance, which 36 resistant results could not support. Episodes whose pi_M is below
`min_propensity`, or whose year-and-history cell has no meropenem result, are outside the support:
the point estimate describes the supported population, and their share widens the interval for the
whole population.

Any target. Every step takes `family=` (amr.family.Family); the default is the meropenem family. In
the prepared frame the target's result is "Y" and its observation indicator "R_Y", whatever the
target; the upstream columns carry the family's node names (state_YCTX, L_YCTX, ...).

Intervals. The estimate is a weighted sum of rare events, so it gets the Fay-Feuer (1997) gamma
interval, with the event variance clustered by patient. In simulation at this rarity a Wald interval
covered about 73% and Korn-Graubard about 92%. The unweighted bound endpoints use Korn-Graubard (1998).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from amr_identifiability.amr import meropenem as M
from amr_identifiability.amr.family import MEROPENEM, Family

UPSTREAM_FIELDS = MEROPENEM.upstream_fields   # {"YCTX": "ceftriaxone", "YCFZ": "cefazolin", ...}
TARGET_FIELD = MEROPENEM.target_field         # "meropenem"
KEYS = ["hospital", "patient_id", "encounter_id", "culture_order_id"]
BASE_COLUMNS = KEYS + ["culture_year", "specimen", "age_band", "sex_code", "R_sex_code", "adi", "R_adi", "care_setting",
                  "R_care_setting", "prior_antibiotic_90d", "R_prior_antibiotic_90d", "prior_resistance_365d",
                  "R_prior_resistance_365d", "prior_nursing_365d", "R_prior_nursing_365d", "any_prior_comorbidity",
                  "R_any_prior_comorbidity"]


def input_columns(family: Family = MEROPENEM) -> list[str]:
    """The recovery-input columns a family's analysis reads."""
    return BASE_COLUMNS + [c for drug in family.fields for c in (f"eligible_{drug}", drug, f"R_{drug}")]


COLUMNS = input_columns()

INELIGIBLE, MISSING, NOT_RESISTANT, RESISTANT = "ineligible", "missing", "recorded_not_R", "recorded_R"
DELTAS = (-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0)
SMALL_CELL = 11
PERIODS = ("routine", "selective", "all")
PERIOD_NAMES = {"routine": "routine testing", "selective": "selective testing", "all": "all years"}


class ContractError(ValueError):
    """The input table breaks the eligibility, observation or trigger contract."""


# ---------------------------------------------------------------------- 1, 2: the data contract


def load_table(path, columns=None, family: Family = MEROPENEM):
    """Read the recovery-input table. `columns` maps a standard name to the column in this file, as a
    dict or a TOML/JSON file, for a hospital whose export uses other names. Unmapped names are read as is.
    Only the family's columns are read."""
    import difflib

    import duckdb

    from mgraph_explorer.analysis.study import _read_config

    path = Path(path)
    if isinstance(columns, (str, Path)):
        raw = _read_config(columns)
        columns = raw.get("columns", raw)
    columns = dict(columns or {})
    wanted = input_columns(family)
    unknown = sorted(set(columns) - set(wanted))
    if unknown:
        raise ContractError(f"column map: not standard names: {unknown}")
    sources = list(columns.values())
    if len(set(sources)) != len(sources):
        raise ContractError("column map: one file column is mapped to two standard names")
    quote = lambda name: '"' + str(name).replace('"', '""') + '"'           # noqa: E731
    con = duckdb.connect()
    try:
        present = [row[0] for row in con.execute("DESCRIBE SELECT * FROM read_csv(?, all_varchar=false)", [str(path)]).fetchall()]
        problems = []
        for name in wanted:
            source = columns.get(name, name)
            if source not in present:
                near = difflib.get_close_matches(str(source), present, n=1, cutoff=0.6)
                problems.append(f"{name}: no column {source!r}" + (f" (did you mean {near[0]!r}?)" if near else ""))
        if problems:
            raise ContractError("; ".join(problems))
        names = ", ".join(f"{quote(columns.get(c, c))} AS {quote(c)}" for c in wanted)
        return con.execute("SELECT " + names + " FROM read_csv(?, all_varchar=false)", [str(path)]).df()
    finally:
        con.close()


def validate_contract(df, family: Family = MEROPENEM) -> dict:
    """Stops with ContractError unless every eligibility, indicator and value agrees."""
    missing = [c for c in input_columns(family) if c not in df]
    if missing:
        raise ContractError(f"missing columns: {missing}")
    problems = []
    if df[KEYS].duplicated().any():
        problems.append(f"{int(df[KEYS].duplicated().sum())} duplicated episode keys")
    unknown_sites = sorted(set(df["hospital"]) - set(M.SITES))
    if unknown_sites:
        problems.append(f"unknown hospitals: {unknown_sites}")
    audit = {}
    for drug in family.fields:
        e, y, r = df[f"eligible_{drug}"], df[drug], df[f"R_{drug}"]
        checks = {
            "eligibility is not 0 or 1": ~e.isin([0, 1]),
            "ineligible but has a value": e.eq(0) & y.notna(),
            "ineligible but has an observation indicator": e.eq(0) & r.notna(),
            "eligible without an observation indicator": e.eq(1) & r.isna(),
            "indicator is not 0 or 1": e.eq(1) & ~r.isin([0, 1]),
            "recorded without a value": e.eq(1) & r.eq(0) & y.isna(),
            "missing but has a value": e.eq(1) & r.eq(1) & y.notna(),
            "value is not S, I or R": y.notna() & ~y.isin(["S", "I", "R"]),
        }
        for name, bad in checks.items():
            if bad.any():
                problems.append(f"{drug}: {int(bad.sum())} rows {name}")
        audit[drug] = {"ineligible": int(e.eq(0).sum()), "eligible_missing": int((e.eq(1) & r.eq(1)).sum()),
                       "recorded": int((e.eq(1) & r.eq(0)).sum()), "recorded_R": int(y.eq("R").sum())}
    for name, indicator in (("sex_code", "R_sex_code"), ("adi", "R_adi"), ("care_setting", "R_care_setting"),
                            ("prior_nursing_365d", "R_prior_nursing_365d"), ("any_prior_comorbidity", "R_any_prior_comorbidity")):
        bad = df[name].isna() != df[indicator].eq(1)
        if bad.any():
            problems.append(f"{name}: {int(bad.sum())} rows disagree with {indicator}")
    if problems:
        raise ContractError("; ".join(problems))
    return audit


def upstream_state(eligible, value, indicator):
    """Ineligible, eligible but missing, recorded S or I, or recorded R. Never merged."""
    out = np.full(len(value), MISSING, dtype=object)
    e, r = np.asarray(eligible), np.asarray(indicator, dtype=float)
    v = np.asarray(value, dtype=object)
    out[e == 0] = INELIGIBLE
    recorded = (e == 1) & (r == 0)
    out[recorded] = NOT_RESISTANT
    out[recorded & (v == "R")] = RESISTANT
    return out


def prepare(df, intermediate: str = "nonresistant", family: Family = MEROPENEM):
    """The analysis frame for episodes eligible for the target. intermediate="missing" is the strict S/R contract."""
    if intermediate not in ("nonresistant", "missing"):
        raise ValueError('intermediate must be "nonresistant" or "missing"')
    import pandas as pd

    validate_contract(df, family)
    target = family.target_field
    d = df[df[f"eligible_{target}"].eq(1)].copy()
    out = d[["hospital", "patient_id"]].copy()
    out["T"] = d["culture_year"].astype(int).astype(str)
    out["S"], out["G"] = d["specimen"].astype(str), d["age_band"].astype(str)
    out["A"], out["H"] = d["prior_antibiotic_90d"].astype(int).astype(str), d["prior_resistance_365d"].astype(int).astype(str)
    out["N"] = d["prior_nursing_365d"]
    out["B"], out["W"], out["C"] = d["sex_code"], d["care_setting"], d["any_prior_comorbidity"]
    out["D"] = np.ceil(d["adi"].clip(1, 100) / 20)                     # quintiles; missing stays missing
    gaps = out[["B", "D", "W", "C"]].isna()
    for site in pd.unique(out["hospital"]):                          # a covariate left out at a hospital has no gaps there
        left_out = [v for v in ("B", "D", "W", "C") if v in family.dropped(site)]
        if left_out:
            gaps.loc[(out["hospital"] == site).to_numpy(), left_out] = False
    out["R_P"] = gaps.any(axis=1).astype(int)
    for y, drug in family.upstream_fields.items():
        state = upstream_state(d[f"eligible_{drug}"], d[drug], d[f"R_{drug}"])
        out[f"state_{y}"] = state
        out[f"avail_{y}"] = np.where(state == INELIGIBLE, INELIGIBLE, np.where(state == MISSING, MISSING, "recorded"))
        out[f"L_{y}"] = (state == RESISTANT).astype(int)
    # summaries of the upstream history, for the testing model: a cascade rule usually acts on "any
    # resistant upstream result", which per-drug terms added together cannot represent
    n_l = sum(out[f"L_{y}"] for y in family.upstream_nodes)
    out["n_L"] = np.minimum(n_l, 3).astype(int).astype(str)
    out["n_avail"] = sum((out[f"avail_{y}"] == "recorded").astype(int) for y in family.upstream_nodes).astype(str)
    value = d[target].where(d[target].ne("I")) if intermediate == "missing" else d[target]
    out["R_Y"] = value.isna().astype(int)
    out["Y"] = value.eq("R").astype(int)
    out.attrs["drop"] = family.drop           # R_P depends on it: estimate_site checks the family matches
    return out


# ---------------------------------------------------------------------- nuisance models


def _design(frame, columns: Sequence[str], interact_with_year: Sequence[str] = ()):
    """Unique covariate rows, their one-hot design, and each record's row."""
    import pandas as pd

    codes = np.column_stack([pd.factorize(frame[c].astype(str), sort=True)[0] for c in columns])
    uniq, inverse = np.unique(codes, axis=0, return_inverse=True)
    inverse = inverse.ravel()
    blocks, index = [np.ones((len(uniq), 1))], {}
    for j, c in enumerate(columns):
        levels = np.unique(uniq[:, j])[1:]
        if len(levels):
            block = np.column_stack([(uniq[:, j] == k).astype(float) for k in levels])
            blocks.append(block)
            index[c] = block
    if "T" in index:
        for c in interact_with_year:
            if c in index:
                blocks.append(np.column_stack([index["T"][:, a] * index[c][:, b]
                                               for a in range(index["T"].shape[1]) for b in range(index[c].shape[1])]))
    x = np.column_stack(blocks)
    keep = np.r_[True, x[:, 1:].std(axis=0) > 0]
    return x[:, keep], inverse


def fit_probability(frame, outcome, columns: Sequence[str], interact_with_year: Sequence[str] = (), saturated: bool = False,
                    weights=None, penalty: float = 0.01):
    """P(outcome = 1 | columns) for each row, from cell counts."""
    from mgraph_explorer.estimation.prevalence import _logistic

    y = np.asarray(outcome, dtype=float)
    w = np.ones(len(y)) if weights is None else np.asarray(weights, dtype=float)
    if not len(y):
        return y
    if y.min() == y.max():
        return np.full(len(y), y[0])
    x, inverse = _design(frame, columns, interact_with_year)
    k = x.shape[0]
    pos, tot = np.bincount(inverse, w * y, k), np.bincount(inverse, w, k)
    if saturated:
        return (pos / np.maximum(tot, 1e-300))[inverse]
    keep = tot > 0
    xx = np.vstack([x[keep], x[keep]])
    yy = np.r_[np.ones(keep.sum()), np.zeros(keep.sum())]
    ww = np.r_[pos[keep], (tot - pos)[keep]]
    beta = _logistic(xx, yy, penalty / ww.sum(), ww, iterations=200)
    p = 1 / (1 + np.exp(-np.clip(xx @ beta, -30, 30)))
    pen = np.full(len(beta), penalty)
    pen[0] = 0
    score = xx.T @ (ww * (yy - p)) - pen * beta
    if np.max(np.abs(score)) > 1e-5 * ww.sum():
        raise FloatingPointError("the propensity model did not converge")
    return (1 / (1 + np.exp(-np.clip(x @ beta, -30, 30))))[inverse]


# ---------------------------------------------------------------------- intervals


def rare_interval(p: float, variance: float, n: float, level: float = 0.95) -> tuple[float, float]:
    """Korn-Graubard interval: Clopper-Pearson at the design-effect-adjusted sample size."""
    from scipy.stats import beta

    if n <= 0:
        return (0.0, 1.0)
    n_eff = min(n, p * (1 - p) / variance) if variance > 0 and 0 < p < 1 else n
    x = p * n_eff
    a = (1 - level) / 2
    low = 0.0 if x <= 0 else float(beta.ppf(a, x, n_eff - x + 1))
    high = 1.0 if x >= n_eff else float(beta.ppf(1 - a, x + 1, n_eff - x))
    return low, high


def weighted_rare_interval(theta: float, event_variance: float, max_weight: float, level: float = 0.95) -> tuple[float, float]:
    """Fay & Feuer (1997): gamma interval for a weighted sum of rare counts. `max_weight` is the
    largest weight any episode could contribute, which keeps the upper limit valid with few events."""
    from scipy.stats import chi2

    a = (1 - level) / 2
    low = 0.0
    if theta > 0 and event_variance > 0:
        low = float(event_variance / (2 * theta) * chi2.ppf(a, 2 * theta ** 2 / event_variance))
    v, t = event_variance + max_weight ** 2, theta + max_weight
    high = float(v / (2 * t) * chi2.ppf(1 - a, 2 * t ** 2 / v))
    return max(low, 0.0), min(high, 1.0)


def _clustered_variance(psi, groups) -> float:
    import pandas as pd

    codes = pd.factorize(groups)[0]
    return float(np.sum(np.bincount(codes, psi) ** 2))


# ---------------------------------------------------------------------- results


@dataclass
class SiteResult:
    site: str
    model: str
    specification: str
    status: str                       # "point estimate" or "bounds only"
    reason: str
    n_eligible: int
    n_recorded: int
    n_resistant: int
    bound_low: float
    bound_high: float
    bound_ci_low: float
    bound_ci_high: float
    theta: float | None = None        # the supported population
    ci_low: float | None = None
    ci_high: float | None = None
    variance: float | None = None
    event_variance: float | None = None
    max_weight: float | None = None
    outside_support: float | None = None
    whole_population_low: float | None = None
    whole_population_high: float | None = None  # 95%: the support's interval widened by the share outside it
    n_used: int | None = None
    events_used: int | None = None
    effective_n: float | None = None
    min_propensity: float | None = None
    max_weight_share: float | None = None
    calibration_gap: float | None = None
    flags: list = field(default_factory=list)
    period: str = "all"               # "routine", "selective" or "all"
    extrapolated: float | None = None  # share in cells with no recorded result: the testing model extrapolates there


def worst_case(rows) -> dict:
    """Sharp bounds on P(YM = R): every missing result set to not resistant, then to resistant."""
    n = len(rows)
    y, r = rows["Y"].to_numpy(float), rows["R_Y"].to_numpy(float)
    low, high = y.mean(), (y + r).mean()
    v_low = _clustered_variance((y - low) / n, rows["patient_id"].to_numpy())
    v_high = _clustered_variance((y + r - high) / n, rows["patient_id"].to_numpy())
    return {"low": float(low), "high": float(high), "ci_low": rare_interval(low, v_low, n)[0],
            "ci_high": rare_interval(high, v_high, n)[1]}


def _context(site: str, omit: Sequence[str] = (), family: Family = MEROPENEM) -> list[str]:
    """The fully observed context the propensity models adjust for: without the variables the family
    leaves out at this hospital, and without N where it is unmeasured. `omit` also leaves variables
    out, only to measure what adjusting for them changes (amr/nursing_check.py); the graph is not changed."""
    keep = M.context_at(site, family)
    return [c for c in ["T", "S", "G", "A", "H", "N"] if c in keep and not (c == "N" and site in M.N_UNMEASURED_AT) and c not in omit]


def _partial(site: str, family: Family = MEROPENEM) -> list[str]:
    return [v for v in ("B", "D", "W", "C") if v not in family.dropped(site)]


def _history(kind: str, family: Family = MEROPENEM) -> list[str]:
    """The upstream history in the propensity models: each drug's state, and summaries across drugs
    (functions of the same history, so identification is unchanged)."""
    prefix = {"none": None, "availability": "avail", "triggers": "state"}[kind]
    if prefix is None:
        return []
    return [f"{prefix}_{y}" for y in family.upstream_nodes] + (["n_avail", "n_L"] if kind == "triggers" else ["n_avail"])


def _weights(rows, site: str, history: str, propensity: str, min_propensity: float, frame_weights=None,
             covariate_weights: str = "context", family: Family = MEROPENEM, support: str = "model", omit: Sequence[str] = ()):
    """pi_P, pi_M, the support and the IPW weights, on the records with complete covariates. With
    covariate_weights="history", pi_P conditions on the upstream history as well as the context.

    support="model": an episode is supported when its modelled testing probability is at least
    `min_propensity`. support="observed_cells" (the rule before 29 November 2026) also required a
    recorded result in its year-and-history cell; that rule selects cells on the testing outcome
    itself and biased selective-year estimates by about -9% in simulation (scripts/validate_meropenem_pipeline.py).
    Returns, as a sixth item, which supported episodes lie in cells with no recorded result: there the
    testing model extrapolates, and estimate_site reports their share."""
    c, p, h = _context(site, omit, family), _partial(site, family), _history(history, family)
    if any(x not in rows for x in h):                     # a frame built by hand: derive the summaries from the states
        rows = rows.copy()
        states = [rows[f"state_{y}"] if f"state_{y}" in rows else rows[f"avail_{y}"] for y in family.upstream_nodes]
        rows["n_avail"] = sum(np.isin(st, ("recorded", NOT_RESISTANT, RESISTANT)).astype(int) for st in states).astype(str)
        rows["n_L"] = np.minimum(sum((st == RESISTANT).astype(int) for st in states), 3).astype(str)
    if rows["N"].isna().any() and "N" in c:
        raise ContractError(f"N is unknown for some episodes at {site}, where the graph treats it as measured")
    saturated = propensity == "saturated"
    w = np.ones(len(rows)) if frame_weights is None else np.asarray(frame_weights, dtype=float)
    pi_p = fit_probability(rows, 1 - rows["R_P"].to_numpy(), c + (h if covariate_weights == "history" else []),
                           saturated=saturated, weights=w)
    complete = rows["R_P"].to_numpy() == 0
    a = rows[complete]
    wa = w[complete]
    interact = h if propensity == "interactions" else ()
    pi_m = fit_probability(a, 1 - a["R_Y"].to_numpy(), c + p + h, interact_with_year=interact, saturated=saturated, weights=wa)
    import pandas as pd

    cells = pd.factorize(a[["T", *h]].astype(str).agg("|".join, axis=1))[0]
    seen = np.bincount(cells, wa * (1 - a["R_Y"].to_numpy()))[cells] > 0
    if support not in ("model", "observed_cells"):
        raise ValueError('support must be "model" or "observed_cells"')
    supported = (pi_m >= min_propensity) & (seen if support == "observed_cells" else True)
    return a, wa, 1 / np.maximum(pi_p[complete], 1e-12), pi_m, supported, supported & ~seen


def _period_mask(rows, start, period: str) -> np.ndarray:
    """Rows in a testing period. `start` is the hospital's first routine-testing year."""
    if period not in PERIODS:
        raise ValueError(f"period must be one of {PERIODS}")
    if period == "all":
        return np.ones(len(rows), dtype=bool)
    routine = rows["T"].astype(int).to_numpy() >= start if start is not None else np.zeros(len(rows), dtype=bool)
    return routine if period == "routine" else ~routine


def _start(rows, site: str, routine_starts) -> int | None:
    """The laboratory-confirmed start if one is given, otherwise the data-derived candidate."""
    if routine_starts is not None and site in routine_starts:
        return routine_starts[site]
    return routine_start(rows)


def _stratum(rows, site: str, history: str, propensity: str, min_propensity: float, weights, covariate_weights: str = "context",
             family: Family = MEROPENEM, support: str = "model", omit: Sequence[str] = ()) -> dict:
    """One testing period: its size, the share outside the support, and normalised IPW weights."""
    eligible = float(len(rows) if weights is None else np.sum(weights))
    empty = {"eligible": eligible, "outside": 1.0, "extrapolated": 0.0, "gap": 0.0, "weight": np.empty(0), "y": np.empty(0),
             "groups": np.empty(0, dtype=object), "pi": np.empty(0)}
    if not (rows["R_P"].to_numpy() == 0).any():
        return empty
    a, wa, ap, pi_m, supported, unseen = _weights(rows, site, history, propensity, min_propensity, weights, covariate_weights, family, support,
                                                  omit)
    use = (a["R_Y"].to_numpy() == 0) & supported
    if not use.any():
        return empty
    mass = wa * ap
    return {"eligible": eligible, "outside": float(mass[~supported].sum() / mass.sum()), "extrapolated": float(mass[unseen].sum() / mass.sum()),
            "gap": pd_gap(a, wa, pi_m),
            "weight": wa[use] * ap[use] / pi_m[use], "y": a["Y"].to_numpy(float)[use], "groups": a["patient_id"].to_numpy()[use],
            "pi": pi_m[use]}


def _combine(parts: Sequence[dict]) -> dict | None:
    """Combine testing periods. Each period counts by its eligible episodes inside the support, so a
    period's unsupported episodes are never assigned that period's estimate. Patients in both periods
    stay one cluster."""
    total = sum(p["eligible"] for p in parts)
    covered = [p["eligible"] / total * (1 - p["outside"]) for p in parts]
    if sum(covered) <= 0:
        return None
    share, y, groups, centred = [], [], [], []
    for part, mass in zip(parts, covered):
        if mass <= 0:
            continue
        s = part["weight"] / part["weight"].sum() * mass / sum(covered)
        local = float(np.sum(part["weight"] * part["y"]) / part["weight"].sum())
        share.append(s)
        y.append(part["y"])
        groups.append(part["groups"])
        centred.append(s * (part["y"] - local))
    share, y, groups, centred = (np.concatenate(x) for x in (share, y, groups, centred))
    return {"theta": float(np.sum(share * y)), "variance": _clustered_variance(centred, groups),
            "event_variance": _clustered_variance(share * y, groups), "max_weight": float(share.max()),
            "outside": float(sum(p["eligible"] / total * p["outside"] for p in parts)),
            "extrapolated": float(sum(p["eligible"] / total * p["extrapolated"] for p in parts)), "n_used": len(y), "events": int(y.sum()),
            "effective_n": float(1 / np.sum(share ** 2)), "pi_min": float(min(p["pi"].min() for p in parts if len(p["pi"]))),
            "gap": float(max(p["gap"] for p in parts))}


def estimate_site(frame, site: str, model: str, specification: str = "primary", propensity: str = "interactions",
                  min_propensity: float = 0.01, level: float = 0.95, frame_weights=None, period: str = "all",
                  routine_starts=None, _cache: dict | None = None, covariate_weights: str = "history",
                  family: Family = MEROPENEM, support: str = "model", omit: Sequence[str] = ()) -> SiteResult:
    """Bounds always. A point estimate only when the model's recovery formula is verified.

    `omit` leaves context variables out of the propensity models while keeping the verified graph:
    a deliberately under-adjusted estimate, to measure how much adjusting for them matters.

    period is "routine", "selective" or "all". The propensities are fitted within a testing period,
    and "all" combines the two periods. `routine_starts` overrides the data-derived first routine
    year, for example with a year confirmed by the laboratory."""
    if specification not in ("primary", "restricted"):
        raise ValueError('specification must be "primary" or "restricted"')
    if propensity not in ("interactions", "main", "saturated"):
        raise ValueError('propensity must be "interactions", "main" or "saturated"')
    if "drop" in frame.attrs and tuple(frame.attrs["drop"]) != tuple(family.drop):
        raise ContractError("the frame was prepared with other left-out variables than this family's: prepare it with the same family")
    at_site = (frame["hospital"] == site).to_numpy()
    rows = frame[at_site]
    if not len(rows):
        raise ContractError(f"no episodes at {site}")
    weights = None if frame_weights is None else np.asarray(frame_weights, dtype=float)[at_site]
    start = _start(rows, site, routine_starts)
    chosen = rows[_period_mask(rows, start, period)]
    if not len(chosen):
        raise ContractError(f"no {period}-testing episodes at {site}")
    b = worst_case(chosen)
    remove = family.restriction if specification == "restricted" else ()
    history = M.adjustment(model)
    check = M.gated_recovery(model, site=site, remove=remove, history=history, covariate_weights=covariate_weights, family=family)
    out = SiteResult(site, model, specification, "bounds only", "", len(chosen), int((chosen["R_Y"] == 0).sum()), int(chosen["Y"].sum()),
                     b["low"], b["high"], b["ci_low"], b["ci_high"], period=period)
    if not check.recovered:
        failed = [k for k, ok in check.conditions.items() if not ok]
        out.reason = "no verified recovery formula: " + "; ".join(failed)
        return out
    parts = []
    for name in (("routine", "selective") if period == "all" else (period,)):
        mask = _period_mask(rows, start, name)
        if not mask.any():
            continue
        key = (family, site, name, start, history, propensity, min_propensity, covariate_weights, support, tuple(omit))
        if _cache is not None and key in _cache:
            parts.append(_cache[key])
            continue
        part = _stratum(rows[mask], site, history, propensity, min_propensity, None if weights is None else weights[mask], covariate_weights,
                        family, support, omit)
        if _cache is not None:
            _cache[key] = part
        parts.append(part)
    fit = _combine(parts)
    if fit is None:
        out.reason = "the formula is verified but no episode lies in its support"
        return out
    u = fit["outside"]
    out.status, out.reason = "point estimate", check.formula or ""
    out.theta, out.variance, out.event_variance, out.max_weight = fit["theta"], fit["variance"], fit["event_variance"], fit["max_weight"]
    out.ci_low, out.ci_high = weighted_rare_interval(out.theta, out.event_variance, out.max_weight, level)
    out.outside_support = u
    out.extrapolated = fit["extrapolated"]
    # 95% interval for the whole population: the supported part's interval, with the episodes outside
    # the support anywhere from none to all resistant (sampling and support uncertainty together)
    out.whole_population_low, out.whole_population_high = (1 - u) * out.ci_low, min((1 - u) * out.ci_high + u, 1.0)
    out.n_used, out.events_used, out.effective_n = fit["n_used"], fit["events"], fit["effective_n"]
    out.min_propensity, out.max_weight_share, out.calibration_gap = fit["pi_min"], fit["max_weight"], fit["gap"]
    if out.events_used < SMALL_CELL:
        out.flags.append("fewer than 11 resistant results used")
    if out.max_weight_share > 0.05:
        out.flags.append("one episode carries over 5% of the weight")
    if out.calibration_gap > 0.02:
        out.flags.append("availability model miscalibrated by year")
    if u > 0:
        out.flags.append("part of the population is outside the support")
    if out.extrapolated > 0.05:
        out.flags.append(f"{100 * out.extrapolated:.0f}% of the supported population is in year-and-history cells with no recorded result")
    if specification == "restricted" and M.n_latent(site, family):
        out.flags.append(f"conditional on the unverified exclusion of N -> {family.r_target}")
    return out


def pd_gap(a, weights, pi_m) -> float:
    """Largest gap, across years, between observed and modelled meropenem availability."""
    import pandas as pd

    g = pd.DataFrame({"T": a["T"].to_numpy(), "w": weights, "o": weights * (1 - a["R_Y"].to_numpy()), "e": weights * pi_m}).groupby("T").sum()
    return float(np.max(np.abs(g["o"] - g["e"]) / g["w"]))


# ---------------------------------------------------------------------- testing periods and sensitivity


def routine_start(rows, threshold: float = 0.95) -> int | None:
    """The first year from which every later year has a target result (meropenem's, in the meropenem
    family) for at least `threshold` of eligible episodes. A data-derived candidate for the panel era,
    to confirm with each laboratory."""
    rate = rows.assign(rec=1 - rows["R_Y"]).groupby(rows["T"].astype(int))["rec"].mean().sort_index()
    start = None
    for year, value in rate.iloc[::-1].items():
        if value < threshold:
            break
        start = int(year)
    return start


def period_summary(frame, routine_starts=None) -> list[dict]:
    """Bounds and recorded-only prevalence in each testing period, per hospital."""
    out = []
    for site in M.SITES:
        rows = frame[frame["hospital"] == site]
        if not len(rows):
            continue
        start = _start(rows, site, routine_starts)
        years = rows["T"].astype(int)
        for name in ("routine", "selective"):
            mask = _period_mask(rows, start, name)
            x = rows[mask]
            if not len(x):
                continue
            b = worst_case(x)
            rec = int((x["R_Y"] == 0).sum())
            out.append({"site": site, "period": name, "first_routine_year": start, "years": f"{years[mask].min()}-{years[mask].max()}",
                        "n_eligible": len(x), "n_recorded": rec, "n_resistant": int(x["Y"].sum()),
                        "recorded_only": x["Y"].sum() / rec if rec else None, "bound_low": b["low"], "bound_high": b["high"],
                        "ci_low": b["ci_low"], "ci_high": b["ci_high"]})
    return out


def sensitivity(frame, site: str, deltas: Iterable[float] = DELTAS, period: str = "all", routine_starts=None,
                family: Family = MEROPENEM) -> list[dict]:
    """theta(delta) = sum_z P(z) [q_z p_z + (1 - q_z) expit(logit p_z + delta)] (framework, Sensitivity).

    exp(delta) is the odds ratio of resistance for unrecorded against recorded results within a
    stratum z = (testing period, any recorded upstream resistance). Risks are smoothed,
    p_z = (x_z + 0.5) / (n_z + 1), because a stratum with no observed resistance would otherwise stay
    at zero under any tilt and look falsely robust. A stratum with no recorded result has no anchor:
    its mass is reported as `unanchored` and left out of theta. The interval is a Fay-Feuer interval
    on the smoothed counts. This is a curve indexed by an assumption, not an estimate under any graph."""
    rows = frame[frame["hospital"] == site]
    start = _start(rows, site, routine_starts)
    keep = _period_mask(rows, start, period)
    routine = _period_mask(rows, start, "routine")[keep].astype(int)
    rows = rows[keep]
    if not len(rows):
        raise ContractError(f"no {period}-testing episodes at {site}")
    trigger = (rows[[f"L_{y}" for y in family.upstream_nodes]].sum(axis=1) > 0).to_numpy(int)
    z = routine * 2 + trigger
    rec = rows["R_Y"].to_numpy() == 0
    y = rows["Y"].to_numpy(float)
    n, r, x = (np.bincount(z, v, 4) for v in (np.ones(len(z)), rec.astype(float), y))
    total = n.sum()
    out = []
    groups = rows["patient_id"].to_numpy()
    for d in deltas:
        ok = r > 0
        risk = np.where(ok, (x + 0.5) / np.maximum(r + 1, 1), 0.0)
        tilted = np.where(ok, risk * np.exp(d) / (1 + risk * (np.exp(d) - 1)), 0.0)
        q = np.where(n > 0, r / np.maximum(n, 1), 0.0)
        value = float(np.sum(n / total * (q * risk + (1 - q) * tilted)))
        event = np.where(ok, (n / total) * (q + (1 - q) * tilted / np.where(risk > 0, risk, 1)) / (r + 1), 0.0)
        per_event = event[z] * y
        variance = _clustered_variance(per_event, groups) + float(np.sum(event[ok] ** 2 * 0.5))
        low, high = weighted_rare_interval(value, variance, float(event.max()))
        out.append({"site": site, "period": period, "delta": float(d), "odds_ratio": float(np.exp(d)), "theta": value, "ci_low": low,
                    "ci_high": high, "unanchored": float(n[~ok].sum() / total)})
    return out


# ---------------------------------------------------------------------- the whole analysis


def pooled(results: Sequence[SiteResult]) -> dict:
    """Eligible-episode-weighted summary of one model, specification and testing period. Bounds always
    pool; a point estimate pools only when every hospital has a verified one. Routine-testing years
    differ by hospital, so a pooled period is a summary across different calendar years."""
    sites = {r.site for r in results}
    if sites != set(M.SITES) or len({(r.model, r.specification, r.period) for r in results}) != 1:
        raise ValueError("pool one model, specification and period across all three hospitals")
    total = sum(r.n_eligible for r in results)
    weight = {r.site: r.n_eligible / total for r in results}
    out = {"site": "pooled", "period": results[0].period, "model": results[0].model, "specification": results[0].specification,
           "n_eligible": total, "bound_low": sum(weight[r.site] * r.bound_low for r in results),
           "bound_high": sum(weight[r.site] * r.bound_high for r in results), "status": "bounds only", "theta": None, "ci_low": None,
           "ci_high": None, "whole_population_low": None, "whole_population_high": None}
    if all(r.status == "point estimate" for r in results):
        theta = sum(weight[r.site] * r.theta for r in results)
        events = sum(weight[r.site] ** 2 * r.event_variance for r in results)
        largest = max(weight[r.site] * r.max_weight for r in results)
        out.update(status="point estimate", theta=theta)
        out["ci_low"], out["ci_high"] = weighted_rare_interval(theta, events, largest)
        out["whole_population_low"] = sum(weight[r.site] * r.whole_population_low for r in results)
        out["whole_population_high"] = sum(weight[r.site] * r.whole_population_high for r in results)
    return out


def analyse(frame, propensity: str = "interactions", routine_starts=None, covariate_weights: str = "history",
            family: Family = MEROPENEM, support: str = "model") -> dict:
    """Every testing period, specification, model and hospital, then the pooled summaries.

    covariate_weights: the propensity of complete covariates conditions on the context ("context",
    the formula as first drafted) or on the context and the upstream history ("history", the
    default since 24 November 2026: the tests of the graphs found covariate gaps linked to which
    upstream drugs were reported; this formula stays valid under that and under everything the
    context version is valid under, and moved Stanford's estimates by under 5%)."""
    starts = {s: _start(frame[frame["hospital"] == s], s, routine_starts) for s in M.SITES if (frame["hospital"] == s).any()}
    results, pools, curves, cache = [], [], [], {}
    for period in PERIODS:
        available = [s for s in starts if _period_mask(frame[frame["hospital"] == s], starts[s], period).any()]
        for spec in ("primary", "restricted"):
            for model in M.MODELS:
                batch = [estimate_site(frame, s, model, spec, propensity, period=period, routine_starts=starts, _cache=cache,
                                       covariate_weights=covariate_weights, family=family, support=support) for s in available]
                results += batch
                if set(available) == set(M.SITES):
                    pools.append(pooled(batch))
        curves += [row for s in available for row in sensitivity(frame, s, period=period, routine_starts=starts, family=family)]
    return {"results": results, "pooled": pools, "sensitivity": curves, "periods": period_summary(frame, starts), "starts": starts,
            "family": family}


# ---------------------------------------------------------------------- disclosure control


def protected_cells(counts, small_cell: int = SMALL_CELL) -> set:
    """Hospital-by-period cells that must not be shown exactly.

    The table of resistant counts adds up across periods and across hospitals, so hiding a small cell
    alone would let it be recovered by subtraction. Every row and column that holds a hidden cell
    therefore gets a second one. The pooled all-years total is treated as already public. Complements
    are taken from pooled and all-years cells first, so that routine-testing results stay exact."""
    table = dict(counts)
    sites = sorted({s for s, _ in table})
    periods = sorted({p for _, p in table})
    for p in periods:
        table[("pooled", p)] = sum(table.get((s, p), 0) for s in sites)
    names = [*sites, "pooled"]
    lines = [[(s, p) for p in periods if (s, p) in table] for s in names] + [[(s, p) for s in names if (s, p) in table] for p in periods]
    rank = {"all": 0, "selective": 1, "routine": 2}
    hidden = {c for c, x in table.items() if 0 < x < small_cell}
    changed = True
    while changed:
        changed = False
        for line in lines:
            if sum(c in hidden for c in line) != 1:
                continue
            others = [c for c in line if c not in hidden and table[c] > 0 and c != ("pooled", "all")]
            if others:
                hidden.add(min(others, key=lambda c: (c[0] != "pooled", rank[c[1]], table[c])))
                changed = True
    return hidden


def _rounded(x, n: int, small_cell: int, how: str = "nearest"):
    """x on a grid of `small_cell` episodes, so that differences cannot isolate a small count."""
    if x is None:
        return None
    step = small_cell / max(n, 1)
    return min(float({"nearest": np.round, "up": np.ceil, "down": np.floor}[how](x / step) * step), 1.0)


def _band(count: int, small_cell: int) -> str:
    return f"<{small_cell}" if count < small_cell else f">={small_cell}"


def partly_used_cells(results: Sequence[SiteResult], small_cell: int = SMALL_CELL) -> set:
    """Cells where an estimate leaves out a small number of the resistant results. The estimate shows how
    many it used, so the exact count must not appear beside it, or their difference would be revealed."""
    return {(r.site, r.period) for r in results if r.events_used is not None and 0 < r.n_resistant - r.events_used < small_cell}


def public_rows(results: Sequence[SiteResult], small_cell: int = SMALL_CELL, hidden: set | None = None) -> list[dict]:
    """Rows safe to save. Below `small_cell` an estimate is withheld. A cell that could reveal a small
    count by subtraction is rounded to a grid of `small_cell` episodes, with bounds rounded outward."""
    if hidden is None:
        hidden = protected_cells({(r.site, r.period): r.n_resistant for r in results}, small_cell)
    partly = partly_used_cells(results, small_cell)
    rows = []
    for r in results:
        d = asdict(r)
        d["flags"] = "; ".join(r.flags)
        for private in ("variance", "event_variance", "max_weight"):
            d.pop(private)
        cell, n = (r.site, r.period), r.n_eligible
        small = 0 < r.n_resistant < small_cell
        few_used = r.events_used is not None and 0 < r.events_used < small_cell
        if cell in hidden or cell in partly:
            d["n_resistant"] = _band(r.n_resistant, small_cell)
            d["n_recorded"] = int(round(r.n_recorded, -2))
            d["bound_low"] = f"<{small_cell / n:.6f}" if small else _rounded(r.bound_low, n, small_cell, "down")
            d["bound_high"] = _rounded(r.bound_high, n, small_cell, "up")
            d["bound_ci_low"] = None if small else _rounded(r.bound_ci_low, n, small_cell, "down")
            d["bound_ci_high"] = _rounded(r.bound_ci_high, n, small_cell, "up")
        if r.events_used is not None and (cell in hidden or cell in partly or few_used):
            d["events_used"] = _band(r.events_used, small_cell) if r.events_used else 0
            d["n_used"] = int(round(r.n_used, -2))
            d["effective_n"] = round(r.effective_n, -2)
            if small or few_used:
                for key in ("theta", "ci_low", "ci_high", "whole_population_low", "whole_population_high"):
                    d[key] = None
            elif cell in hidden:
                for key, how in (("theta", "nearest"), ("ci_low", "down"), ("ci_high", "up"), ("whole_population_low", "down"),
                                 ("whole_population_high", "up")):
                    d[key] = _rounded(getattr(r, key), n, small_cell, how)
        rows.append(d)
    return rows


def public_periods(periods: Sequence[dict], small_cell: int = SMALL_CELL, hidden: set | None = None) -> list[dict]:
    """Testing-period rows for sharing, under the same protection as the results."""
    if hidden is None:
        counts = {(p["site"], p["period"]): p["n_resistant"] for p in periods}
        for site in {p["site"] for p in periods}:
            counts[(site, "all")] = sum(p["n_resistant"] for p in periods if p["site"] == site)
        hidden = protected_cells(counts, small_cell)
    out = []
    for p in periods:
        n, rec = p["n_eligible"], p["n_recorded"]
        row = {"site": p["site"], "period": p["period"], "first_routine_year": p["first_routine_year"], "years": p["years"], "n_eligible": n,
               "recorded_pct": round(100 * rec / n, 1), "n_resistant": p["n_resistant"], "recorded_only_pct": _pct(p["recorded_only"]),
               "bound_low_pct": _pct(p["bound_low"]), "bound_high_pct": _pct_up(p["bound_high"])}
        if (p["site"], p["period"]) in hidden:
            small = p["n_resistant"] < small_cell
            row["n_resistant"] = _band(p["n_resistant"], small_cell)
            row["recorded_only_pct"] = f"<{100 * small_cell / max(rec, 1):.3f}" if small else _pct(_rounded(p["recorded_only"], rec, small_cell))
            row["bound_low_pct"] = f"<{100 * small_cell / n:.3f}" if small else _pct(_rounded(p["bound_low"], n, small_cell, "down"))
            row["bound_high_pct"] = _pct_up(_rounded(p["bound_high"], n, small_cell, "up"))
        out.append(row)
    return out


def public_pooled(pools: Sequence[dict], small_cell: int = SMALL_CELL, hidden: set = frozenset()) -> list[dict]:
    """Pooled rows for sharing. A protected pooled cell is rounded to a grid of `small_cell` episodes."""
    out = []
    for p in pools:
        d = dict(p)
        if ("pooled", p["period"]) in hidden:
            n = p["n_eligible"]
            for key, how in (("bound_low", "down"), ("bound_high", "up"), ("theta", "nearest"), ("ci_low", "down"), ("ci_high", "up"),
                             ("whole_population_low", "down"), ("whole_population_high", "up")):
                d[key] = _rounded(p[key], n, small_cell, how)
        out.append(d)
    return out


def public_sensitivity(curves: Sequence[dict], results: Sequence[SiteResult], small_cell: int = SMALL_CELL, hidden: set = frozenset()) -> list[dict]:
    """Sensitivity rows for sharing. A cell below `small_cell` keeps only a rounded upper limit."""
    info = {(r.site, r.period): (r.n_eligible, r.n_resistant) for r in results}
    out = []
    for c in curves:
        d = dict(c)
        cell = (c["site"], c["period"])
        if cell in hidden:
            n, count = info[cell]
            small = 0 < count < small_cell
            d["theta"] = None if small else _rounded(c["theta"], n, small_cell)
            d["ci_low"] = None if small else _rounded(c["ci_low"], n, small_cell, "down")
            d["ci_high"] = _rounded(c["ci_high"], n, small_cell, "up")
        out.append(d)
    return out


# ---------------------------------------------------------------------- the report


def _pct(x, digits: int = 3) -> str:
    return "" if x is None else f"{100 * x:.{digits}f}"


def _pct_up(x, digits: int = 2) -> str:
    """An upper limit as a percentage, rounded up so that the display never understates it."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return ""
    scale = 10 ** digits
    return f"{min(max(np.ceil(100 * x * scale - 1e-9) / scale, 0.0), 100.0) + 0.0:.{digits}f}"     # + 0.0: never "-0.00"


def _show(x, digits: int = 3) -> str:
    """A public value as a percentage; "<a" limits stay limits."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return ""
    if isinstance(x, str):
        return f"<{100 * float(x[1:]):.{digits}f}" if x.startswith("<") else x
    return f"{100 * x:.{digits}f}"


def _estimate_text(d: dict) -> str:
    if d["status"] != "point estimate":
        return ""
    if d["theta"] is None:
        return "withheld (<11 events)"
    return f"{_show(d['theta'])} ({_show(d['ci_low'])} to {_show(d['ci_high'])})"


def _whole_text(d: dict) -> str:
    if d["status"] != "point estimate" or d.get("whole_population_low") is None:
        return ""
    return f"{_show(d['whole_population_low'])} to {_show(d['whole_population_high'])}"


def _result_table(rows: Sequence[dict]) -> list[str]:
    lines = ["| Hospital | Model | Status | Estimate (95% CI) | Whole population | Worst-case bounds | Flags |", "|---|---|---|---|---|---|---|"]
    for d in rows:
        lines.append(f"| {d['site']} | {d['model']} | {d['status']} | {_estimate_text(d)} | {_whole_text(d)} | "
                     f"{_show(d['bound_low'])} to {_pct_up(d['bound_high'])} | {d['flags']} |")
    return lines + [""]


def drop_section(family: Family) -> list[str]:
    """The variables the analysis leaves out at each hospital, and why (empty when none)."""
    if not family.drop:
        return []
    names = {**M.CONTEXT_LABELS}
    lines = ["## Variables left out", "",
             "Each is removed from that hospital's graphs and from every adjustment there. Leaving a variable out assumes it affects "
             "neither the results nor their testing given the rest of the context; the reason is given for each.", "",
             "| Hospitals | Variable | Reason |", "|---|---|---|"]
    grouped: dict = {}
    for site, var, why in family.drop:
        grouped.setdefault((var, why), []).append(site)
    lines += [f"| {', '.join(sites)} | {var}: {names.get(var, var)} | {why} |" for (var, why), sites in grouped.items()]
    return lines + [""]


def _period_section(title: str, note: str, period: str, rows: Sequence[dict], family: Family = MEROPENEM) -> list[str]:
    lines = [f"## {title}", "", note, ""]
    rt = family.r_target
    where = " where N is kept" if any(v == "N" for _, v, _ in family.drop) else ""
    left_out = sorted({s for s, v, _ in family.drop if v == "N"})
    for spec, label in (("primary", f"Primary graph (keeps N -> {rt}{where})"), ("restricted", f"Restricted graph (assumes no N -> {rt}; unverified)")):
        chosen = [d for d in rows if d["period"] == period and d["specification"] == spec]
        lines += [f"### {label}", ""]
        if spec == "restricted" and left_out:
            # where N is left out, the restricted graph is the primary graph: showing those rows again
            # would look like a second specification agreeing with the first
            chosen = [d for d in chosen if d["site"] not in left_out]
            lines += [f"N is left out at {', '.join(left_out)}, so there the restricted graph is the primary one; "
                      "only the other hospitals are shown.", ""]
        lines += _result_table(chosen)
    return lines


def write_report(analysis: dict, audit: dict, out_dir, small_cell: int = SMALL_CELL, stamp: str | None = None) -> Path:
    import pandas as pd

    family = analysis.get("family", MEROPENEM)
    target = family.target[0].upper() + family.target[1:]

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    hidden = protected_cells({(r.site, r.period): r.n_resistant for r in analysis["results"]}, small_cell)
    rows = public_rows(analysis["results"], small_cell, hidden)
    pools = public_pooled(analysis["pooled"], small_cell, hidden)
    count_based = hidden | partly_used_cells(analysis["results"], small_cell)     # these tables show the count itself
    curves = public_sensitivity(analysis["sensitivity"], analysis["results"], small_cell, count_based)
    periods = public_periods(analysis["periods"], small_cell, count_based)
    pd.DataFrame(rows).to_csv(out / "site_results.csv", index=False)
    pd.DataFrame(pools).to_csv(out / "pooled_results.csv", index=False)
    pd.DataFrame(curves).to_csv(out / "sensitivity.csv", index=False)
    pd.DataFrame(audit).T.to_csv(out / "contract_audit.csv")
    pd.DataFrame(periods).to_csv(out / "period_summary.csv", index=False)
    lines = [f"# {target} resistance prevalence by testing period", ""]
    if not family.same_drugs(MEROPENEM):
        lines += [f"Family: {family.target} (node {family.target_node}), with upstream drugs "
                  + ", ".join(f"{u} ({n})" for u, n in zip(family.upstream, family.upstream_nodes)) + ".", ""]
    if stamp:
        lines += [stamp, ""]
    lines += drop_section(family)
    lines += [
             "All values are percentages of eligible episodes. A point estimate appears only where the recovery formula is verified for that "
             "model and hospital. It describes the population inside the support; the whole-population 95% interval also covers episodes outside it, taking them to be anywhere from none to all resistant.", "",
             f"Counts below {small_cell} are not shown, and estimates based on them are withheld. Values that could reveal such a count by "
             f"subtraction are rounded to a grid of {small_cell} episodes.", "",
             "## Testing periods", "",
             f"Routine testing starts in the first year from which at least 95% of eligible episodes in every later year have a {family.target} result. "
             "These years are derived from the data and need confirmation from each laboratory. Worst-case bounds need no assumption about why "
             "results are missing.", "",
             "| Hospital | Period | Years | Eligible | Recorded | Resistant | Recorded-only | Worst-case bounds |", "|---|---|---|---|---|---|---|---|"]
    for p in periods:
        lines.append(f"| {p['site']} | {PERIOD_NAMES[p['period']]} | {p['years']} | {p['n_eligible']:,} | {p['recorded_pct']:.1f}% | {p['n_resistant']} | "
                     f"{p['recorded_only_pct']} | {p['bound_low_pct']} to {p['bound_high_pct']} |")
    lines.append("")
    lines += _period_section("Primary analysis: routine-testing years",
                             "Nearly every eligible isolate has a result, so the bounds are narrow and depend little on the missingness model.",
                             "routine", rows, family)
    lines += _period_section("Secondary analysis: selective-testing years",
                             "Most results are missing and testing depended on earlier findings. Read the bounds and the sensitivity analysis first.",
                             "selective", rows, family)
    lines += _period_section("All years",
                             "The two periods combined, each counted by its eligible episodes inside the support.", "all", rows, family)
    lines += ["## Pooled across hospitals", "",
              "Weighted by eligible episodes. A point estimate pools only when all three hospitals have a verified one. "
              "Testing periods cover different calendar years at each hospital.", "",
              "| Period | Model | Specification | Status | Estimate (95% CI) | Whole population | Worst-case bounds |", "|---|---|---|---|---|---|---|"]
    for p in pools:
        lines.append(f"| {PERIOD_NAMES[p['period']]} | {p['model']} | {p['specification']} | {p['status']} | {_estimate_text(p)} | {_whole_text(p)} | "
                     f"{_show(p['bound_low'], 2)} to {_pct_up(p['bound_high'])} |")
    lines += ["", "## Sensitivity to unrecorded results differing from recorded ones", "",
              "exp(delta) is the odds ratio of resistance for unrecorded against recorded results within a stratum. Risks are smoothed. "
              "Where a count is below the threshold, only the upper limit is shown.", ""]
    for period in PERIODS:
        sites = [s for s in M.SITES if any(c["site"] == s and c["period"] == period for c in curves)]
        lines += [f"### {PERIOD_NAMES[period].capitalize()}", "", "| exp(delta) | " + " | ".join(sites) + " |", "|---|" + "---|" * len(sites)]
        for delta in DELTAS:
            cells = [next(c for c in curves if c["site"] == s and c["period"] == period and c["delta"] == delta) for s in sites]
            shown = [f"up to {_show(c['ci_high'])}" if c["theta"] is None else f"{_show(c['theta'])} ({_show(c['ci_low'])} to {_show(c['ci_high'])})" for c in cells]
            lines.append(f"| {np.exp(delta):.2f} | " + " | ".join(shown) + " |")
        lines.append("")
    path = out / "summary.md"
    path.write_text("\n".join(lines))
    return path


# ---------------------------------------------------------------------- testing the graphs against the data

COVARIATE_INDICATORS = ("R_B", "R_C", "R_D", "R_W")
RESULT_NODES = MEROPENEM.nodes
# the arrows the covariate-missingness tests ask for: context into each covariate's indicator, and a
# shared hidden cause of the covariate gaps (UR); identification is unchanged by them (gated_recovery)
COVARIATE_CONTEXT = ("S", "G", "A", "H", "N")


def covariate_missingness_arrows(site: str | None = None, family: Family = MEROPENEM) -> list[tuple[str, str]]:
    gone = family.dropped(site)
    ctx = [c for c in COVARIATE_CONTEXT if not (site in M.N_UNMEASURED_AT and c == "N") and c not in gone]
    indicators = [r for r in COVARIATE_INDICATORS if r[2:] not in gone]
    return [(c, r) for c in ctx for r in indicators] + [("UR", r) for r in indicators]


def full_revision_arrows(site: str | None = None, family: Family = MEROPENEM) -> list[tuple[str, str]]:
    """Every revision the tests of the drafted graphs ask for: the covariate-missingness arrows,
    partly observed covariates driving each other's gaps, a record-completeness cause (UR) of the
    drug results' availability too, and upstream results driving other upstream results' reporting
    (laboratory reporting rules among the upstream drugs)."""
    cov = tuple(v for v in ("B", "C", "D", "W") if v not in family.dropped(site))
    add = covariate_missingness_arrows(site, family)
    add += [(a, f"R_{b}") for a in cov for b in cov if a != b]
    add += [("UR", f"R_{y}") for y in family.nodes]
    add += [(a, f"R_{b}") for a in family.upstream_nodes for b in family.upstream_nodes if a != b]
    return add


REVISIONS = {
    "drafted": lambda site, family=MEROPENEM: [],
    "covariates": covariate_missingness_arrows,
    "full": full_revision_arrows,
}
REVISION_NAMES = {"drafted": "as drafted", "covariates": "+ covariate-missingness arrows",
                  "full": "+ every revision the tests ask for"}


def identification_table(sites: Sequence[str] = M.SITES, models: Sequence[str] = M.MODELS,
                         revisions: Sequence[str] = tuple(REVISIONS), covariate_weights: str = "history",
                         family: Family = MEROPENEM):
    """Is the gated formula verified for each model, hospital and revision, with N -> R_YM kept
    (primary) and without it (restricted, where N is unmeasured)? No data are used."""
    import pandas as pd

    rows = []
    for rev in revisions:
        for site in sites:
            for model in models:
                add = REVISIONS[rev](site, family)
                g = M.gated_recovery(model, site=site, add=add, covariate_weights=covariate_weights, family=family)
                r = (M.gated_recovery(model, site=site, add=add, remove=family.restriction, covariate_weights=covariate_weights,
                                      family=family)
                     if M.n_latent(site, family) else g)
                rows.append({"revision": rev, "site": site, "model": model, "primary": g.recovered, "restricted": r.recovered,
                             "fails": "; ".join(k for k, v in g.conditions.items() if not v)})
    return pd.DataFrame(rows)


def graph_frame(df, site: str, family: Family = MEROPENEM, intermediate: str = "nonresistant"):
    """One hospital's episodes in the graphs' node names, for testing the graphs: eligible for
    the target and for every upstream drug (an ineligible result is not a missing one), each
    result coded 1 for R, 0 for S or I, NaN when missing; covariates NaN when missing; N left out
    where it is unmeasured; variables the family leaves out at this hospital left out. Nothing is
    filled in. Returns (frame, patient ids, episodes dropped as ineligible for an upstream drug)."""
    import pandas as pd

    validate_contract(df, family)
    d = df[df["hospital"].eq(site) & df[f"eligible_{family.target_field}"].eq(1)]
    keep = np.logical_and.reduce([d[f"eligible_{x}"].eq(1).to_numpy() for x in family.upstream_fields.values()])
    dropped = int((~keep).sum())
    d = d[keep]
    out = pd.DataFrame({"I": d["hospital"].to_numpy(), "T": d["culture_year"].astype(int).astype(str).to_numpy(),
                        "S": d["specimen"].astype(str).to_numpy(), "G": d["age_band"].astype(str).to_numpy(),
                        "A": d["prior_antibiotic_90d"].to_numpy(), "H": d["prior_resistance_365d"].to_numpy(),
                        "B": d["sex_code"].to_numpy(), "W": d["care_setting"].to_numpy(),
                        "C": d["any_prior_comorbidity"].to_numpy(), "D": np.ceil(d["adi"].clip(1, 100) / 20).to_numpy()})
    if site not in M.N_UNMEASURED_AT:
        out["N"] = d["prior_nursing_365d"].to_numpy()
    out = out.drop(columns=[v for v in family.dropped(site) if v in out])
    for y, drug in (*family.upstream_fields.items(), (family.target_node, family.target_field)):
        missing = d[f"R_{drug}"].eq(1) | (d[drug].eq("I") if intermediate == "missing" else False)
        out[y] = np.where(missing, np.nan, d[drug].eq("R").astype(float))
    return out, d["patient_id"].to_numpy(), dropped


def claim_kind(statement: str, family: Family = MEROPENEM) -> str:
    """What a tested claim is about: a Verma constraint, the missingness of a drug result, a drug
    result's value, the missingness of a covariate, or the context alone."""
    from mgraph_explorer.graph.mgraph import Independence

    if "do(" in statement:
        return "Verma constraint"
    try:
        ind = Independence.parse(statement)
    except ValueError:
        return "other"
    sides = set(ind.x) | set(ind.y)
    if sides & {f"R_{y}" for y in family.nodes}:
        return "drug-result missingness"
    if sides & set(family.nodes):
        return "drug results"
    if sides & set(COVARIATE_INDICATORS):
        return "covariate missingness"
    return "context"


TEST_COLUMNS = ["site", "model", "revision", "claim", "kind", "n", "df", "p", "p_holm", "rejected", "note"]


def graph_tests(df, sites: Sequence[str] = M.SITES, models: Sequence[str] = M.MODELS, revision: str = "drafted",
                permutations: int = 0, alpha: float = 0.05, family: Family = MEROPENEM, intermediate: str = "nonresistant"):
    """Every testable claim of each model at each hospital, tested on that hospital's episodes
    (MissingDataModel.test: stratified chi-square with Holm's correction within a model and
    hospital, and the Verma constraints). `revision` (REVISIONS) adds the arrows earlier tests asked
    for. Returns one row per claim; no record-level data."""
    import pandas as pd

    from mgraph_explorer.analysis.model import MissingDataModel

    rows = []
    for site in sites:
        frame, _, _ = graph_frame(df, site, family, intermediate)
        for model in models:
            g = M.build(model, site=site, add=REVISIONS[revision](site, family), family=family)
            m = MissingDataModel(frame, graph=g, target=family.target_node)
            for t in m.test(permutations=permutations, alpha=alpha):
                rows.append({"site": site, "model": model, "revision": revision, "claim": t.statement,
                             "kind": claim_kind(t.statement, family), "n": t.n, "df": t.df, "p": t.p, "p_holm": t.p_holm,
                             "rejected": bool(t.rejected), "note": t.note})
    return pd.DataFrame(rows, columns=TEST_COLUMNS)       # a revision may leave nothing to test: an empty table, same columns


def tests_summary(tests):
    """Claims rejected out of claims tested, by revision, hospital, model and kind."""
    import pandas as pd

    if not len(tests):
        return pd.DataFrame(index=pd.MultiIndex.from_tuples([], names=["revision", "site", "model"]))
    t = tests.groupby(["revision", "site", "model", "kind"])["rejected"].agg(["sum", "size"]).reset_index()
    t["rejected"] = t["sum"].astype(int).astype(str) + " of " + t["size"].astype(str)
    return t.pivot_table(index=["revision", "site", "model"], columns="kind", values="rejected", aggfunc="first", fill_value="0 of 0")


def engine_identification(site: str, revision: str, models: Sequence[str] = M.MODELS, time_limit: float = 3600.0,
                          family: Family = MEROPENEM):
    """The general engine's verdict on P(YM) for each model at one hospital under one revision, primary
    and (where N is unmeasured) restricted, beside the gated formula's. A search that runs out of time
    is "no verdict", never "not identified". No data are used."""
    import pandas as pd

    from mgraph_explorer.identification.engine import recover

    rows = []
    specs = [("primary", ())] + ([("restricted", family.restriction)] if M.n_latent(site, family) else [])
    for model in models:
        for spec, remove in specs:
            add = REVISIONS[revision](site, family)
            gated = M.gated_recovery(model, site=site, add=add, remove=remove, covariate_weights="history", family=family)
            r = recover(M.build(model, site=site, add=add, remove=remove, family=family), [family.target_node], time_limit=time_limit)
            verdict = {True: "identified", False: "not identified", None: "no verdict"}[r["recoverable"]]
            rows.append({"site": site, "revision": revision, "model": model, "specification": spec,
                         "gated formula": gated.recovered, "engine": verdict, "method": r.get("method") or "",
                         "timed_out": bool(r.get("timedOut")), "formula": r.get("text") or "", "reason": r.get("reason") or ""})
    return pd.DataFrame(rows)
