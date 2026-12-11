"""Simulated recovery-input tables with a known truth, for checking the meropenem pipeline end to end.

The table has exactly the columns and codes of data/analysis/ecoli_recovery_input.csv
(meropenem_estimation.input_columns), so it goes through load_table, validate_contract, prepare,
analyse and write_report unchanged. It contains no real data.

    table, truth = simulate(Scenario(prevalence=0.02), seed=1)
    truth.prevalence("stanford", "routine")          # P(target = R) among eligible episodes

The data-generating model follows the meropenem m-graphs, one episode at a time:

    context     year T, specimen S, age G, prior antibiotics A, prior resistance H, nursing N
    covariates  sex B, deprivation D, care setting W, comorbidity C; each may be missing, with a
                probability that depends on the year and on whether ceftriaxone was reported
    upstream    four drugs: eligibility, resistance (context + shared biology + the patient), and
                whether a result is reported (routine panel or selective testing)
    target      meropenem: eligibility, resistance (rare by default), and reporting

Reporting of the target follows the model named in `Scenario.mechanism`:

    "M1"  context, covariates, upstream availability and recorded-resistance triggers (the gate)
    "M2"  as M1, plus an unmeasured factor that raises both resistance and reporting
    "M3"  as M1, plus the target's own result (self-masking)

`nursing_on_reporting` adds N -> R_target. N is recorded at Stanford only, as in the data, so at
ECUH and UTSW that arrow is exactly what the restricted specification assumes away.

Each patient has 1 + Poisson(`repeat_rate`) episodes and a shared frailty, so episodes cluster.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from amr_identifiability.amr.family import MEROPENEM, Family

SITES = ("stanford", "ecuh", "utsw")
SPECIMENS = ("urine", "blood", "respiratory")
AGE_BANDS = ("18-44", "45-64", "65-79", "80+")
SETTINGS = ("outpatient", "emergency", "inpatient")


def _expit(x):
    return 1 / (1 + np.exp(-x))


@dataclass(frozen=True)
class Site:
    episodes: int
    first_year: int
    routine_start: int
    last_year: int


DEFAULT_SITES = {
    "stanford": Site(24000, 2007, 2017, 2024),
    "ecuh": Site(18000, 2014, 2020, 2025),
    "utsw": Site(16000, 2006, 2012, 2025),
}


@dataclass(frozen=True)
class Scenario:
    prevalence: float = 0.003                 # mean risk over all episodes (the intercept is calibrated to it)
    mechanism: str = "M1"                     # "M1", "M2" or "M3"
    nursing_on_reporting: float = 0.0         # log-odds of N -> R_target in selective testing
    trigger_effect: float = 3.0               # log-odds of a recorded resistant upstream result on target testing
    gate: str = "any"                         # how triggers act: "any" result, "additive" per drug, "first" drug only, "count"
    self_masking: float = 2.0                 # M3: log-odds of the target's own resistance on its testing
    hidden_effect: float = 2.0                # M2: the unmeasured factor's log-odds on both
    covariate_gap_history: float = 0.8        # log-odds of an unreported ceftriaxone on a covariate gap
    routine_recorded: float = 0.998           # target reported in routine-testing years
    selective_base: float = -4.6              # log-odds of target testing in selective years, before effects
    year_trend: float = 0.8                   # change in the log-odds of resistance from the first year to the last
    frailty_sd: float = 0.8                   # patient frailty (log-odds) on resistance
    repeat_rate: float = 0.4                  # mean extra episodes per patient
    target_eligible: float = 0.97
    sites: dict = field(default_factory=lambda: dict(DEFAULT_SITES))
    family: Family = MEROPENEM

    def __post_init__(self):
        if self.mechanism not in ("M1", "M2", "M3"):
            raise ValueError('mechanism must be "M1", "M2" or "M3"')
        if self.gate not in ("any", "additive", "first", "count"):
            raise ValueError('gate must be "any", "additive", "first" or "count"')
        if not 0 < self.prevalence < 0.5:
            raise ValueError("prevalence must be between 0 and 0.5")


@dataclass
class Truth:
    """The true prevalence among eligible episodes, from the model's own risks (no sampling noise in
    the population value: it averages each simulated episode's probability of resistance)."""

    risks: dict                                # (site, period) -> mean risk in this sample
    population: dict                           # (site, period) -> mean risk in a large population
    sample: dict                               # (site, period) -> share of eligible episodes resistant
    hidden: object = None                      # per episode: the true results, reported or not (DataFrame)

    def prevalence(self, site: str, period: str = "all", which: str = "population") -> float:
        return {"population": self.population, "sample": self.sample, "risk": self.risks}[which][(site, period)]


_INTERCEPTS: dict = {}


def _intercept(scenario: Scenario) -> float:
    """The intercept that makes the mean risk among all episodes equal `prevalence` (by bisection on a
    large fixed draw of the rest of the model; cached)."""
    key = repr(scenario)
    if key not in _INTERCEPTS:
        _INTERCEPTS[key] = 0.0
        e = _episodes(scenario, "stanford", scenario.sites["stanford"], np.random.default_rng(99), n=200_000, intercept=0.0)
        rest = np.log(e["target_risk"] / (1 - e["target_risk"]))
        lo, hi = -30.0, 10.0
        for _ in range(80):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if _expit(mid + rest).mean() < scenario.prevalence else (lo, mid)
        _INTERCEPTS[key] = (lo + hi) / 2
    return _INTERCEPTS[key]


def _episodes(scenario: Scenario, site: str, spec: Site, rng: np.random.Generator, n: int | None = None,
              intercept: float | None = None) -> dict:
    """Every variable of every episode, including the ones the data will hide."""
    n = spec.episodes if n is None else n
    # patients with 1 + Poisson(repeat_rate) episodes each (contiguous blocks), and a frailty per patient
    sizes = 1 + rng.poisson(scenario.repeat_rate, n)
    pid = np.repeat(np.arange(n), sizes)[:n]
    frailty = rng.normal(0, scenario.frailty_sd, pid.max() + 1)[pid]
    T = rng.integers(spec.first_year, spec.last_year + 1, n)
    routine = T >= spec.routine_start
    era = (T - spec.first_year) / max(spec.last_year - spec.first_year, 1)
    S = rng.choice(3, n, p=(0.70, 0.18, 0.12))
    G = rng.choice(4, n, p=(0.25, 0.30, 0.28, 0.17))
    A = (rng.random(n) < _expit(-1.0 + 0.3 * G + 0.4 * (S > 0))).astype(int)
    H = (rng.random(n) < _expit(-1.8 + 0.8 * A + 0.2 * G)).astype(int)
    N = (rng.random(n) < _expit(-2.6 + 0.7 * G + 0.5 * H)).astype(int)
    B = (rng.random(n) < 0.58).astype(int)
    D = np.clip(np.round(rng.normal(50 + 10 * (site == "ecuh"), 25, n)), 1, 100)
    W = np.where(S > 0, rng.choice(3, n, p=(0.1, 0.3, 0.6)), rng.choice(3, n, p=(0.6, 0.25, 0.15)))
    C = (rng.random(n) < _expit(-0.8 + 0.6 * G + 0.5 * N)).astype(int)
    UB = rng.normal(0, 0.7, n)                  # shared biology: co- and cross-resistance
    UC = (rng.random(n) < 0.15).astype(int)     # M2's unmeasured selection factor
    upstream = {}
    for j, (node, drug) in enumerate(scenario.family.upstream_fields.items()):
        eligible = (rng.random(n) < 0.97 - 0.06 * (S == 1) * (j == 1)).astype(int)
        risk = _expit(-2.4 + 0.3 * j + 0.6 * A + 0.9 * H + 0.5 * N + 0.25 * G - 0.3 * (S == 0) + UB + 0.6 * frailty)
        resistant = (rng.random(n) < risk).astype(int)
        p_report = np.where(routine, 0.985, _expit(0.9 - 0.4 * j + 0.5 * (S > 0) + 0.3 * H))
        reported = (rng.random(n) < p_report) & (eligible == 1)
        upstream[node] = {"drug": drug, "eligible": eligible, "resistant": resistant, "reported": reported}
    triggers = [u["reported"] & (u["resistant"] == 1) for u in upstream.values()]
    count = sum(t.astype(int) for t in triggers)
    gate = {"any": (count > 0).astype(float), "additive": np.sum([w * t for w, t in zip((0.5, 0.25, 0.15, 0.1), triggers)], axis=0) * 1.0 / 0.5,
            "first": triggers[0].astype(float), "count": np.minimum(count, 3) / 1.5}[scenario.gate]
    ctx_reported = next(iter(upstream.values()))["reported"]
    # covariate gaps: year, hospital, and whether the first upstream drug was reported (the "history" link)
    gap_p = lambda base: _expit(base - 1.2 * era + scenario.covariate_gap_history * (~ctx_reported))  # noqa: E731
    probs = [gap_p(-4.0), gap_p(-1.4 + 0.5 * (site == "stanford")), gap_p(-3.0), gap_p(-2.6)]
    RB, RD, RW, RC = (rng.random(n) < q for q in probs)
    p_complete = np.prod([1 - q for q in probs], axis=0)
    # the target
    lin = (_intercept(scenario) if intercept is None else intercept) + scenario.year_trend * (era - 0.5) + 0.5 * A + 1.0 * H + 0.6 * N + 0.25 * G + 0.4 * (S == 1) + 0.3 * (W == 2) + 0.9 * UB + frailty
    if scenario.mechanism == "M2":
        lin = lin + scenario.hidden_effect * UC
    target_risk = _expit(lin)
    target_resistant = (rng.random(n) < target_risk).astype(int)
    target_eligible = (rng.random(n) < scenario.target_eligible).astype(int)
    avail = sum(u["reported"].astype(int) for u in upstream.values())
    test_lin = (scenario.selective_base + scenario.trigger_effect * gate + 0.25 * avail + 0.6 * (S == 1) + 0.4 * (W == 2)
                + 0.3 * A + 0.5 * H + 0.2 * C - 0.004 * (D - 50) + 0.3 * (B == 0) + scenario.nursing_on_reporting * N)
    if scenario.mechanism == "M2":
        test_lin = test_lin + scenario.hidden_effect * UC
    if scenario.mechanism == "M3":
        test_lin = test_lin + scenario.self_masking * target_resistant
    p_test = np.where(routine, scenario.routine_recorded, _expit(test_lin))
    target_reported = (rng.random(n) < p_test) & (target_eligible == 1)
    return {"n": n, "pid": pid, "T": T, "routine": routine, "S": S, "G": G, "A": A, "H": H, "N": N, "B": B, "D": D, "W": W, "C": C,
            "RB": RB, "RD": RD, "RW": RW, "RC": RC, "upstream": upstream, "target_risk": target_risk, "target_resistant": target_resistant,
            "target_eligible": target_eligible, "target_reported": target_reported, "p_test": p_test, "p_complete": p_complete}


def _value(resistant, reported, rng):
    """S, I or R where reported (a few non-resistant results are I), None otherwise."""
    v = np.where(resistant == 1, "R", np.where(rng.random(len(resistant)) < 0.03, "I", "S")).astype(object)
    v[~reported] = None
    return v


def _table(scenario: Scenario, site: str, e: dict, rng: np.random.Generator, start_id: int):
    import pandas as pd

    n = e["n"]
    nursing_known = site == "stanford"
    df = pd.DataFrame({
        "hospital": site,
        "patient_id": [f"{site}-{p}" for p in e["pid"]],
        "encounter_id": np.arange(start_id, start_id + n),
        "culture_order_id": np.arange(start_id, start_id + n) + 10_000_000,
        "culture_year": e["T"],
        "specimen": np.array(SPECIMENS)[e["S"]],
        "age_band": np.array(AGE_BANDS)[e["G"]],
        "sex_code": np.where(e["RB"], np.nan, e["B"].astype(float)),
        "R_sex_code": e["RB"].astype(int),
        "adi": np.where(e["RD"], np.nan, e["D"]),
        "R_adi": e["RD"].astype(int),
        "care_setting": np.where(e["RW"], None, np.array(SETTINGS, dtype=object)[e["W"]]),
        "R_care_setting": e["RW"].astype(int),
        "prior_antibiotic_90d": e["A"],
        "R_prior_antibiotic_90d": 0,
        "prior_resistance_365d": e["H"],
        "R_prior_resistance_365d": 0,
        "prior_nursing_365d": e["N"].astype(float) if nursing_known else np.nan,
        "R_prior_nursing_365d": 0 if nursing_known else 1,
        "any_prior_comorbidity": np.where(e["RC"], np.nan, e["C"].astype(float)),
        "R_any_prior_comorbidity": e["RC"].astype(int),
    })
    for u in e["upstream"].values():
        drug = u["drug"]
        df[f"eligible_{drug}"] = u["eligible"]
        df[drug] = _value(u["resistant"], u["reported"], rng)
        df[f"R_{drug}"] = np.where(u["eligible"] == 1, (~u["reported"]).astype(float), np.nan)
    target = scenario.family.target_field
    df[f"eligible_{target}"] = e["target_eligible"]
    df[target] = _value(e["target_resistant"], e["target_reported"], rng)
    df[f"R_{target}"] = np.where(e["target_eligible"] == 1, (~e["target_reported"]).astype(float), np.nan)
    return df


def _summaries(scenario: Scenario, site: str, e: dict) -> tuple[dict, dict]:
    el = e["target_eligible"] == 1
    risks, sample = {}, {}
    for period, mask in (("routine", e["routine"]), ("selective", ~e["routine"]), ("all", np.ones(e["n"], dtype=bool))):
        m = mask & el
        if m.any():
            risks[(site, period)] = float(e["target_risk"][m].mean())
            sample[(site, period)] = float(e["target_resistant"][m].mean())
    return risks, sample


_POPULATION: dict = {}


def _population(scenario: Scenario, site: str, size: int) -> dict:
    """The population value of each period, from one large draw of the model (cached)."""
    key = (repr(scenario), site, size)
    if key not in _POPULATION:
        big = _episodes(scenario, site, scenario.sites[site], np.random.default_rng([10_000, SITES.index(site)]), n=size)
        _POPULATION[key] = _summaries(scenario, site, big)[0]
    return _POPULATION[key]


def simulate(scenario: Scenario = Scenario(), seed: int = 0, population_size: int = 400_000):
    """(table in the recovery-input format, Truth)."""
    import pandas as pd

    rng = np.random.default_rng(seed)
    parts, hidden_parts, risks, sample, population = [], [], {}, {}, {}
    start = 1
    for site in SITES:
        spec = scenario.sites[site]
        e = _episodes(scenario, site, spec, rng)
        parts.append(_table(scenario, site, e, rng, start))
        hidden_parts.append(pd.DataFrame({"encounter_id": np.arange(start, start + e["n"]), "target_risk": e["target_risk"],
                                          "p_test": e["p_test"], "p_complete": e["p_complete"],
                                          "target_resistant": e["target_resistant"],
                                          "target_reported": e["target_reported"], "target_eligible": e["target_eligible"],
                                          **{f"{node}_resistant": u["resistant"] for node, u in e["upstream"].items()},
                                          **{f"{node}_reported": u["reported"] for node, u in e["upstream"].items()},
                                          **{f"{node}_eligible": u["eligible"] for node, u in e["upstream"].items()}}))
        start += e["n"]
        r, s = _summaries(scenario, site, e)
        risks.update(r)
        sample.update(s)
        population.update(_population(scenario, site, population_size))
    table = pd.concat(parts, ignore_index=True)
    hidden = pd.concat(hidden_parts, ignore_index=True)
    return table, Truth(risks, population, sample, hidden)
