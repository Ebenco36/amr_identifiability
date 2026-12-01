"""Ground-truth field trials: hide values in a complete table with a mechanism you control, then
check what the tool says against the truth computed from the complete table.

A complete dataset from any field (a survey, a clinical cohort, an insurance experiment) has no
missing values, so every target is known exactly. A scenario hides values with a known
mechanism and hands the tool the m-graph that mechanism implies (or, for a misspecification
trial, a wrong one). The trial then scores:

- the verdict: IDENTIFIED / NON_IDENTIFIED as the scenario expects;
- the estimate: its error against the truth, next to the complete-case error;
- the interval: how often the bootstrap interval covers the truth over repeated draws;
- the bounds: whether the worst-case bounds, and the sensitivity bounds at the true odds
  ratio, contain the truth;
- the tests: how often test() rejects the graph (should be rare for the right graph, common for
  a wrong one whose error is testable).

    from amr_identifiability.trials import binarise, standard_scenarios, run_scenario
    df = binarise(raw, {"Y": ("vote", 0.5), "X": ("income", "median"), "W": ("PID", 4)})
    for s in standard_scenarios():
        print(run_scenario(df, s, reps=20).summary())

The truth is the share in the complete table (a finite population); the intervals also carry
sampling variability of the table itself, so their coverage of the finite-population value is
at or above nominal when the tool is right.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Mapping

import numpy as np

Hide = Callable[[object, np.random.Generator], object]


# ---------------------------------------------------------------------- data


def binarise(raw, spec: Mapping[str, tuple[str, object]]):
    """A table of 0/1 columns from a complete table: spec maps a new name to (column, cut), the
    value being 1 where column >= cut ("median" for the median, a callable for anything else)."""
    import pandas as pd

    out = {}
    for name, (col, cut) in spec.items():
        x = pd.to_numeric(raw[col], errors="coerce")
        if x.isna().any():
            raise ValueError(f"{col} has missing values; a field trial needs a complete table")
        if callable(cut):
            out[name] = cut(x).astype(int)
        else:
            c = float(x.median()) if cut == "median" else float(cut)
            out[name] = (x >= c).astype(int)
            if out[name].nunique() < 2:
                out[name] = (x > c).astype(int)
    return pd.DataFrame(out)


def _bern(rng, p):
    return rng.random(len(p)) < np.asarray(p, dtype=float)


def _hide(df, rng, **probs):
    """NaN where a Bernoulli(prob) draw is 1, for each column given a probability vector."""
    out = df.copy().astype(float)
    masks = {c: _bern(rng, p(df) if callable(p) else np.full(len(df), p)) for c, p in probs.items()}
    for c, m in masks.items():
        out.loc[m, c] = np.nan
    return out


# ---------------------------------------------------------------------- scenarios


@dataclass
class Scenario:
    name: str
    description: str
    graph: str                       # the m-graph handed to the tool
    hide: Hide                       # complete table, rng -> table with NaN
    expect: str                      # "IDENTIFIED" or "NON_IDENTIFIED"
    graph_correct: bool = True       # False: a misspecification trial
    true_odds: Callable | None = None   # complete table -> the odds ratio missing vs recorded (self-masking)
    estimators: tuple[str, ...] = ("plugin", "logistic")
    target: str = "Y"
    detectable: bool = True          # misspecification trials: can the data reveal the error at all?


# every scenario keeps the substantive part of the graph complete (W -> X -> Y, W -> Y), because a
# real table's relations among W, X and Y are unknown; only the missingness part is set by the
# mechanism, so the graph is right by construction (except where graph_correct is False).
_SUB = "W -> X; W -> Y; X -> Y"


def standard_scenarios(strength: float = 0.5) -> list[Scenario]:
    """Nine mechanisms on binary W (always recorded), X and Y, target P(Y = 1). `strength` is the
    gap in missingness probability between the two values of the variable that drives it."""
    lo, hi = 0.5 - strength / 2, 0.5 + strength / 2
    by = lambda col, a, b: (lambda d: np.where(d[col] == 1, b, a))   # noqa: E731

    sm_lo, sm_hi = 0.25, 0.5     # self-masking: P(R_Y = 1 | Y = 0), P(R_Y = 1 | Y = 1)
    sm_or = (sm_hi / (1 - sm_hi)) / (sm_lo / (1 - sm_lo))
    return [
        Scenario("MCAR", "Y missing with probability 0.4 whatever the record",
                 f"dag {{ {_SUB}; R_Y }}", lambda d, r: _hide(d, r, Y=0.4), "IDENTIFIED"),
        Scenario("MAR on W", "Y missing more often when W = 1 (W always recorded)",
                 f"dag {{ {_SUB}; W -> R_Y }}", lambda d, r: _hide(d, r, Y=by("W", lo, hi)), "IDENTIFIED"),
        Scenario("MNAR, recoverable", "Y missing depending on X, itself missing depending on W (Theorem 1 order)",
                 f"dag {{ {_SUB}; X -> R_Y; W -> R_X }}",
                 lambda d, r: _hide(d, r, Y=by("X", lo, hi), X=by("W", 0.15, 0.45)), "IDENTIFIED"),
        Scenario("No self-censoring", "Y missing depending on X and X missing depending on Y: no indicator sees its own variable",
                 f"dag {{ {_SUB}; X -> R_Y; Y -> R_X }}",
                 lambda d, r: _hide(d, r, Y=by("X", lo, hi), X=by("Y", 0.15, 0.45)), "IDENTIFIED",
                 estimators=("plugin", "logistic", "pattern", "pattern_loglinear")),
        Scenario("Self-masking", f"Y missing with probability {sm_lo} when Y = 0 and {sm_hi} when Y = 1",
                 f"dag {{ {_SUB}; Y -> R_Y }}",
                 lambda d, r: _hide(d, r, Y=by("Y", sm_lo, sm_hi)), "NON_IDENTIFIED",
                 true_odds=lambda d: sm_or, estimators=()),
        Scenario("Self-masking, shadow", "as Self-masking; W and X are shadow variables, so the shadow estimator applies",
                 f"dag {{ {_SUB}; Y -> R_Y }}",
                 lambda d, r: _hide(d, r, Y=by("Y", sm_lo, sm_hi)), "NON_IDENTIFIED", estimators=("shadow",)),
        Scenario("Wrong graph (shadow violated)", "Y missing depending on Y and on X; the tool is told only Y -> R_Y",
                 f"dag {{ {_SUB}; Y -> R_Y }}",
                 lambda d, r: _hide(d, r, Y=lambda x: np.clip(np.where(x["Y"] == 1, sm_hi, sm_lo) + 0.3 * x["X"], 0, 1)),
                 "NON_IDENTIFIED", graph_correct=False, estimators=("shadow",)),
        # told W -> R_Y only, the graph would also claim R_Y independent of X given W, which self-masking
        # breaks (X -> Y -> R_Y): testable, with power growing with n. Told W, X -> R_Y, nothing is testable.
        Scenario("Wrong graph, untestable (self-masking told MAR)",
                 "generated with Y -> R_Y and W -> R_Y; the tool is told W -> R_Y and X -> R_Y (MAR given both)",
                 f"dag {{ {_SUB}; W -> R_Y; X -> R_Y }}",
                 lambda d, r: _hide(d, r, Y=lambda x: np.clip(np.where(x["Y"] == 1, sm_hi, sm_lo) + 0.2 * x["W"], 0, 1)),
                 "IDENTIFIED", graph_correct=False, detectable=False),
        Scenario("Wrong graph (MAR told MCAR)", "generated as MAR on W; the tool is told Y is missing completely at random",
                 f"dag {{ {_SUB}; R_Y }}", lambda d, r: _hide(d, r, Y=by("W", lo, hi)), "IDENTIFIED",
                 graph_correct=False),
    ]


# ---------------------------------------------------------------------- running


@dataclass
class Draw:
    status: str
    method: str | None
    estimates: dict = field(default_factory=dict)       # estimator -> (point, (lo, hi) or None)
    complete_case: float | None = None
    bound: tuple | None = None
    sens_bound: tuple | None = None      # bounds at the true odds ratio, bootstrap outer interval
    sens_point: tuple | None = None      # the same bounds without sampling error
    tipping: float | None = None         # smallest gamma whose bounds reach the truth
    tests_rejected: int = 0
    tests_run: int = 0
    error: str = ""


def _below(rate: float, n: int, nominal: float, alpha: float = 0.01) -> bool:
    """Is a share of n draws significantly below the nominal rate (exact binomial, one-sided)?"""
    from scipy.stats import binom

    return n > 0 and binom.cdf(round(rate * n), n, nominal) < alpha


def _above(rate: float, n: int, nominal: float, alpha: float = 0.01) -> bool:
    from scipy.stats import binom

    return n > 0 and binom.sf(round(rate * n) - 1, n, nominal) < alpha


@dataclass
class TrialResult:
    dataset: str
    scenario: Scenario
    truth: float
    draws: list[Draw]

    @property
    def status_ok(self) -> float:
        return float(np.mean([d.status == self.scenario.expect for d in self.draws]))

    def _vals(self, est):
        pts = np.array([d.estimates[est][0] for d in self.draws if est in d.estimates], dtype=float)
        ivs = [d.estimates[est][1] for d in self.draws if est in d.estimates and d.estimates[est][1]]
        return pts, ivs

    def metrics(self) -> dict:
        t = self.truth
        cc = np.array([d.complete_case for d in self.draws if d.complete_case is not None])
        out = {"dataset": self.dataset, "scenario": self.scenario.name, "truth": t, "draws": len(self.draws),
               "status_ok": self.status_ok, "statuses": sorted({d.status for d in self.draws}),
               "methods": sorted({d.method for d in self.draws if d.method}),
               "cc_bias": float(cc.mean() - t) if len(cc) else None,
               "cc_rmse": float(np.sqrt(np.mean((cc - t) ** 2))) if len(cc) else None,
               "errors": sorted({d.error for d in self.draws if d.error})}
        for est in self.scenario.estimators:
            pts, ivs = self._vals(est)
            if len(pts):
                out[f"{est}_bias"] = float(np.nanmean(pts) - t)
                out[f"{est}_rmse"] = float(np.sqrt(np.nanmean((pts - t) ** 2)))
                out[f"{est}_coverage"] = float(np.mean([lo <= t <= hi for lo, hi in ivs])) if ivs else None
                out[f"{est}_intervals"] = len(ivs)
        b = [d.bound for d in self.draws if d.bound]
        if b:
            out["bound_contains"] = float(np.mean([lo - 1e-9 <= t <= hi + 1e-9 for lo, hi in b]))
            out["bound_width"] = float(np.mean([hi - lo for lo, hi in b]))
        s = [d.sens_bound for d in self.draws if d.sens_bound]
        if s:
            out["sens_contains"] = float(np.mean([lo - 1e-9 <= t <= hi + 1e-9 for lo, hi in s]))
            out["sens_width"] = float(np.mean([hi - lo for lo, hi in s]))
        tp = [d.tipping for d in self.draws if d.tipping is not None]
        if self.scenario.true_odds is not None:
            out["true_gamma"] = float(self.scenario.true_odds(None))
            out["tipping_median"] = float(np.median(tp)) if tp else None
        tr = [d for d in self.draws if d.tests_run]
        if tr:
            out["reject_rate"] = float(np.mean([d.tests_rejected > 0 for d in tr]))
            out["tested_draws"] = len(tr)
        return out

    def verdict(self) -> tuple[bool, list[str]]:
        """Did the tool behave as it should? Returns (passed, reasons for failure)."""
        m, s, bad = self.metrics(), self.scenario, []
        if m["errors"]:
            bad.append("errors: " + "; ".join(m["errors"]))
        if m["status_ok"] < 1:
            bad.append(f"verdict {m['statuses']} (expected {s.expect})")
        if s.graph_correct:
            for est in s.estimators:
                cov = m.get(f"{est}_coverage")
                if cov is not None and _below(cov, m[f"{est}_intervals"], 0.95):
                    bad.append(f"{est} interval covers the truth in {cov:.0%} of draws, significantly below 95%")
            if m.get("reject_rate") is not None and _above(m["reject_rate"], m["tested_draws"], 0.05):
                bad.append(f"the right graph is rejected in {m['reject_rate']:.0%} of draws, significantly above 5%")
        elif s.detectable:
            if m.get("reject_rate") is not None and m["reject_rate"] < 0.5:
                bad.append(f"the wrong graph is rejected in only {m['reject_rate']:.0%} of draws")
        elif m.get("reject_rate") is not None and _above(m["reject_rate"], m["tested_draws"], 0.05):
            bad.append(f"an untestable error was 'detected' in {m['reject_rate']:.0%} of draws: the tests are too liberal")
        if m.get("bound_contains") is not None and m["bound_contains"] < 1:
            bad.append(f"worst-case bounds miss the truth in {1 - m['bound_contains']:.0%} of draws")
        if m.get("sens_contains") is not None and _below(m["sens_contains"], len(self.draws), 0.95):
            bad.append(f"sensitivity bounds at the true odds ratio contain the truth in {m['sens_contains']:.0%} of draws")
        return not bad, bad

    def summary(self) -> str:
        m = self.metrics()
        ok, why = self.verdict()
        bits = [f"{self.dataset} / {self.scenario.name}: truth {self.truth:.3f}, verdict {'/'.join(m['statuses'])}"]
        if m["cc_bias"] is not None:
            bits.append(f"complete cases bias {m['cc_bias']:+.3f}")
        for est in self.scenario.estimators:
            if f"{est}_bias" in m:
                cov = m.get(f"{est}_coverage")
                bits.append(f"{est} bias {m[f'{est}_bias']:+.3f} rmse {m[f'{est}_rmse']:.3f}"
                            + (f" coverage {cov:.0%}" if cov is not None else ""))
        if "bound_contains" in m:
            bits.append(f"bounds width {m['bound_width']:.3f}, contain truth {m['bound_contains']:.0%}")
        if "sens_contains" in m:
            bits.append(f"sensitivity at the true odds ratio {m['true_gamma']:.2f}: 95% outer interval contains the truth "
                        f"in {m['sens_contains']:.0%}, tipping gamma median {m['tipping_median']}")
        if "reject_rate" in m:
            bits.append(f"graph rejected in {m['reject_rate']:.0%}")
        return "; ".join(bits) + ("  PASS" if ok else "  FAIL: " + "; ".join(why))


def run_scenario(complete, scenario: Scenario, reps: int = 20, bootstrap: int = 200, seed: int = 0,
                 dataset: str = "data", test: bool = True, permutations: int = 199) -> TrialResult:
    """Hide values `reps` times with the scenario's mechanism and score the tool on each draw."""
    from amr_identifiability.bounds import BoundedOdds
    from amr_identifiability.model import MissingDataModel

    target = scenario.target
    truth = float((complete[target] == 1).mean())
    rng = np.random.default_rng(seed)
    ident = None
    draws = []
    for rep in range(reps):
        df = scenario.hide(complete, rng)
        m = MissingDataModel(df, graph=scenario.graph, target=target)
        d = Draw(status="", method=None)
        try:
            if ident is None:
                ident = m.identify()
            m._ident = ident                  # the verdict depends on the graph only
            d.status, d.method = ident.status.value, ident.method
            rec = df[target].dropna()
            d.complete_case = float((rec == 1).mean())
            if ident.status.value == "IDENTIFIED" or ident.generic:
                for est in scenario.estimators:
                    e = m.estimate(method=est, bootstrap=bootstrap, seed=seed + rep)
                    d.estimates[est] = (float(e.distribution[1]), e.intervals.get(1))
            b = m.bound(value=1)
            d.bound = (b.lower, b.upper)
            if scenario.true_odds is not None:
                g = max(1.0, float(scenario.true_odds(complete)))
                s = m.bound(value=1, assumptions=[BoundedOdds(g)], bootstrap=bootstrap, seed=seed + rep)
                d.sens_point = (s.lower, s.upper)
                if s.intervals:
                    d.sens_bound = (s.intervals["lower"][0], s.intervals["upper"][1])
                grid = [1 + 0.05 * k for k in range(0, 181)]
                d.tipping = m.sensitivity(gammas=grid, threshold=truth)["tipping_gamma"]
            if test:
                outs = m.test(permutations=permutations, seed=seed + rep)
                d.tests_run = len([o for o in outs if o.p is not None])
                d.tests_rejected = sum(bool(o.rejected) for o in outs)
        except Exception as exc:          # a trial records failures instead of stopping
            d.error = f"{type(exc).__name__}: {exc}"
        draws.append(d)
    return TrialResult(dataset, scenario, truth, draws)


# ---------------------------------------------------------------------- datasets from other fields


def field_datasets() -> dict:
    """Complete tables from four fields, each reduced to binary W (recorded), X and Y. All ship
    with statsmodels or scikit-learn, so nothing is downloaded."""
    import statsmodels.api as sm
    from sklearn.datasets import load_breast_cancer

    out = {}
    anes = sm.datasets.anes96.load_pandas().data
    out["Election survey (ANES 1996)"] = (
        "Y: voted Dole; X: household income at or above the median; W: party identification Republican-leaning",
        binarise(anes, {"W": ("PID", 4), "X": ("income", "median"), "Y": ("vote", 1)}))
    fair = sm.datasets.fair.load_pandas().data
    out["Marriage survey (Fair 1978)"] = (
        "Y: any extramarital affair; X: marriage rated 3 or lower; W: religious (3 or more of 4)",
        binarise(fair, {"W": ("religious", 3), "X": ("rate_marriage", lambda x: (x <= 3)), "Y": ("affairs", lambda x: (x > 0))}))
    rand = sm.datasets.randhie.load_pandas().data
    out["Health insurance experiment (RAND HIE)"] = (
        "Y: any outpatient visit; X: a physical limitation; W: an individual deductible plan",
        binarise(rand, {"W": ("idp", 1), "X": ("physlm", lambda x: (x > 0)), "Y": ("mdvis", lambda x: (x > 0))}))
    bc = load_breast_cancer(as_frame=True).frame
    out["Tumour biopsies (Wisconsin breast cancer)"] = (
        "Y: benign; X: mean radius at or above the median; W: mean texture at or above the median",
        binarise(bc, {"W": ("mean texture", "median"), "X": ("mean radius", "median"), "Y": ("target", 1)}))
    return out


# ---------------------------------------------------------------------- many covariates, sparse strata


def sparse_mar_trial(complete, covariates, target: str = "Y", reps: int = 40, seed: int = 0,
                     estimators=("plugin", "logistic", "aipw", "aipw_interactions")) -> dict:
    """Missing at random given many recorded covariates, with a missingness interaction that the
    main-effects models leave out: the setting where the plug-in meets empty strata and smoothed
    outcome models are misspecified. Returns bias, RMSE, interval coverage and failures per estimator."""
    from amr_identifiability.model import MissingDataModel

    cov = list(covariates)
    graph = "dag { " + "; ".join(f"{c} -> {target}; {c} -> R_{target}" for c in cov) + " }"
    truth = float((complete[target] == 1).mean())
    rng = np.random.default_rng(seed)
    coef = rng.normal(0, 0.8, len(cov))
    lin = -0.8 + complete[cov].to_numpy() @ coef + 0.8 * complete[cov[0]] * complete[cov[1]]
    pmiss = 1 / (1 + np.exp(-lin))
    out = {e: {"values": [], "covered": [], "failures": 0} for e in ("complete cases", *estimators)}
    ident = None
    for _ in range(reps):
        df = _hide(complete, rng, **{target: lambda d: pmiss})
        m = MissingDataModel(df, graph=graph, target=target)
        if ident is None:
            ident = m.identify()
        m._ident = ident
        out["complete cases"]["values"].append(float((df[target].dropna() == 1).mean()))
        for e in estimators:
            try:
                est = m.estimate(method=e)
            except (ZeroDivisionError, ValueError):
                out[e]["failures"] += 1
                continue
            out[e]["values"].append(est.distribution[1])
            if 1 in est.intervals:
                lo, hi = est.intervals[1]
                out[e]["covered"].append(lo <= truth <= hi)
    rows = {}
    for e, r in out.items():
        v = np.asarray(r["values"], dtype=float)
        rows[e] = {"bias": float(v.mean() - truth) if len(v) else None,
                   "rmse": float(np.sqrt(np.mean((v - truth) ** 2))) if len(v) else None,
                   "coverage": float(np.mean(r["covered"])) if r["covered"] else None,
                   "failures": r["failures"]}
    cells = int(np.prod([complete[c].nunique() for c in cov]))
    return {"truth": truth, "strata": cells, "rows_per_stratum": len(complete) / cells, "reps": reps, "estimators": rows}
