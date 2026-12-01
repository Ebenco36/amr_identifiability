"""The general workflow: any dataset, any m-graph, any target.

For a study (data + m-graph + column map, see amr_identifiability.study) the workflow answers, for
every partially observed variable and for the targets you name:

    what is recoverable          recoverability_map(): each variable, and the joint law
    by which theorem, and why    theorem_panel(): every criterion on its own (Corollary 2, Theorems
                                 1-3, R-factorisation, criss-cross, intervention, do-calculus with
                                 proxies, no self-censoring, fixing, fixing schedules), shadow
                                 variables, and a counterexample when nothing recovers it

and then the nine steps for each target:

    1 graphical verification    the independences the recovering criteria need, checked in the graph
    2 testability               which implications the observed data can test, which they cannot
    3 statistical testing       stratified chi-square (and Verma) tests, Holm-corrected
    4 recoverability            the engine's verdict, formula and reason
    5 estimation                every applicable estimator, bootstrap intervals, the recorded-only answer
    6 non-recoverability        a counterexample when not recoverable; otherwise the single arrows
                                that would break recovery (how fragile the answer is)
    7 partial identification    worst-case, monotone-selection and bounded-odds bounds
    8 sensitivity               a curve indexed by how far missing values may differ from the
                                method's assumption
    9 measurement design        the cheapest measurements or statements that identify the target,
                                and a re-testing (validation) plan for the missing values

`report(out)` writes all of it (Markdown and CSV); `amr-mdag study run` and
`amr-mdag recoverability` are the command-line forms. Counts below `small_cell` (when set) are
shown as limits and estimates resting on fewer events are withheld.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

STEPS = ("Graphical verification", "Testability", "Statistical testing", "Recoverability", "Estimation", "Non-recoverability",
         "Partial identification", "Sensitivity analysis", "Measurement design")
QUESTIONS = {"Graphical verification": "Does the assumed graph imply the independences recovery needs?",
             "Testability": "Can those independences be examined with the observed data?",
             "Statistical testing": "Do the observations contradict the testable restrictions?",
             "Recoverability": "Is the target uniquely determined under the assumptions?",
             "Estimation": "What is the numerical value?",
             "Non-recoverability": "Can two models fit the data and disagree (or what would break recovery)?",
             "Partial identification": "What values remain possible without the assumptions?",
             "Sensitivity analysis": "How much does the answer depend on what cannot be tested?",
             "Measurement design": "What extra information would settle it?"}


# ---------------------------------------------------------------------- graph-only tools


def dsep_table(graph, rows):
    """Graphical verification: for each (X, Y, Z, why[, do]), is X independent of Y given Z in the
    graph (after removing the arrows into `do`, when given)?"""
    import pandas as pd

    from amr_identifiability.adapters import as_mgraph

    base = as_mgraph(graph)
    out = []
    for row in rows:
        x, y, z, why = row[:4]
        do = list(row[4]) if len(row) > 4 else []
        g = base.with_changes(remove=[e for e in base.edges if e[1] in do]) if do else base
        x, y, z = ([x] if isinstance(x, str) else list(x)), ([y] if isinstance(y, str) else list(y)), list(z)
        ok = g.is_d_separated(set(x), set(y), set(z))
        out.append({"claim": f"{', '.join(x)} ⊥⊥ {', '.join(y)}" + (f" | {', '.join(z)}" if z else "") + (f"  in do({', '.join(do)})" if do else ""),
                    "implied by the graph": ok, "why it matters": why})
    return pd.DataFrame(out)


def recoverability_map(graph, targets: Sequence[str] | None = None, time_limit: float = 60.0):
    """For every partially observed variable (or `targets`), and for the joint law: is it
    recoverable, by which criterion, with which formula, and why. Graph only: no data needed."""
    import pandas as pd

    from amr_identifiability.adapters import as_mgraph
    from amr_identifiability.engine import full_law, recover

    g = as_mgraph(graph)
    names = list(targets) if targets else sorted(g.partially_observed)
    rows = []
    for v in names:
        r = recover(g, [v], time_limit=time_limit)
        rows.append({"query": f"P({v})", "recoverable": {True: "yes", False: "no", None: "undecided"}[r["recoverable"]],
                     "by": r.get("method") or "", "formula": r.get("text") or "", "why": r.get("reason") or ""})
    part = sorted(g.partially_observed)
    if len(part) > 1:
        r = recover(g, part + sorted(g.fully_observed), time_limit=time_limit)
        rows.append({"query": "the joint law of every variable", "recoverable": {True: "yes", False: "no", None: "undecided"}[r["recoverable"]],
                     "by": r.get("method") or "", "formula": (r.get("text") or "")[:400], "why": r.get("reason") or ""})
    fl = full_law(g)
    if fl is not None:
        rows.append({"query": "the full law p(V, R)", "recoverable": "yes" if fl["identified"] else "no",
                     "by": "Nabi, Bhattacharya & Shpitser 2020", "formula": "", "why": fl["text"]})
    return pd.DataFrame(rows)


def theorem_panel(graph, target: str, given: Sequence[str] = (), time_limit: float = 30.0, counterexample: bool = True):
    """Every criterion on its own for P(target | given), plus shadow variables and a counterexample
    when none recovers it. Graph only."""
    import pandas as pd

    from amr_identifiability.adapters import as_mgraph
    from amr_identifiability.engine import criteria

    g = as_mgraph(graph)
    rows = [{"criterion": c["criterion"], "source": c["paper"], "verdict": c["verdict"], "formula": c.get("formula") or "",
             "why": c.get("detail") or ""} for c in criteria(g, [target], list(given), time_limit=time_limit)]
    if not given:
        from amr_identifiability.shadow import find_shadow

        sh = find_shadow(g, target, sorted(g.fully_observed | g.partially_observed))
        rows.append({"criterion": "Shadow variables (generic identification)", "source": "d'Haultfoeuille 2010; Miao & Tchetgen Tchetgen 2016",
                     "verdict": "identifies (generically)" if sh else "does not apply", "formula": "",
                     "why": sh["text"] if sh else "no variable recorded for everyone, associated with the target and independent of its "
                                                  "indicator given it"})
    engine_verdict = next((r for r in rows if r["criterion"].startswith("Engine")), {})
    if counterexample and engine_verdict.get("verdict") != "recovers":
        rows.append(_counterexample_row(g, target, given))
    return pd.DataFrame(rows)


def _counterexample_row(g, target, given):
    from amr_identifiability.witness import counterexample

    base = {"criterion": "Counterexample (two models, same observed law, different target)", "source": "Mohan & Pearl 2021, Section 4"}
    try:
        w = counterexample(g, [target], list(given), seed=0)
    except ValueError as exc:                           # too many nodes to enumerate the joint law
        return {**base, "verdict": "not attempted", "formula": "", "why": str(exc)}
    if w.found:
        return {**base, "verdict": "proves not recoverable", "formula": "",
                "why": f"observed laws equal to {w.observed_gap:.1e}; the target differs by {w.target_gap:.3f}"}
    return {**base, "verdict": "none found", "formula": "", "why": w.note or "no pair found (this does not prove recovery)"}


def fragility(graph, target: str, time_limit: float = 20.0, limit: int = 40):
    """For a recoverable target: the single added arrows into the target's indicator (or a hidden
    common cause of the target and its indicator) that would make it unrecoverable. These are the
    assumptions recovery rests on, stated as arrows that must be absent."""
    import pandas as pd

    from amr_identifiability.adapters import as_mgraph
    from amr_identifiability.engine import recover

    g = as_mgraph(graph)
    r = f"R_{target}"
    proxies = {n for n in g.nodes if n.endswith("_star")}
    cands = [(v, r) for v in sorted(g.nodes) if v != r and v not in proxies and (v, r) not in g.edges][:limit]
    rows = []
    for a, b in cands:
        try:
            v = recover(g.with_changes(add=[(a, b)]), [target], time_limit=time_limit)
        except ValueError:
            continue
        if v["recoverable"] is not True:
            rows.append({"if this arrow were present": f"{a} → {b}", "result": "not recoverable" if v["recoverable"] is False else "undecided",
                         "why": (v.get("reason") or "")[:160]})
    hidden = g.with_changes(add=[("U_hidden", target), ("U_hidden", r)], latent=["U_hidden"])
    v = recover(hidden, [target], time_limit=time_limit)
    if v["recoverable"] is not True:
        rows.append({"if this arrow were present": f"a hidden common cause of {target} and {r}", "result": "not recoverable",
                     "why": (v.get("reason") or "")[:160]})
    return pd.DataFrame(rows, columns=["if this arrow were present", "result", "why"])


# ---------------------------------------------------------------------- data tools


def testability(model, permutations: int = 0, alpha: float = 0.05):
    """Every independence the graph implies, split into those the observed data can test (with
    the result) and those they cannot (Mohan & Pearl 2014)."""
    import pandas as pd

    from amr_identifiability.engine import classify

    rows = []
    for t in model.test(permutations=permutations, alpha=alpha):
        rows.append({"claim": t.statement, "testable": True, "n": t.n, "chi-square": None if t.x2 is None else round(t.x2, 2),
                     "df": t.df, "p": t.p, "p (Holm)": t.p_holm, "rejected": t.rejected, "note": t.note})
    info = classify(model.graph)
    for u in info.get("testability", {}).get("untestable", []):
        rows.append({"claim": u["statement"], "testable": False, "n": None, "chi-square": None, "df": None, "p": None,
                     "p (Holm)": None, "rejected": None, "note": "involves a value that is never observed when it matters"})
    cols = ["claim", "testable", "n", "chi-square", "df", "p", "p (Holm)", "rejected", "note"]
    out = pd.DataFrame(rows, columns=cols)
    out["testable"] = out["testable"].astype(bool)
    return out


def testability_untested(model):
    """The testability catalogue without running the tests (settings.test = False)."""
    import pandas as pd

    from amr_identifiability.engine import classify

    rows = [{"claim": u["statement"], "testable": False, "note": "untestable"} for u in classify(model.graph).get("testability", {}).get("untestable", [])]
    out = pd.DataFrame(rows, columns=["claim", "testable", "n", "chi-square", "df", "p", "p (Holm)", "rejected", "note"])
    out["testable"] = out["testable"].astype(bool)
    return out


def tilt_curve(observed, q_hat: float, gammas=(1, 1.25, 1.5, 2, 3, 5), target: str = "B", value=1):
    """Sensitivity around a recovered estimate of P(target = value): the method implies a share
    p_m among the missing values; let their true odds be up to Gamma times, or 1/Gamma of, the
    implied odds. Gamma = 1 reproduces the estimate."""
    import pandas as pd

    rec = observed[target].notna()
    m = 1 - rec.mean()
    p_rec = (observed.loc[rec, target] == value).mean()
    if m <= 0:
        return pd.DataFrame([{"Γ": g, "lower": q_hat, "upper": q_hat} for g in gammas])
    p_m = float(np.clip((q_hat - (1 - m) * p_rec) / m, 1e-9, 1 - 1e-9))
    logit = np.log(p_m / (1 - p_m))
    rows = []
    for g in gammas:
        lo, hi = (float((1 - m) * p_rec + m / (1 + np.exp(-(logit + sgn * np.log(g))))) for sgn in (-1, 1))
        rows.append({"Γ": g, "lower": lo, "upper": hi})
    return pd.DataFrame(rows)


def evaluate_formula(model, expr: dict, values: Mapping[str, int], bootstrap: int = 0, seed: int = 0, level: float = 0.95):
    """An engine formula evaluated on the model's data by plug-in frequencies, with a percentile
    bootstrap interval when `bootstrap` > 0."""
    from amr_identifiability.estimand import evaluate
    from amr_identifiability.prevalence import Coded, _domains, expression_columns

    frame = model.frame()
    binding = expression_columns(expr)
    coded = Coded.from_frame(frame, sorted(binding))
    domains = _domains(binding, coded)
    point = float(evaluate(expr, coded.table(), dict(values), domains=domains))
    if not bootstrap:
        return point, None
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(bootstrap):
        rows = rng.integers(0, len(frame), len(frame))
        try:
            draws.append(float(evaluate(expr, coded.subset(rows).table(), dict(values), domains=domains)))
        except (ZeroDivisionError, ValueError, FloatingPointError):
            continue
    a = (1 - level) / 2
    return point, (float(np.quantile(draws, a)), float(np.quantile(draws, 1 - a)))


def workflow_table(results: Mapping[str, str]):
    import pandas as pd

    return pd.DataFrame([{"step": k, "question": QUESTIONS[k], "answer": results.get(k, "")} for k in STEPS])


# ---------------------------------------------------------------------- the workflow


@dataclass
class Settings:
    bootstrap: int = 200
    time_limit: float = 60.0
    small_cell: int | None = None
    gammas: tuple = (1, 1.25, 1.5, 2, 3, 5)
    design_budget: int = 1000
    seed: int = 0
    test: bool = True

    @classmethod
    def from_dict(cls, d: Mapping | None) -> "Settings":
        d = dict(d or {})
        known = {"bootstrap", "time_limit", "small_cell", "gammas", "design_budget", "seed", "targets", "test"}
        extra = sorted(set(d) - known)
        if extra:
            raise ValueError(f"[analysis] has unknown option {', '.join(extra)}; expected {sorted(known)}")
        d.pop("targets", None)
        if "gammas" in d:
            d["gammas"] = tuple(float(g) for g in d["gammas"])
        return cls(**d)


@dataclass
class TargetResult:
    target: str
    answers: dict = field(default_factory=dict)
    tables: dict = field(default_factory=dict)
    text: dict = field(default_factory=dict)


def _pct(x):
    return "" if x is None or x != x else f"{100 * x:.2f}%"


def _limit(n, small):
    """A count under disclosure control."""
    if small is None or n is None or n != n:
        return n
    return f"<{small}" if 0 < n < small else n


class Workflow:
    """The nine steps for each target of a study, plus the recoverability map and theorem panels."""

    def __init__(self, data, graph, targets: Sequence[str], settings: Settings | None = None, given: Sequence[str] = (),
                 cluster: str | None = None, name: str = "study", max_levels: int | None = 20):
        from amr_identifiability.adapters import as_mgraph

        self.data, self.graph = data, as_mgraph(graph)
        self.targets, self.given, self.cluster, self.name = list(targets), list(given), cluster, name
        self.settings = settings or Settings()
        self.max_levels = max_levels          # most distinct values a variable may take (None: no limit)

    @classmethod
    def from_study(cls, study, targets: Sequence[str] | None = None, settings: Settings | None = None) -> "Workflow":
        study.check().raise_for_errors()
        m = study.model
        analysis = getattr(study, "analysis", {}) or {}
        targets = list(targets or analysis.get("targets") or [study.target])
        return cls(m.data, m.graph, targets, settings or Settings.from_dict(analysis), given=list(m.given), cluster=m.cluster,
                   name=study.name, max_levels=getattr(study, "max_levels", 20))

    def model(self, target: str):
        from amr_identifiability.model import MissingDataModel

        return MissingDataModel(self.data, graph=self.graph, target=target, given=self.given, cluster=self.cluster,
                                max_levels=self.max_levels)

    # ------------------------------------------------------------------ the nine steps

    def run(self, target: str) -> TargetResult:
        import pandas as pd

        from amr_identifiability.model import Status

        s, res = self.settings, TargetResult(target)
        m = self.model(target)
        A, T, X = res.answers, res.tables, res.text
        partial = target in self.graph.partially_observed
        rt = f"R_{target}"

        # panels first: the verification step checks what the recovering criteria need
        panel = theorem_panel(self.graph, target, self.given, time_limit=min(s.time_limit, 60))
        T["theorem panel"] = panel
        recovering = panel[panel.verdict.str.startswith(("recovers", "identifies")) & ~panel.criterion.str.startswith("Engine")]

        # 1 graphical verification
        rows = []
        if partial:
            fo = sorted(v for v in self.graph.fully_observed if v in self.data)
            rows.append((target, rt, [], "the recorded values alone are representative (direct recovery)"))
            if fo:
                rows.append((target, rt, fo, "representative within the fully observed variables (conditional recovery)"))
            others = sorted((self.graph.fully_observed | self.graph.partially_observed | self.graph.indicators) - {target, rt})
            rows.append((rt, target, others, "no self-censoring: the indicator does not depend on its own value"))
        T["graphical verification"] = dsep_table(self.graph, rows) if rows else pd.DataFrame()
        A["Graphical verification"] = ("; ".join(f"{r.claim}: {r['implied by the graph']}" for _, r in T["graphical verification"].iterrows())
                                       if rows else "the target is fully observed")

        # 2, 3 testability and tests
        tests = testability(m) if s.test else testability_untested(m)
        if s.small_cell:
            tests["n"] = tests["n"].map(lambda n: _limit(n, s.small_cell))
        T["testability"] = tests
        tested = tests[tests.testable]
        A["Testability"] = (f"{int(tests.testable.sum())} testable, {int((~tests.testable).sum())} untestable"
                            + (": " + "; ".join(tests.loc[~tests.testable, "claim"]) if (~tests.testable).any() else ""))
        A["Statistical testing"] = ("nothing to test" if tested.empty else
                                    f"{int(tested.rejected.sum())} of {len(tested)} rejected (Holm); smallest p = {tested.p.min():.3g}")

        # 4 recoverability
        ident = m.identify(time_limit=s.time_limit)
        X["recoverability"] = f"{ident.status.value} by {ident.method}: {ident.formula or ident.reason}"
        A["Recoverability"] = (f"{ident.status.value} by {ident.method}" + (f": {ident.formula}" if ident.formula else f" ({ident.reason})")
                               + (f"; criteria that recover it: {', '.join(recovering.criterion)}" if len(recovering) else ""))

        # 6 non-recoverability / fragility (graph only: once for the query)
        if ident.status is Status.IDENTIFIED and partial:
            fr = fragility(self.graph, target, time_limit=min(s.time_limit, 20))
            T["fragility"] = fr
            A["Non-recoverability"] = (f"recoverable; {len(fr)} single added arrows would break it: " + "; ".join(fr["if this arrow were present"][:6])
                                       if len(fr) else "recoverable; no single added arrow into its indicator breaks it")
        elif partial:
            ce = panel[panel.criterion.str.startswith("Counterexample")]
            A["Non-recoverability"] = ce.iloc[0]["verdict"] + ": " + ce.iloc[0]["why"] if len(ce) else ident.reason
        else:
            A["Non-recoverability"] = "the target is fully observed"

        # 5, 7, 8, 9: numbers, once for each level of the conditioning variables (P(target | given = level))
        est, bnd, sen, des, summ = [], [], [], [], {"Estimation": [], "Partial identification": [], "Sensitivity analysis": [], "Measurement design": []}
        levels = self._given_levels()
        for gv in levels:
            label = ", ".join(f"{k} = {v}" for k, v in gv.items())
            part = self._numbers(target, ident, partial, gv, label)
            est += part["estimation"]; bnd += part["bounds"]; sen += part["sensitivity"]; des += part["design"]
            for k in summ:
                summ[k].append(((label + ": ") if label else "") + part["answers"][k])
        if len(levels) > self.MAX_LEVELS_SHOWN:
            for k in summ:
                summ[k] = summ[k][: self.MAX_LEVELS_SHOWN] + [f"... {len(levels) - self.MAX_LEVELS_SHOWN} more levels in the tables"]
        T["estimation"], T["bounds"], T["sensitivity"], T["design"] = (pd.DataFrame(x) for x in (est, bnd, sen, des))
        for k, v in summ.items():
            A[k] = " | ".join(v)
        T["workflow"] = workflow_table(A)
        return res

    MAX_LEVELS: int = 24
    MAX_LEVELS_SHOWN: int = 6

    def _given_levels(self) -> list[dict]:
        """[{}] for an unconditional target; otherwise every combination of the given variables'
        recorded values (at most MAX_LEVELS)."""
        if not self.given:
            return [{}]
        import itertools

        values = []
        for g in self.given:
            if g not in self.data:
                raise ValueError(f"given variable {g!r} is not in the data")
            values.append(sorted(self.data[g].dropna().unique().tolist(), key=str))
        combos = [dict(zip(self.given, c)) for c in itertools.product(*values)]
        if len(combos) > self.MAX_LEVELS:
            raise ValueError(f"{len(combos)} combinations of {', '.join(self.given)}: condition on fewer variables or coarser levels "
                             f"(at most {self.MAX_LEVELS})")
        return combos

    def _numbers(self, target, ident, partial, gv: dict, label: str) -> dict:
        """Estimation, bounds, sensitivity and design for P(target | gv)."""
        import pandas as pd  # noqa: F401

        from amr_identifiability.bounds import BoundedOdds, MonotoneSelection, WorstCase
        from amr_identifiability.model import MissingDataModel, Status

        s, rt = self.settings, f"R_{target}"
        mask = np.ones(len(self.data), dtype=bool)
        for g, v in gv.items():
            mask &= (self.data[g] == v).to_numpy()
        sub = self.data[mask].reset_index(drop=True)
        m = MissingDataModel(self.data, graph=self.graph, target=target, given=gv if gv else self.given, cluster=self.cluster,
                             max_levels=self.max_levels)
        tag = {"given": label} if label else {}
        out = {"estimation": [], "bounds": [], "sensitivity": [], "design": [], "answers": {}}
        A = out["answers"]
        value = m._default_value(None)
        rec = sub[target].notna() if target in sub else None
        naive = float((sub.loc[rec, target] == value).mean()) if rec is not None and rec.any() else None
        events = int((sub.loc[rec, target] == value).sum()) if rec is not None else 0

        # the values reported: the one asked for (1, or the last level) for a binary target, every level otherwise
        levels_t = sorted(self.data[target].dropna().unique().tolist(), key=str) if target in self.data else [value]
        values = levels_t if len(levels_t) > 2 else [value]

        def name(v):
            return f"P({target} = {v}" + (f" | {label})" if label else ")")

        # 5 estimation: one fit per method gives every value
        q_hat, fits = {}, {}
        if s.small_cell and events < s.small_cell:
            A["Estimation"] = f"withheld: fewer than {s.small_cell} recorded {target} = {value}"
        else:
            methods = ["plugin"] if ident.status is Status.IDENTIFIED else []
            if ident.generic and not gv:
                methods.append("shadow")
            for meth in methods:
                try:
                    fits[meth] = m.estimate(method=meth, bootstrap=s.bootstrap, seed=s.seed)
                except Exception as exc:                                      # noqa: BLE001 - reported, not raised
                    fits[meth] = exc
            rows = []
            for v in values:
                nv = float((sub.loc[rec, target] == v).mean()) if rec is not None and rec.any() else None
                for meth, e in fits.items():
                    if isinstance(e, Exception):
                        rows.append({**tag, "quantity": name(v), "method": meth, "estimate": "", "95% interval": f"not defined: {e}"})
                        continue
                    pv = e.distribution.get(v)
                    lo, hi = e.intervals.get(v, (None, None))
                    rows.append({**tag, "quantity": name(v), "method": meth, "estimate": _pct(pv), "95% interval": f"{_pct(lo)} to {_pct(hi)}"})
                    q_hat.setdefault(v, pv)
                rows.append({**tag, "quantity": name(v), "method": "recorded values only", "estimate": _pct(nv), "95% interval": ""})
            out["estimation"] = rows
            shown = [r for r in rows if r["method"] != "recorded values only" and r["estimate"]]
            A["Estimation"] = ("; ".join(f"{r['quantity']} {r['method']}: {r['estimate']} ({r['95% interval']})" for r in shown)
                               or "no point estimate: not recoverable") + f"; recorded only {name(value)} = {_pct(naive)}"

        # 7 bounds, for each value
        for v in values:
            for bname, a in [("worst case", [WorstCase()]), ("missing values less often = value", [MonotoneSelection("missing_lower")]),
                             ("missing values more often = value", [MonotoneSelection("missing_higher")]), ("odds differ by at most 2", [BoundedOdds(2.0)])]:
                try:
                    b = m.bound(value=v, assumptions=a)
                    out["bounds"].append({**tag, "quantity": name(v), "assumption": bname, "lower": _pct(b.lower), "upper": _pct(b.upper)})
                except Exception as exc:                                      # noqa: BLE001
                    out["bounds"].append({**tag, "quantity": name(v), "assumption": bname, "lower": "", "upper": f"not defined: {exc}"})
        first = out["bounds"][0]
        A["Partial identification"] = f"{first['quantity']}: worst case {first['lower']} to {first['upper']}"

        # 8 sensitivity, for each value
        if q_hat and partial and len(sub):
            texts = []
            for v in values:
                if v not in q_hat or q_hat[v] is None:
                    continue
                curve = tilt_curve(sub, q_hat[v], s.gammas, target=target, value=v)
                out["sensitivity"] += [{**tag, "quantity": name(v), "Γ": r["Γ"], "lower": _pct(r.lower), "upper": _pct(r.upper)} for _, r in curve.iterrows()]
                nv = float((sub.loc[rec, target] == v).mean())
                tip = next((r["Γ"] for _, r in curve.iterrows() if r.lower <= nv <= r.upper), None)
                i = min(3, len(curve) - 1)
                texts.append(f"{name(v)} around the estimate, Γ = {curve.iloc[i]['Γ']:g}: {_pct(curve.iloc[i].lower)} to "
                             f"{_pct(curve.iloc[i].upper)}; the recorded-only answer needs Γ ≥ {tip}")
            A["Sensitivity analysis"] = "; ".join(texts)
        elif partial:
            try:
                texts = []
                for v in values:
                    sens = m.sensitivity(gammas=s.gammas, value=v)
                    out["sensitivity"] += [{**tag, "quantity": name(v), "Γ": g, "lower": _pct(l), "upper": _pct(u)} for g, l, u in sens["rows"]]
                    texts.append(f"{name(v)} missing at random given {', '.join(sens['within']) or 'nothing'} (Γ = 1): {_pct(sens['rows'][0][1])}; "
                                 f"Γ = {sens['rows'][-1][0]:g}: {_pct(sens['rows'][-1][1])} to {_pct(sens['rows'][-1][2])}")
                A["Sensitivity analysis"] = "; ".join(texts)
            except Exception as exc:                                          # noqa: BLE001
                A["Sensitivity analysis"] = f"not defined: {exc}"
        else:
            A["Sensitivity analysis"] = "the target is fully observed"

        # 9 measurement design (on this level's records)
        if partial and len(sub):
            from amr_identifiability.design import Strategy, cheapest

            strata = sorted(p for p in self.graph.parents(rt) if p in self.graph.fully_observed and p in sub and p not in gv) if rt in self.graph.nodes else []
            msub = MissingDataModel(sub, graph=self.graph, target=target, cluster=self.cluster, max_levels=self.max_levels)
            plan = msub.validation_plan(strata, budget=s.design_budget)
            alloc = {k: _limit(v, s.small_cell) for k, v in plan.allocation.items()}
            strategies = [Strategy(f"measure {u}", 2.0, measure=(u,)) for u in sorted(self.graph.latent)]
            strategies += [Strategy(f"rule out {a} → {rt}", 1.0, remove=((a, rt),)) for a in sorted(self.graph.parents(rt))
                           if a not in self.graph.fully_observed] if rt in self.graph.nodes else []
            plans = []
            if ident.status is not Status.IDENTIFIED and strategies:
                opts = m.design(strategies[:8], max_size=2, time_limit=min(s.time_limit, 30))
                plans = [" + ".join(o.strategies) for o in cheapest(opts)]
            out["design"] = [{**tag, "re-tests per stratum of " + (", ".join(strata) or "nothing"): str(alloc),
                              "worst-case width before": _pct(plan.width_before), "after (plus sampling error)": f"{_pct(plan.width_after)} "
                              f"(± {_pct(plan.se_after)})", "structural plans that identify it": "; ".join(plans) or "-"}]
            A["Measurement design"] = (f"re-testing {sum(plan.allocation.values())} missing values cuts the worst-case width from "
                                       f"{_pct(plan.width_before)} to {_pct(plan.width_after)} ± {_pct(plan.se_after)}"
                                       + (f"; or, in the graph: {' / '.join(plans)}" if plans else ""))
        else:
            A["Measurement design"] = "the target is fully observed"
        return out

    # ------------------------------------------------------------------ the report

    def report(self, out_dir, notebook: bool = False) -> Path:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        rmap = recoverability_map(self.graph, time_limit=self.settings.time_limit)
        rmap.to_csv(out / "recoverability.csv", index=False)
        L = [f"# {self.name}: what is recoverable, by which theorem, and why", "",
             f"Graph: {len(self.graph.nodes)} nodes; fully observed {', '.join(sorted(self.graph.fully_observed)) or 'none'}; partially observed "
             f"{', '.join(sorted(self.graph.partially_observed)) or 'none'}; latent {', '.join(sorted(self.graph.latent)) or 'none'}. "
             f"{len(self.data):,} records." + (f" Counts below {self.settings.small_cell} are shown as limits." if self.settings.small_cell else ""), "",
             "## Recoverability map", "", _md(rmap), ""]
        for t in self.targets:
            r = self.run(t)
            folder = out / f"target_{t}"
            folder.mkdir(exist_ok=True)
            for name, tab in r.tables.items():
                if len(tab):
                    tab.to_csv(folder / f"{name.replace(' ', '_')}.csv", index=False)
            L += [f"## Target P({t})", "", "### The nine steps, answered", "", _md(r.tables["workflow"]), "",
                  "### Every criterion on its own", "", _md(r.tables["theorem panel"]), ""]
            for name in ("graphical verification", "testability", "estimation", "fragility", "bounds", "sensitivity", "design"):
                if name in r.tables and len(r.tables[name]):
                    L += [f"### {name.capitalize()}", "", _md(r.tables[name]), ""]
        path = out / "report.md"
        path.write_text("\n".join(L) + "\n")
        return path


def _md(frame) -> str:
    if frame is None or not len(frame):
        return "(none)"
    head = [str(c) for c in frame.columns]
    clean = lambda v: "" if v is None or (isinstance(v, float) and v != v) else str(v).replace("|", "\\|").replace("\n", " ")  # noqa: E731
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
                     + ["| " + " | ".join(clean(v) for v in r) + " |" for r in frame.itertuples(index=False)])


# ---------------------------------------------------------------------- a notebook for any study

STEP_NOTES = {
    "Graphical verification": "Each claim is read off the graph by d-separation. Recovery needs the target to be independent of its "
                              "own missingness indicator, given what the formula conditions on.",
    "Testability": "A testable claim involves only values that are observed whenever it needs them. The untestable ones, typically "
                   "'the target is independent of its indicator given ...', are what recovery rests on: no data can check them.",
    "Statistical testing": "Stratified chi-square tests (and Verma tests after interventions), Holm-corrected. A rejection says the graph "
                           "is wrong somewhere; with large samples, small departures are rejected too.",
    "Recoverability": "The engine's verdict, its formula, and every criterion on its own (the theorem panel above).",
    "Estimation": "The formula evaluated on the data, with a bootstrap interval, beside the answer from recorded values only.",
    "Non-recoverability": "When not recoverable: two models that fit the data equally and disagree on the target. When recoverable: "
                          "the single arrows whose presence would break it, i.e. the assumptions the answer rests on.",
    "Partial identification": "Bounds that need no assumption about why values are missing (worst case), then progressively stronger ones.",
    "Sensitivity analysis": "How far the answer moves if missing values differ from what the method assumes, by an odds factor Γ.",
    "Measurement design": "Re-measuring a random sample of the missing values, or measuring what the graph leaves latent, and what each buys.",
}


def write_notebook(study_file, out, targets: Sequence[str] | None = None, run: bool = True) -> Path:
    """A step-by-step notebook for a study file: the recoverability map, every criterion for each
    target, and the nine steps with their tables, ready to edit and rerun."""
    import nbformat as nbf

    study_file = Path(study_file).resolve()
    cells = [nbf.v4.new_markdown_cell(
        f"# {study_file.stem}: what is recoverable, by which theorem, and why\n\nBuilt by `amr-mdag study notebook` from "
        f"`{study_file.name}`. Edit the study file (data, graph, column map, `[analysis]`) and rerun.\n\n"
        "| Step | Question |\n|---|---|\n" + "\n".join(f"| {k} | {QUESTIONS[k]} |" for k in STEPS))]
    cells.append(nbf.v4.new_code_cell(
        "import pandas as pd\nfrom IPython.display import display, Markdown\n"
        "from amr_identifiability.study import Study\nfrom amr_identifiability.workflow import Workflow, recoverability_map\n"
        "pd.set_option('display.max_colwidth', 120); pd.set_option('display.width', 160)\n"
        f"study = Study.from_file({str(study_file)!r})\nprint(study.check())\n"
        f"wf = Workflow.from_study(study, targets={list(targets) if targets else None!r})\n"
        "print('targets:', wf.targets)"))
    cells.append(nbf.v4.new_markdown_cell("## What is recoverable\n\nEvery partially observed variable, the joint law and the full law, "
                                          "from the graph alone."))
    cells.append(nbf.v4.new_code_cell("recoverability_map(wf.graph, time_limit=wf.settings.time_limit)"))
    cells.append(nbf.v4.new_code_cell("results = {t: wf.run(t) for t in wf.targets}"))
    cells.append(nbf.v4.new_markdown_cell("## For each target: every criterion on its own, then the nine steps"))
    cells.append(nbf.v4.new_code_cell(
        "for t, r in results.items():\n"
        "    display(Markdown(f'### P({t}): every criterion on its own'))\n"
        "    display(r.tables['theorem panel'])\n"
        "    display(Markdown(f'### P({t}): the nine steps, answered'))\n"
        "    display(r.tables['workflow'])"))
    for step, table in (("Graphical verification", "graphical verification"), ("Testability", "testability"),
                        ("Estimation", "estimation"), ("Non-recoverability", "fragility"), ("Partial identification", "bounds"),
                        ("Sensitivity analysis", "sensitivity"), ("Measurement design", "design")):
        cells.append(nbf.v4.new_markdown_cell(f"## {step}\n\n{STEP_NOTES[step]}"))
        cells.append(nbf.v4.new_code_cell(
            f"for t, r in results.items():\n    if {table!r} in r.tables and len(r.tables[{table!r}]):\n"
            f"        display(Markdown(f'**P({{t}})**')); display(r.tables[{table!r}])"))
    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if run:
        from nbclient import NotebookClient

        NotebookClient(nb, timeout=3600, kernel_name="python3", resources={"metadata": {"path": str(study_file.parent)}}).execute()
    nbf.write(nb, out)
    return out
