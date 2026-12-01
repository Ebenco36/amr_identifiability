"""MissingDataModel: one object for a missing-data question, in the style of DoWhy's CausalModel.

    from amr_identifiability.model import MissingDataModel

    m = MissingDataModel(df, graph="dag { ... }", target="Y")   # df: NaN where a value is missing
    ident = m.identify()          # status, formula, method, the reason or a proof
    tests = m.test()              # the graph's testable implications, tested on the data
    est   = m.estimate()          # P(Y = y) by the formula (plug-in and logistic factors), or
                                  # method="pattern" / "pattern_loglinear" under no self-censoring,
                                  # "ccmv_ipw" / "ccmv_pm" / "ccmv_dr" under CCMV (no graph needed)
    b     = m.bound()             # sharp bounds without the graph (Manski), or under assumptions
    sens  = m.sensitivity()       # bounds as missing and recorded values are allowed to differ
    print(m.report())

Statuses (Status):
    IDENTIFIED              the formula recovers the target from the observed data
    NON_IDENTIFIED          a proof (Theorem 3 of Mohan & Pearl 2021) that no formula exists
    PARTIALLY_IDENTIFIED    only bounds, from bound() or sensitivity()
    UNRESOLVED              no implemented criterion decides; never reported as non-identified
    INVALID_SPECIFICATION   the graph, the data or the target do not fit together

The graph uses this package's conventions: an indicator R_X (1 = missing) makes X partially
observed; latent nodes are not in the data. Any form adapters.as_mgraph reads is accepted,
DoWhy and networkx graphs included. Values are recoded to 0..k-1 internally; results are
reported in the data's own values.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np

from amr_identifiability.adapters import as_mgraph
from amr_identifiability.mgraph import PROXY_SUFFIX, R_PREFIX, MGraph


def pd_true(n):
    import pandas as pd

    return pd.Series(np.ones(n, dtype=bool))


class Status(str, enum.Enum):
    IDENTIFIED = "IDENTIFIED"
    NON_IDENTIFIED = "NON_IDENTIFIED"
    PARTIALLY_IDENTIFIED = "PARTIALLY_IDENTIFIED"
    UNRESOLVED = "UNRESOLVED"
    INVALID_SPECIFICATION = "INVALID_SPECIFICATION"


class SpecificationError(ValueError):
    pass


@dataclass
class Identification:
    status: Status
    query: str
    method: str | None = None
    formula: str | None = None
    latex: str | None = None
    expr: dict | None = None
    reason: str = ""
    certificate: str | None = None      # the proof, when NON_IDENTIFIED
    full_law: bool | None = None        # is p(V, R) identified? None: not decided
    full_law_source: str | None = None
    full_law_witnesses: list = field(default_factory=list)   # why not: self-censoring, colluder, colluding path
    timed_out: bool = False
    generic: dict | None = None         # identified for almost every distribution (shadow variables), when not recoverable

    def __str__(self) -> str:
        lines = [f"{self.query}: {self.status.value}" + (f" ({self.method})" if self.method else "")]
        if self.formula:
            lines.append(f"  {self.query} = {self.formula}")
        lines.append(f"  {self.reason}")
        if self.generic:
            lines.append(f"  Generically identified: {self.generic['text']}")
        return "\n".join(lines)


@dataclass
class Estimate:
    target: str
    method: str
    distribution: dict          # value -> estimated probability
    complete_case: dict         # value -> share among records with the target recorded
    n: int
    n_recorded: int
    intervals: dict = field(default_factory=dict)   # value -> (low, high), bootstrap percentile
    note: str = ""

    def __str__(self) -> str:
        parts = [f"P({self.target} = {v}) = {p:.4f}" + (f" [{self.intervals[v][0]:.4f}, {self.intervals[v][1]:.4f}]" if v in self.intervals else "")
                 + f" (complete cases {self.complete_case.get(v, float('nan')):.4f})" for v, p in self.distribution.items()]
        return f"{self.method}: " + "; ".join(parts)


@dataclass
class EstimatorChoice:
    """One row of MissingDataModel.plan(): does an estimator apply here, and on what assumption."""
    method: str
    applies: bool
    assumption: str             # "graph", "graph (generic)" or "CCMV"
    reason: str

    def __str__(self) -> str:
        return f"{'yes' if self.applies else ' no'}  {self.method:18} [{self.assumption}] {self.reason}"


@dataclass
class AutoEstimate:
    """estimate("auto"): every applicable estimator on the same bootstrap replicates, and how far
    the graph's routes agree. Under the graph every route targets the same number, so a difference
    larger than sampling error means an assumption of one route fails, a smoothing model is
    misspecified, or cells are sparse."""
    target: str
    value: object
    rows: list                  # dicts: method, assumption, estimate, interval, distribution, failed_share, note
    differences: list           # dicts: method, reference, difference, interval, p, p_holm, disagrees
    complete_case: float
    skipped: list               # EstimatorChoice rows that do not apply
    bootstrap: int
    level: float
    reference: str | None = None

    @property
    def agree(self) -> bool | None:
        """True when no graph-based estimator differs from the reference beyond sampling error."""
        return None if not self.differences else not any(d["disagrees"] for d in self.differences)

    def to_frame(self):
        import pandas as pd

        diff = {d["method"]: d for d in self.differences}
        return pd.DataFrame([{"method": r["method"], "assumption": r["assumption"], "estimate": r["estimate"],
                              "low": (r["interval"] or (None, None))[0], "high": (r["interval"] or (None, None))[1],
                              f"difference from {self.reference}": diff.get(r["method"], {}).get("difference"),
                              "p (Holm)": diff.get(r["method"], {}).get("p_holm"), "note": r["note"]} for r in self.rows])

    def __str__(self) -> str:
        pct = f"{self.level:.0%}"
        lines = [f"P({self.target} = {self.value}): {len(self.rows)} estimators, {self.bootstrap} paired bootstrap replicates "
                 f"({pct} intervals); complete cases {self.complete_case:.4f}"]
        for r in self.rows:
            iv = f"[{r['interval'][0]:.4f}, {r['interval'][1]:.4f}]" if r["interval"] else "(no interval)"
            est = "failed" if r["estimate"] is None else f"{r['estimate']:.4f}"
            lines.append(f"  {r['method']:18} {est:>8} {iv:20} [{r['assumption']}]" + (f"  {r['note']}" if r["note"] else ""))
        if self.differences:
            lines.append(f"  route agreement, each against {self.reference} (paired bootstrap, Holm; "
                         f"flagged above {self.differences[0]['tolerance']:.4f}):")
            for d in self.differences:
                iv = f"[{d['interval'][0]:+.4f}, {d['interval'][1]:+.4f}]" if d["interval"] else ""
                flag = d["status"]
                lines.append(f"    {d['method']:18} {d['difference']:+.4f} {iv:20} p(Holm) {d['p_holm']:.3g}  {flag}")
            lines.append("  " + ("the graph's routes agree within sampling error" if self.agree else
                                 "the routes disagree: an assumption of one route fails, a smoothing model is misspecified, "
                                 "or cells are sparse; see each estimator's note"))
        elif not [r for r in self.rows if r["assumption"].startswith("graph")]:
            lines.append("  no estimator recovers the target under the graph: report bound() and sensitivity()")
        elif len([r for r in self.rows if r["assumption"].startswith("graph")]) == 1:
            lines.append("  one graph-based estimator applies, so route agreement cannot be checked")
        if self.skipped:
            lines.append("  not applicable: " + "; ".join(f"{c.method} ({c.reason})" for c in self.skipped))
        return "\n".join(lines)


@dataclass
class TestOutcome:
    statement: str
    n: int
    x2: float | None
    df: float | None
    p: float | None
    p_holm: float | None = None
    rejected: bool | None = None
    note: str = ""


class MissingDataModel:
    def __init__(self, data, graph, target: str, given: Mapping[str, object] | Sequence[str] = (), weights=None,
                 cluster: str | None = None, max_levels: int | None = 20, columns=None):
        """`columns` maps graph nodes to data columns when their names differ: a dict, a ColumnMap, or a
        TOML/JSON file (see amr_identifiability.study). The map is validated before anything else."""
        import pandas as pd

        data = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
        graph = as_mgraph(graph)
        if columns is not None:
            from amr_identifiability.study import ColumnMap

            mapping = ColumnMap.coerce(columns)
            keep = [cluster] if cluster else []
            mapping.validate(data, graph, target, keep=keep, max_levels=max_levels).raise_for_errors()
            if weights is not None:
                weights = np.asarray(weights, dtype=float)[mapping.population(data, target)]
            data = mapping.apply(data, graph, target, keep=keep)
            graph = mapping.analysis_graph(graph)
        self.data = data
        self.graph_in = graph
        self.target = target
        self.given = dict(given) if isinstance(given, Mapping) else {g: None for g in given}
        self.weights = None if weights is None else np.asarray(weights, dtype=float)
        self.cluster = cluster
        self.max_levels = max_levels
        self.problems = self._validate()
        self._ident: Identification | None = None
        self._frame = None

    def test_mechanism(self, kind: str, order: Sequence[str] | None = None, covariates: Sequence[str] | None = None, alpha: float = 0.05):
        """Goodness-of-fit test of a missingness model (Nabi & Bhattacharya 2023): "sequential_mar"
        (Theorem 1), "sequential_mnar" (Theorem 2) or "block_parallel" (Theorem 4). `order` is the
        order of the partially observed variables (required for the sequential models). `covariates`
        are fully observed variables to condition on (default: none)."""
        from amr_identifiability.testability import block_parallel_test, sequential_mar_test, sequential_mnar_test

        self._require_valid()
        if kind not in ("sequential_mar", "sequential_mnar", "block_parallel"):
            raise ValueError('kind must be "sequential_mar", "sequential_mnar" or "block_parallel"')
        partial = sorted(self.graph.partially_observed & set(self.measured))
        if kind != "block_parallel" and order is None:
            raise ValueError("a sequential test needs `order`, the order of the partially observed variables")
        variables = list(order) if order is not None else partial
        unknown = sorted(set(variables) - set(partial))
        if unknown:
            raise ValueError(f"not partially observed in this graph: {unknown}")
        c = list(covariates or ())
        args = {"covariates": c, "alpha": alpha, "weights": self.weights, "cluster": self.data[self.cluster].to_numpy() if self.cluster and self.cluster in self.data else None}
        if kind == "block_parallel":
            return block_parallel_test(self.data, variables, **args)
        return (sequential_mar_test if kind == "sequential_mar" else sequential_mnar_test)(self.data, variables, **args)

    def check_binary_independence(self, x: str, y: str, bootstrap: int = 0, seed: int = 0):
        """Mohan & Pearl (2014), Theorem 3: can X ⊥⊥ Y hold, for a fully observed X and a partially
        observed Y, both binary? Refuted when none of the paper's conditions (2)-(5) holds."""
        from amr_identifiability.testability import binary_independence_check

        return binary_independence_check(self.data, x, y, weights=self.weights, bootstrap=bootstrap, seed=seed)

    def test_self_masking_edge(self, x: str, z: str, alpha: float = 0.05, permutations: int = 999, seed: int = 0) -> dict:
        """Mohan & Pearl (2014), Lemma 1: is there an edge X -> R_X? Uses a parent Z of X that does
        not cause R_X, in a Markovian graph with no indicator causing another."""
        from amr_identifiability.testability import self_masking_edge_test

        self._require_valid()
        return self_masking_edge_test(self.frame(), self.graph, x, z, alpha=alpha, permutations=permutations,
                                      seed=seed, weights=self.weights)

    @classmethod
    def from_study(cls, path, **changes) -> "MissingDataModel":
        """The model described by a study file (TOML or JSON), after validating it."""
        from amr_identifiability.study import Study

        return Study.from_file(path, **changes).model

    # ------------------------------------------------------------------ specification

    def _validate(self) -> list[str]:
        g, df = self.graph_in, self.data
        problems = []
        if self.target not in g.nodes:
            problems.append(f"the target {self.target} is not in the graph")
        if self.target in g.latent:
            problems.append(f"the target {self.target} is latent")
        for v in self.given:
            if v not in g.nodes:
                problems.append(f"{v} (given) is not in the graph")
        if self.target not in df:
            problems.append(f"the data has no column {self.target}")
        for v in g.fully_observed & set(df.columns):
            if df[v].isna().any():
                problems.append(f"{v} has {int(df[v].isna().sum())} missing values but no indicator R_{v} in the graph; "
                                f"add R_{v} (and its causes) to the graph")
        for v in g.indicators | g.proxies:
            if v in df.columns:
                problems.append(f"the data has a column {v}; give each variable once, with NaN where it is missing "
                                "(indicators and proxies are derived)")
        self.measured = (g.fully_observed | g.partially_observed) & set(df.columns)
        # the estimators are for discrete variables: a column with many distinct values (age in years,
        # a laboratory value) leaves strata empty or one-hot encodes hundreds of levels
        if self.max_levels is not None:
            for v in sorted(self.measured):
                k = int(df[v].nunique(dropna=True))
                if k > self.max_levels:
                    problems.append(f"{v} has {k} distinct values (more than max_levels={self.max_levels}); the estimators "
                                    f"are for discrete variables: discretise it first, for example "
                                    f"amr_identifiability.variables.discretise(df, {{{v!r}: 4}}) (missing values stay "
                                    f"missing), or pass max_levels=None if every value is a real category")
        return problems

    @property
    def graph(self) -> MGraph:
        """The analysis graph: variables the data does not have are treated as latent."""
        from amr_identifiability.dagitty_bridge import analysis_graph

        return analysis_graph(self.graph_in, self.measured)

    def _require_valid(self):
        if self.problems:
            raise SpecificationError("; ".join(self.problems))

    def frame(self):
        """The data in the engine's naming: X_star (NaN where missing) and R_X for each partially
        observed X, values recoded to 0..k-1 (self.levels keeps the original values)."""
        import pandas as pd

        if self._frame is not None:
            return self._frame
        self._require_valid()
        g = self.graph
        out, self.levels = {}, {}
        for v in sorted(self.measured):
            col = self.data[v]
            levels = sorted(col.dropna().unique().tolist())
            self.levels[v] = levels
            code = col.map({x: i for i, x in enumerate(levels)}).astype(float)
            if v in g.partially_observed:
                out[v + PROXY_SUFFIX] = code
                out[R_PREFIX + v] = col.isna().astype(int)
            else:
                out[v] = code
        if self.cluster and self.cluster in self.data:
            out["__cluster"] = self.data[self.cluster].to_numpy()
        self._frame = pd.DataFrame(out)
        return self._frame

    def _code(self, v: str, value) -> int:
        self.frame()
        if value not in self.levels[v]:
            raise ValueError(f"{v} is never recorded as {value!r}; its values are {self.levels[v]}")
        return self.levels[v].index(value)

    # ------------------------------------------------------------------ identification

    def identify(self, time_limit: float | None = 120.0, oracle: bool = False) -> Identification:
        """Is P(target | given) recoverable? With `oracle`, Ananke also decides the full law."""
        from amr_identifiability.engine import recover

        q = f"P({self.target}" + (f" | {', '.join(self.given)})" if self.given else ")")
        if self.problems:
            self._ident = Identification(Status.INVALID_SPECIFICATION, q, reason="; ".join(self.problems))
            return self._ident
        try:
            r = recover(self.graph, [self.target], list(self.given), time_limit=time_limit)
        except ValueError as exc:
            self._ident = Identification(Status.INVALID_SPECIFICATION, q, reason=str(exc))
            return self._ident
        status = {True: Status.IDENTIFIED, False: Status.NON_IDENTIFIED}.get(r["recoverable"], Status.UNRESOLVED)
        out = Identification(status, q, r.get("method"), r.get("text"), r.get("latex"), r.get("expr"), r.get("reason", ""),
                             r["reason"] if status is Status.NON_IDENTIFIED else None, timed_out=bool(r.get("timedOut")))
        if status is Status.NON_IDENTIFIED and not self.given:
            from amr_identifiability.shadow import find_shadow

            out.generic = find_shadow(self.graph, self.target, self.measured)
        from amr_identifiability.engine import full_law

        fl = full_law(self.graph)
        if fl is not None:
            out.full_law, out.full_law_witnesses = fl["identified"], fl["witnesses"]
            out.full_law_source = "Nabi, Bhattacharya & Shpitser (2020), Theorems 1-2: " + fl["text"]
        if oracle:
            from amr_identifiability.adapters import ananke_full_law

            verdict = ananke_full_law(self.graph)
            if verdict is not None:
                out.full_law, out.full_law_source = verdict, "Ananke MissingFullID (Nabi, Bhattacharya & Shpitser 2020)"
        self._ident = out
        return out

    def counterexample(self, seed: int = 0, min_gap: float = 0.02):
        """Two models of this graph with the same observed law and different P(target | given):
        a checkable proof of non-identification (witness.py). Small graphs only (the joint is
        enumerated); `found` is False when no pair is found, which does not prove identification."""
        from amr_identifiability.witness import counterexample

        self._require_valid()
        return counterexample(self.graph, [self.target], list(self.given), seed=seed, min_gap=min_gap)

    # ------------------------------------------------------------------ testing

    def test(self, alpha: float = 0.05, permutations: int = 999, seed: int = 0, verma: bool = True) -> list[TestOutcome]:
        """The graph's testable implications (one per non-adjacent pair, in testable form),
        each tested with DAGitty's stratified chi-square statistic, Holm-corrected. Pure Python.
        With `verma`, also the Verma constraints (Nabi & Bhattacharya 2023): independences that
        hold only after intervening on indicators with identified propensities, tested on
        inverse-propensity-weighted records (verma.py)."""
        from amr_identifiability.counts import count_cells, counts_test, stratified_table
        from amr_identifiability.dagitty_bridge import _holm, test_spec

        frame = self.frame()
        g = self.graph
        rng = np.random.default_rng(seed)
        outs, ps = [], []
        for ind in g.testable_implications():
            spec = test_spec(g, ind)
            cols = sorted(set(spec["x"] + spec["y"] + spec["z"]) | set(spec["where"]))
            if any(c not in frame for c in cols):
                continue
            cells, counts = count_cells(frame, cols, self.weights)
            T = stratified_table(cells, counts, spec)
            res = counts_test(T, permutations=permutations, rng=rng)
            p = res.get("pPerm", res.get("p"))
            outs.append(TestOutcome(str(ind), int(T.sum()), res.get("x2"), res.get("df"), p, note=res.get("note", "")))
            ps.append(p)
        if verma:
            from amr_identifiability.verma import test_verma, verma_constraints

            try:
                vcs = verma_constraints(g)
            except ValueError:
                vcs = []
            for vc in vcs:
                try:
                    r = test_verma(frame, g, vc)
                except (KeyError, ZeroDivisionError) as exc:
                    outs.append(TestOutcome(str(vc), 0, None, None, None, note=f"not tested: {exc}"))
                    ps.append(None)
                    continue
                outs.append(TestOutcome(str(vc), r.n, r.x2, r.df, r.p, note=r.note or f"Verma constraint; effective n {r.n_effective:.0f}"))
                ps.append(r.p)
        # self-masking with more shadow levels than target levels: the likelihood-ratio test of the
        # shadow model (shadow.py), an implication of the graph that no independence test sees
        r_t = R_PREFIX + self.target
        if r_t in g.nodes and self.target in g.parents(r_t):
            from amr_identifiability.shadow import find_shadow, shadow_distribution

            sh = find_shadow(g, self.target, self.measured)
            if sh is not None:
                try:
                    r = shadow_distribution(self.data, self.target, sh["shadow"], sh["within"], weights=self.weights)
                except (ValueError, ZeroDivisionError) as exc:
                    r = {"overidentified": False, "note": str(exc)}
                if r.get("overidentified"):
                    stmt = (f"shadow model: {', '.join(sh['shadow'])} independent of {r_t} given "
                            f"{', '.join([self.target] + sh['within'])} (likelihood ratio)")
                    outs.append(TestOutcome(stmt, len(self.data), r["g2"], r["df"], r["p"], note=r.get("note", "")))
                    ps.append(r["p"])
        valid = [i for i, p in enumerate(ps) if p is not None]
        for i, adj in zip(valid, _holm([ps[i] for i in valid])):
            outs[i].p_holm, outs[i].rejected = adj, adj < alpha
        return outs


    # ------------------------------------------------------------------ choosing estimators

    GRAPH_METHODS = ("plugin", "logistic", "gcomp", "aipw", "aipw_interactions", "pattern", "pattern_loglinear", "shadow")
    OTHER_METHODS = ("ccmv_ipw", "ccmv_pm", "ccmv_dr")

    def plan(self, time_limit: float | None = 120.0) -> list[EstimatorChoice]:
        """Every estimator, whether it applies to this graph, data and target, and why or why not.
        The graph-based ones all target the same number; CCMV rests on a different assumption."""
        from amr_identifiability.gcomp import NotSequential, _terms
        from amr_identifiability.robust import adjustment_set

        self._require_valid()
        ident = self._ident or self.identify(time_limit=time_limit)
        ok = ident.status is Status.IDENTIFIED
        out = []
        why_not = f"{ident.query} is {ident.status.value}" + (f" ({ident.method})" if ident.method else "")
        out.append(EstimatorChoice("plugin", ok, "graph", f"the {ident.method} formula with frequencies; needs records in "
                                   "every stratum it uses" if ok else why_not))
        out.append(EstimatorChoice("logistic", ok, "graph", "the formula with ridge-logistic factors (smooth where cells are "
                                   "sparse; biased if a factor's model is wrong)" if ok else why_not))
        seq = False
        if ok:
            try:
                _terms(ident.expr)
                seq = True
            except (NotSequential, KeyError, TypeError):
                seq = False
        out.append(EstimatorChoice("gcomp", ok and seq, "graph", "sequential g-computation of the formula (no empty-stratum "
                                   "failures)" if ok and seq else (why_not if not ok else "the formula is not a sequential "
                                   "product of single-variable factors")))
        C = adjustment_set(self.graph, self.target, self.measured) if self.target in self.graph.partially_observed else None
        given_block = "drop `given` (marginal only)" if self.given else None
        for m in ("aipw", "aipw_interactions"):
            if given_block:
                out.append(EstimatorChoice(m, False, "graph", given_block))
            elif C is None:
                out.append(EstimatorChoice(m, False, "graph", f"the graph does not make {self.target} independent of "
                                           f"R_{self.target} given fully observed variables"))
            else:
                out.append(EstimatorChoice(m, True, "graph", f"doubly robust; missing at random given {', '.join(C) or 'nothing'}"
                                           + (" with pairwise interactions" if m.endswith("interactions") else "")))
        bad = self.self_censoring()
        n_part = len(self.measured & self.graph.partially_observed)
        for m in ("pattern", "pattern_loglinear"):
            if given_block:
                out.append(EstimatorChoice(m, False, "graph", given_block))
            elif bad:
                out.append(EstimatorChoice(m, False, "graph", f"the graph lets {', '.join(bad)} censor itself"))
            elif n_part > 8:
                out.append(EstimatorChoice(m, False, "graph", f"{n_part} partially observed variables (at most 8)"))
            else:
                out.append(EstimatorChoice(m, True, "graph", "no self-censoring: complete cases weighted pattern by pattern"
                                           + (" (main-effects log-linear)" if m.endswith("loglinear") else "")))
        if given_block:
            out.append(EstimatorChoice("shadow", False, "graph (generic)", given_block))
        elif ident.generic:
            out.append(EstimatorChoice("shadow", True, "graph (generic)", f"shadow variables {', '.join(ident.generic['shadow'])}"
                                       " (identified unless their table with the target is rank-deficient)"))
        else:
            out.append(EstimatorChoice("shadow", False, "graph (generic)", "no self-masked target with a shadow variable"
                                       if not ok else "not needed: the target is identified"))
        for m in self.OTHER_METHODS:
            out.append(EstimatorChoice(m, not self.given, "CCMV", given_block or "complete-case missing values: an assumption "
                                       "about the patterns, not the graph; compare, do not pool"))
        return out

    def estimate_all(self, bootstrap: int = 200, seed: int = 0, level: float = 0.95, value=None,
                     include_ccmv: bool = True, tolerance: float | None = None) -> AutoEstimate:
        """Every estimator plan() says applies, on the same (paired) bootstrap replicates, with route
        agreement: each graph-based estimator against a reference, its difference, interval and
        Holm-adjusted p-value. CCMV estimators are shown beside them, not compared (another assumption).

        A difference is flagged only when it is significant (Holm, 1 - level) and larger than
        `tolerance`, by default a quarter of the width of the reference's interval: in large samples a
        smoothing model's tiny, real offset would otherwise be flagged although it changes nothing."""
        return self._estimate_auto(bootstrap, seed, level, value=value, include_ccmv=include_ccmv, tolerance=tolerance)

    def _estimate_auto(self, bootstrap: int, seed: int, level: float, value=None, include_ccmv: bool = True,
                       tolerance: float | None = None) -> AutoEstimate:
        from amr_identifiability.prevalence import poisson_replicates

        choices = self.plan()
        run = [c for c in choices if c.applies and (include_ccmv or c.assumption != "CCMV")]
        skipped = [c for c in choices if not c.applies]
        value = self._default_value(value)
        frame = self.frame()
        base = np.ones(len(frame)) if self.weights is None else np.asarray(self.weights, dtype=float)

        def points(weights):
            saved = self.weights
            self.weights = weights
            res = {}
            try:
                for c in run:
                    try:
                        e = self.estimate(c.method)
                        res[c.method] = (e.distribution.get(value), e.distribution, e.note)
                    except (ZeroDivisionError, SpecificationError, np.linalg.LinAlgError, ValueError) as exc:
                        res[c.method] = (None, None, f"failed: {exc}")
            finally:
                self.weights = saved
            return res

        full = points(base)
        groups = frame["__cluster"].to_numpy() if "__cluster" in frame else np.arange(len(frame))
        draws = {c.method: [] for c in run}
        if bootstrap:
            for rep in poisson_replicates(groups, bootstrap, seed):
                r = points(base * rep)
                for m in draws:
                    v = r[m][0]
                    draws[m].append(np.nan if v is None else float(v))
        a = (1 - level) / 2
        rows = []
        for c in run:
            est, dist, note = full[c.method]
            v = np.asarray(draws[c.method], dtype=float)
            fin = np.isfinite(v)
            iv = (float(np.quantile(v[fin], a)), float(np.quantile(v[fin], 1 - a))) if bootstrap and fin.mean() >= 0.95 else None
            if bootstrap and fin.mean() < 0.95 and est is not None:
                note = (note + "; " if note else "") + f"{1 - fin.mean():.0%} of replicates failed (positivity): no interval"
            rows.append({"method": c.method, "assumption": c.assumption, "estimate": None if est is None else float(est),
                         "interval": iv, "distribution": dist, "failed_share": float(1 - fin.mean()) if bootstrap else 0.0,
                         "note": note})
        graph_rows = [r for r in rows if r["assumption"].startswith("graph") and r["estimate"] is not None]
        order = ["plugin", "gcomp", "aipw", "pattern", "shadow", "logistic", "aipw_interactions", "pattern_loglinear"]
        reference = None
        for m in order:
            r = next((r for r in graph_rows if r["method"] == m and (not bootstrap or r["interval"] is not None)), None)
            if r:
                reference = m
                break
        diffs = []
        if reference and bootstrap:
            ref = np.asarray(draws[reference], dtype=float)
            ref_est = next(r["estimate"] for r in rows if r["method"] == reference)
            for r in graph_rows:
                if r["method"] == reference:
                    continue
                d = np.asarray(draws[r["method"]], dtype=float) - ref
                d = d[np.isfinite(d)]
                if len(d) < 0.95 * bootstrap:
                    continue
                pv = float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))
                diffs.append({"method": r["method"], "reference": reference, "difference": r["estimate"] - ref_est,
                              "interval": (float(np.quantile(d, a)), float(np.quantile(d, 1 - a))), "p": pv})
            from amr_identifiability.dagitty_bridge import _holm

            ref_iv = next(r["interval"] for r in rows if r["method"] == reference)
            tol = tolerance if tolerance is not None else 0.25 * (ref_iv[1] - ref_iv[0])
            for d, adj in zip(diffs, _holm([d["p"] for d in diffs])):
                d["p_holm"] = adj
                d["tolerance"] = tol
                d["disagrees"] = bool(adj < 1 - level and abs(d["difference"]) > tol)
                d["status"] = "DISAGREES" if d["disagrees"] else ("differs, negligibly" if adj < 1 - level else "agrees")
        return AutoEstimate(self.target, value, rows, diffs, self._complete_case([value])[value], skipped, bootstrap, level,
                            reference)

    # ------------------------------------------------------------------ estimation

    def estimate(self, method: str = "plugin", bootstrap: int = 0, seed: int = 0, level: float = 0.95) -> Estimate:
        """P(target = y | given) for each recorded y, by the identifying formula.

        method: "auto" runs every estimator that plan() says applies, on the same bootstrap replicates
        (200 unless `bootstrap` is given), and reports how far the graph's routes agree (AutoEstimate);
        "plugin" (frequencies, Remark 1 of Mohan & Pearl 2021), "logistic" (each
        conditional factor from a ridge logistic model: smooth where cells are sparse) or "gcomp"
        (sequential g-computation: a model per partially observed factor, averaged over the
        records' own covariates; use it when many covariates leave empty strata).
        """
        from amr_identifiability.estimand import evaluate
        from amr_identifiability.prevalence import Coded, LogisticTable, _domains, expression_columns, poisson_replicates

        if method == "auto":
            return self._estimate_auto(bootstrap if bootstrap else 200, seed, level)
        if method in ("ccmv_ipw", "ccmv_pm", "ccmv_dr"):
            return self._ccmv_estimate(method.split("_")[1], bootstrap, seed, level)
        if method == "shadow":
            return self._shadow_estimate(bootstrap, seed, level)
        if method in ("aipw", "aipw_interactions"):
            return self._aipw_estimate(method == "aipw_interactions", bootstrap, seed, level)
        # the pattern models rest on the graph implying no self-censoring, not on the route
        if method in ("pattern", "pattern_loglinear"):
            return self._pattern_estimate("nonparametric" if method == "pattern" else "loglinear", bootstrap, seed, level)
        ident = self._ident or self.identify()
        if ident.status is not Status.IDENTIFIED:
            raise SpecificationError(f"{ident.query} is {ident.status.value}: use bound() or sensitivity() instead")
        frame = self.frame()
        expr = ident.expr
        binding = expression_columns(expr)
        symbols = {s for ss in binding.values() for s in ss}
        free = {self.target} | {g for g in self.given if g in symbols}
        target_levels = self.levels[self.target]
        star = self.target + PROXY_SUFFIX if self.target in self.graph.partially_observed else self.target
        values = {g: self._code(g, x) for g, x in self.given.items() if x is not None}
        if len(values) != len(self.given):
            raise SpecificationError("estimate() needs a value for every given variable: given={'X': value}")
        if method == "gcomp":
            return self._gcomp_estimate(ident, frame, values, star, bootstrap, seed, level)
        coded = Coded.from_frame(frame, sorted(binding), self.weights)
        domains = _domains(binding, coded)

        def run(c: Coded) -> dict:
            table = c.table() if method == "plugin" else LogisticTable(c)
            out = {}
            for k, lv in enumerate(target_levels):
                env = {self.target: k, **{s: values[s] for s in free if s in values}}
                out[lv] = evaluate(expr, table, env, domains=domains)
            return out

        if method not in ("plugin", "logistic"):
            raise ValueError('method must be "plugin", "logistic", "pattern", "pattern_loglinear", "ccmv_ipw", "ccmv_pm", "ccmv_dr", "aipw", "aipw_interactions", "shadow", "gcomp" or "auto"')
        dist = run(coded)
        rec = frame[star].notna() if star.endswith(PROXY_SUFFIX) else np.ones(len(frame), dtype=bool)
        sel = rec.copy()
        for g, k in values.items():
            col = frame[g + PROXY_SUFFIX] if g in self.graph.partially_observed else frame[g]
            sel &= (col == k)
        w = np.ones(len(frame)) if self.weights is None else self.weights
        cc = {lv: float(np.sum(w[sel & (frame[star] == k)]) / max(np.sum(w[sel]), 1e-300)) for k, lv in enumerate(target_levels)}
        out = Estimate(self.target, method, dist, cc, len(frame), int(rec.sum()))
        if bootstrap:
            groups = frame["__cluster"].to_numpy() if "__cluster" in frame else np.arange(len(frame))
            draws = {lv: [] for lv in target_levels}
            for rep in poisson_replicates(groups, bootstrap, seed):
                try:
                    d = run(coded.reweighted(w * rep))
                except ZeroDivisionError:
                    d = {lv: np.nan for lv in target_levels}
                for lv in target_levels:
                    draws[lv].append(d[lv])
            a = (1 - level) / 2
            for lv, v in draws.items():
                v = np.asarray(v, dtype=float)
                if np.isfinite(v).mean() >= 0.95:
                    v = v[np.isfinite(v)]
                    out.intervals[lv] = (float(np.quantile(v, a)), float(np.quantile(v, 1 - a)))
                else:
                    out.note = "some bootstrap samples leave a stratum empty (positivity): no interval"
        return out

    def _aipw_estimate(self, interactions: bool, bootstrap: int, seed: int, level: float) -> Estimate:
        """Doubly robust (AIPW) estimation when the target is MAR given fully observed covariates (robust.py)."""
        from amr_identifiability.robust import adjustment_set, aipw

        self._require_valid()
        if self.given:
            raise SpecificationError("the AIPW estimator gives the marginal distribution; drop `given`")
        C = adjustment_set(self.graph, self.target, self.measured)
        if C is None:
            raise SpecificationError(f"the graph does not make {self.target} independent of R_{self.target} given fully "
                                     "observed variables, so AIPW does not apply; use plugin or logistic")
        cl = self.data[self.cluster].to_numpy() if self.cluster and self.cluster in self.data else None
        r = aipw(self.data, self.target, C, weights=self.weights, interactions=interactions, cluster=cl,
                 level=level, bootstrap=bootstrap, seed=seed)
        col = self.data[self.target]
        cc = self._complete_case(r["distribution"])
        note = (f"missing at random given {', '.join(C) or 'nothing'}; consistent if either the outcome or the missingness "
                f"model is right; smallest P(recorded | covariates) {r['min_propensity']:.3f}"
                + (f" ({r['clipped']} records clipped)" if r["clipped"] else "")
                + ("; bootstrap interval" if bootstrap else "; influence-function interval"))
        return Estimate(self.target, "AIPW (doubly robust)" + (", pairwise interactions" if interactions else ""),
                        r["distribution"], cc, len(self.data), int(col.notna().sum()), r["intervals"], note=note)

    def _shadow_estimate(self, bootstrap: int, seed: int, level: float) -> Estimate:
        """Self-masking with shadow variables (shadow.py): generic identification for discrete data."""
        from amr_identifiability.shadow import find_shadow, shadow_distribution

        self._require_valid()
        if self.given:
            raise SpecificationError("the shadow-variable estimator gives the marginal distribution; drop `given`")
        sh = find_shadow(self.graph, self.target, self.measured)
        if sh is None:
            raise SpecificationError(f"the graph has no shadow variable for {self.target}: one needs a variable recorded for "
                                     f"everyone, associated with {self.target}, and independent of R_{self.target} given "
                                     f"{self.target} and the other causes of R_{self.target}")
        cl = self.data[self.cluster].to_numpy() if self.cluster and self.cluster in self.data else None
        r = shadow_distribution(self.data, self.target, sh["shadow"], sh["within"], weights=self.weights,
                                bootstrap=bootstrap, seed=seed, level=level, cluster=cl)
        col = self.data[self.target]
        cc = self._complete_case(r["distribution"])
        note = (f"shadow {', '.join(sh['shadow'])}" + (f" within {', '.join(sh['within'])}" if sh["within"] else "")
                + f"; rank diagnostic {r['rank']:.3f}" + (f"; overidentification test G2 = {r['g2']:.2f} on {r['df']} df, p = {r['p']:.3g}" if r["overidentified"] else "")
                + (f"; {r['note']}" if r["note"] else "")
                + ("; the test checks part of the shadow exclusion, not all of it" if r["overidentified"]
                   else "; just identified: the shadow exclusion cannot be checked by these data"))
        return Estimate(self.target, "shadow variable", r["distribution"], cc, len(self.data), int(col.notna().sum()),
                        r["intervals"], note=note)

    def _complete_case(self, levels) -> dict:
        """The (weighted) share of each value among records with the target recorded."""
        col = self.data[self.target]
        w = np.ones(len(col)) if self.weights is None else self.weights
        rec = col.notna().to_numpy()
        tot = max(float(w[rec].sum()), 1e-300)
        return {lv: float(w[(col == lv).to_numpy()].sum() / tot) for lv in levels}

    def self_censoring(self) -> list[str]:
        """The partially observed variables X for which the graph does not imply
        R_X independent of X given every other recorded variable and indicator: empty when the
        no-self-censoring model (Sadinle & Reiter 2017) holds, whatever route identifies the target."""
        g = self.graph
        part = sorted(self.measured & g.partially_observed)
        bad = []
        for v in part:
            rest = (self.measured - {v}) | {R_PREFIX + u for u in part if u != v}
            if not g.is_d_separated({R_PREFIX + v}, {v}, rest):
                bad.append(v)
        return bad

    def _pattern_estimate(self, fit: str, bootstrap: int, seed: int, level: float) -> Estimate:
        """Inverse-probability weighting under the no-self-censoring pattern model (pattern.py)."""
        from amr_identifiability.pattern import pattern_distribution

        self._require_valid()
        bad = self.self_censoring()
        if bad:
            raise SpecificationError("the pattern-model estimators need no self-censoring (every R_X independent of X "
                                     "given everything else recorded); the graph does not imply it for " + ", ".join(bad))
        if self.given:
            raise SpecificationError("the pattern-model estimators give marginal distributions; drop `given`")
        variables = sorted(self.measured)
        cl = self.data[self.cluster].to_numpy() if self.cluster and self.cluster in self.data else None
        r = pattern_distribution(self.data, variables, self.target, fit=fit, bootstrap=bootstrap, seed=seed, level=level,
                                 cluster=cl, weights=self.weights)
        col = self.data[self.target]
        cc = self._complete_case(r["distribution"])
        return Estimate(self.target, f"pattern IPW ({fit})", r["distribution"], cc, len(self.data), int(col.notna().sum()), r["intervals"])

    def _gcomp_estimate(self, ident, frame, values, star, bootstrap, seed, level) -> Estimate:
        """Sequential g-computation (gcomp.py): one model per partially observed factor, averaged
        over the records' own covariates, so empty strata never enter."""
        from amr_identifiability.gcomp import NotSequential, sequential_gcomp
        from amr_identifiability.prevalence import poisson_replicates

        levels = {}
        for v in self.measured:
            k = len(self.levels[v])
            if v in self.graph.partially_observed:
                levels[v + PROXY_SUFFIX], levels[R_PREFIX + v] = k, 2
            else:
                levels[v] = k
        target_levels = self.levels[self.target]
        w = np.ones(len(frame)) if self.weights is None else self.weights

        def run(weights):
            try:
                d = sequential_gcomp(ident.expr, frame, self.target, levels, fixed=values, weights=weights)
            except NotSequential as exc:
                raise SpecificationError(f"gcomp needs a sequential factorisation (Theorem 1): {exc}") from exc
            return {lv: d[k] for k, lv in enumerate(target_levels)}

        dist = run(w)
        rec = frame[star].notna() if star.endswith(PROXY_SUFFIX) else pd_true(len(frame))
        sel = rec.copy()
        for g, k in values.items():
            col = frame[g + PROXY_SUFFIX] if g in self.graph.partially_observed else frame[g]
            sel &= (col == k)
        cc = {lv: float(np.sum(w[sel & (frame[star] == k)]) / max(np.sum(w[sel]), 1e-300)) for k, lv in enumerate(target_levels)}
        out = Estimate(self.target, "gcomp (sequential g-computation)", dist, cc, len(frame), int(rec.sum()))
        if bootstrap:
            groups = frame["__cluster"].to_numpy() if "__cluster" in frame else np.arange(len(frame))
            draws = {lv: [] for lv in target_levels}
            for rep in poisson_replicates(groups, bootstrap, seed):
                try:
                    d = run(w * rep)
                except (ZeroDivisionError, np.linalg.LinAlgError):
                    d = {lv: np.nan for lv in target_levels}
                for lv in target_levels:
                    draws[lv].append(d[lv])
            a = (1 - level) / 2
            for lv, v in draws.items():
                v = np.asarray(v, dtype=float)
                v = v[np.isfinite(v)]
                if len(v):
                    out.intervals[lv] = (float(np.quantile(v, a)), float(np.quantile(v, 1 - a)))
        return out

    def _ccmv_estimate(self, estimator: str, bootstrap: int, seed: int, level: float, odds: str = "logistic",
                       cc_model: str = "saturated") -> Estimate:
        """CCMV / LDCM (Tchetgen Tchetgen, Wang & Sun 2018): an assumption on the missingness
        patterns, not encoded by the graph, under which the target law is just-identified."""
        from amr_identifiability.pattern import ccmv_distribution

        self._require_valid()
        if self.given:
            raise SpecificationError("the CCMV estimators give marginal distributions; drop `given`")
        variables = sorted(self.measured)
        cl = self.data[self.cluster].to_numpy() if self.cluster and self.cluster in self.data else None
        r = ccmv_distribution(self.data, variables, self.target, estimator=estimator, odds=odds, cc_model=cc_model,
                              bootstrap=bootstrap, seed=seed, level=level, cluster=cl, weights=self.weights)
        col = self.data[self.target]
        cc = self._complete_case(r["distribution"])
        return Estimate(self.target, f"CCMV {estimator.upper()} (Tchetgen Tchetgen, Wang & Sun 2018)", r["distribution"], cc,
                        len(self.data), int(col.notna().sum()), r["intervals"],
                        note="assumes complete-case missing values (CCMV); the graph is not used")

    # ------------------------------------------------------------------ odds ratios

    def odds_ratio(self, x: str, y: str, given: Mapping[str, object] | None = None, levels: tuple | None = None,
                   time_limit: float | None = 120.0) -> dict:
        """The odds ratio OR(x, y | given) between two binary variables, at the given values.

        Identified (1) when P(x, y | given) is recoverable, from its formula, or (2) when every
        indicator of x, y and the given variables is independent of x given (y, given), or of y
        given (x, given): selection then multiplies a function of one of them, which cancels in
        the odds ratio, so the complete cases give it (Bartlett, Harel & Carpenter 2015; the
        odds-ratio discussion of Mohan, Pearl & Tian 2013). Otherwise UNRESOLVED.
        """
        from amr_identifiability.engine import recover
        from amr_identifiability.estimand import evaluate
        from amr_identifiability.prevalence import Coded, _domains, expression_columns

        self._require_valid()
        given = dict(given or {})
        g = self.graph
        frame = self.frame()
        for v in (x, y, *given):
            if v not in self.measured:
                raise SpecificationError(f"{v} is not in the data")
        lx, ly = (levels or (None, None))
        lx = self.levels[x][:2] if lx is None else lx
        ly = self.levels[y][:2] if ly is None else ly
        if len(self.levels[x]) != 2 or len(self.levels[y]) != 2:
            raise SpecificationError("odds_ratio() is for two binary variables")
        out = {"x": x, "y": y, "given": given, "status": Status.UNRESOLVED.value, "method": None, "odds_ratio": None}
        r = recover(g, [x, y], list(given), time_limit=time_limit)
        if r["recoverable"] is True:
            expr = r["expr"]
            binding = expression_columns(expr)
            coded = Coded.from_frame(frame, sorted(binding), self.weights)
            table, dom = coded.table(), _domains(binding, coded)
            env = {gv: self._code(gv, val) for gv, val in given.items()}
            p = {(a, b): evaluate(expr, table, {**env, x: a, y: b}, domains=dom) for a in (0, 1) for b in (0, 1)}
            zero = min(p.values()) <= 0
            out.update(status=Status.IDENTIFIED.value, method=f"from P({x}, {y}{' | ' + ', '.join(given) if given else ''}) ({r['method']})",
                       odds_ratio=None if zero else p[1, 1] * p[0, 0] / (p[1, 0] * p[0, 1]), formula=r.get("text"),
                       note="a cell of the recovered table is 0, so the odds ratio is not finite" if zero else "")
            return out
        part = {v for v in (x, y, *given) if v in g.partially_observed}
        A = {R_PREFIX + v for v in part}
        rest = set(given)
        cc_ok = (not A) or g.is_d_separated(A, {x}, {y} | rest) or g.is_d_separated(A, {y}, {x} | rest)
        if cc_ok:
            rows = np.ones(len(frame), dtype=bool)
            for r_ in A:
                rows &= frame[r_].to_numpy() == 0
            for gv, val in given.items():
                col = frame[gv + PROXY_SUFFIX] if gv in g.partially_observed else frame[gv]
                rows &= (col == self._code(gv, val)).to_numpy()
            cx = frame[x + PROXY_SUFFIX] if x in g.partially_observed else frame[x]
            cy = frame[y + PROXY_SUFFIX] if y in g.partially_observed else frame[y]
            w = np.ones(len(frame)) if self.weights is None else self.weights
            n = {(a, b): float(w[rows & (cx == a).to_numpy() & (cy == b).to_numpy()].sum()) for a in (0, 1) for b in (0, 1)}
            orv = n[1, 1] * n[0, 0] / (n[1, 0] * n[0, 1]) if min(n.values()) > 0 else None
            if orv is None:
                out["note"] = "a cell of the complete-case table is empty, so the odds ratio is not finite"
            se = float(np.sqrt(sum(1 / v for v in n.values()))) if min(n.values()) > 0 else None
            out.update(status=Status.IDENTIFIED.value, method="complete cases (selection depends on only one of the two, given the rest)",
                       odds_ratio=orv, log_or_se=se,
                       interval=None if se is None else (orv * np.exp(-1.96 * se), orv * np.exp(1.96 * se)),
                       reason=f"{', '.join(sorted(A)) or 'no indicator'} independent of {x} given {y}{', ' + ', '.join(sorted(rest)) if rest else ''}, "
                              f"or of {y} given {x}{', ' + ', '.join(sorted(rest)) if rest else ''}")
            return out
        out["reason"] = r.get("reason", "")
        return out

    # ------------------------------------------------------------------ partial identification

    def bound(self, value=None, assumptions=None, bootstrap: int = 0, seed: int = 0):
        """Sharp bounds on P(target = value | given) without the graph: worst case by default, or
        under assumptions from amr_identifiability.bounds. They hold whatever the graph."""
        from amr_identifiability.bounds import WorstCase, bounds

        self._require_valid()
        value = self._default_value(value)
        given = {g: x for g, x in self.given.items()}
        if any(x is None for x in given.values()):
            raise SpecificationError("bound() needs a value for every given variable")
        cl = self.data[self.cluster].to_numpy() if self.cluster and self.cluster in self.data else None
        return bounds(self.data, self.target, value, given=given or None, assumptions=assumptions or [WorstCase()],
                      weights=self.weights, bootstrap=bootstrap, cluster=cl, seed=seed)

    def sensitivity(self, gammas: Sequence[float] = (1, 1.25, 1.5, 2, 3, 5), within: Sequence[str] | None = None,
                    value=None, threshold: float | None = None) -> dict:
        """Bounds as the odds of the value among missing records may differ from recorded ones
        by a factor up to gamma, within strata (default: the fully observed parents of R_target
        that the data has). gamma = 1 is missing at random given the strata. With `threshold`,
        the smallest gamma whose bounds reach it (a tipping point)."""
        from amr_identifiability.bounds import BoundedOdds, bounds

        self._require_valid()
        value = self._default_value(value)
        if within is None:
            r = R_PREFIX + self.target
            within = sorted(p for p in self.graph.parents(r) if p in self.graph.fully_observed and p in self.data) if r in self.graph.nodes else []
        rows = []
        for gam in gammas:
            b = bounds(self.data, self.target, value, given={g: x for g, x in self.given.items()} or None,
                       assumptions=[BoundedOdds(gam, within=tuple(within))], weights=self.weights)
            rows.append((gam, b.lower, b.upper))
        tip = None
        if threshold is not None:
            for gam, lo, hi in rows:
                if lo is not None and lo <= threshold <= hi:
                    tip = gam
                    break
        return {"target": self.target, "value": value, "within": list(within), "rows": rows, "tipping_gamma": tip}

    def _default_value(self, value):
        if value is not None:
            return value
        levels = sorted(self.data[self.target].dropna().unique().tolist())
        return 1 if 1 in levels else levels[-1]

    # ------------------------------------------------------------------ effects

    def effect(self, treatment: Sequence[str], outcome: Sequence[str] | None = None, given: Sequence[str] = ()) -> dict:
        """P(outcome | do(treatment), given) under missingness: ID / IDC with recovery (engine.effect)."""
        from amr_identifiability.engine import effect

        self._require_valid()
        return effect(self.graph, list(treatment), list(outcome or [self.target]), list(given))

    # ------------------------------------------------------------------ measurement design

    def design(self, strategies=(), max_size: int = 3, time_limit: float = 60.0):
        """Structural design (design.py): every combination of up to `max_size` Strategy objects,
        cheapest first, with the engine's verdict for P(target | given). Use design.cheapest() on
        the result for the least costly identifying plans."""
        from amr_identifiability.design import structural_design

        self._require_valid()
        return structural_design(self.graph, [self.target], list(strategies), given=list(self.given),
                                 max_size=max_size, time_limit=time_limit)

    def validation_plan(self, strata, budget: float, cost=1.0, lam: float = 0.0, p=0.5):
        """Validation design (design.py): re-test a random sample of the records with a missing
        target, stratum by stratum, to remove width from the identified set at least cost."""
        from amr_identifiability.design import validation_design

        self._require_valid()
        return validation_design(self.data, self.target, list(strata), budget, cost=cost, lam=lam, p=p)

    # ------------------------------------------------------------------ drawing

    def explorer(self, **kw):
        """The m-graph in the interactive explorer (the app's own layout and drawing), opened on
        the Missing tab. Shows inline in Jupyter; .open() opens it in a browser."""
        from amr_identifiability.viz import Explorer

        g = self.graph_in
        if not g.name:
            g = g.with_changes(name=f"m-graph for P({self.target})")
        kw.setdefault("tab", "missing")
        kw.setdefault("title", f"m-graph for P({self.target})")
        return Explorer(g, builtins=False, **kw)

    def draw(self, path=None, statement=None, **kw):
        """Draw the m-graph as the explorer draws it. With a path ending .svg or .pdf the figure
        is written there (needs Node.js); .html writes the interactive explorer; with no path the
        explorer object is returned (inline in Jupyter)."""
        ex = self.explorer()
        if path is None:
            return ex
        return ex.save(path, statement=statement, **kw)

    def explore(self):
        """Open the interactive explorer for this m-graph in the default browser."""
        return self.explorer().open()

    # ------------------------------------------------------------------ report

    def report(self, bootstrap: int = 0, test: bool = True) -> str:
        """Every step in plain text (Markdown)."""
        ident = self._ident or self.identify()
        lines = [f"# {ident.query}", "", f"**Status:** {ident.status.value}" + (f" — {ident.method}" if ident.method else ""), "",
                 ident.reason, ""]
        if ident.formula:
            lines += ["**Formula**", "", f"    {ident.query} = {ident.formula}", ""]
        if ident.full_law is not None:
            lines += [f"**Full law p(V, R):** {'identified' if ident.full_law else 'not identified'}. {ident.full_law_source}", ""]
        if ident.status is Status.INVALID_SPECIFICATION:
            return "\n".join(lines)
        if test:
            tests = self.test()
            rej = [t for t in tests if t.rejected]
            lines += [f"**Testable implications:** {len(tests)} tested, {len(rej)} rejected (Holm, 5%)", ""]
            for t in tests:
                p = "–" if t.p is None else f"{t.p:.3g}"
                lines.append(f"- {t.statement}: n = {t.n}, p = {p}" + (" — rejected" if t.rejected else ""))
            lines.append("")
        if ident.status is Status.IDENTIFIED:
            for m in ("plugin", "logistic"):
                try:
                    lines += [f"**Estimate ({m}):** {self.estimate(m, bootstrap=bootstrap)}", ""]
                except (ZeroDivisionError, SpecificationError) as exc:
                    lines += [f"**Estimate ({m}):** not defined: {exc}", ""]
        if ident.generic:
            lines += [f"**Generically identified (shadow variables):** {ident.generic['text']}", ""]
            try:
                e = self.estimate("shadow", bootstrap=bootstrap)
                lines += [f"**Estimate (shadow):** {e}", "", f"    {e.note}", ""]
            except (ValueError, ZeroDivisionError) as exc:
                lines += [f"**Estimate (shadow):** not defined: {exc}", ""]
        try:
            lines += [f"**Worst-case bounds (no assumption):** {self.bound()}", ""]
        except (ValueError, SpecificationError) as exc:
            lines += [f"**Worst-case bounds:** {exc}", ""]
        return "\n".join(lines)
