"""Check an m-graph against data with DAGitty, then recover a prevalence.

    from amr_identifiability import build_model, analysis_table, data_check
    table = analysis_table.load("data/processed/ecuh_primary_v3")
    result = data_check.check(build_model("M1"), table, target="Yk", bootstrap=200)
    print(data_check.report(result))

Steps:
1. Nodes the data does not have are made latent (dagitty_bridge.analysis_graph).
2. DAGitty lists every implied independence; each is put in a testable form where Mohan &
   Pearl's Theorem 5 allows (dagitty_bridge.implications).
3. The engine derives the recovery formula for P(target), and the independences the formula
   uses are listed and classified (dagitty_bridge.formula_assumptions).
4. Every testable statement from 2 and 3 is tested with dagitty::ciTest (cis.chisq), with a
   permutation p-value and Holm's correction within each family (the graph's claims; the
   formula's assumptions), as in the Data tab and the pipeline. By default the tests use one
   order per patient, because orders of one patient are not independent.
5. The prevalence is estimated from all orders with the formula (plug-in and logistic) and
   compared with the complete-case estimate (prevalence.estimate).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from amr_identifiability import analysis_table
from amr_identifiability.dagitty_bridge import (
    Implication,
    TestResult,
    analysis_graph,
    formula_assumptions,
    implications,
    local_tests,
    run_r,
)
from amr_identifiability.engine import recover
from amr_identifiability.mgraph import MGraph
from amr_identifiability.prevalence import Prevalence, estimate


@dataclass
class DataCheck:
    graph: MGraph
    target: str
    rows: int
    test_rows: int
    dagitty_version: str
    implications: list[Implication]
    assumptions: list[Implication] | None
    tests: list[TestResult]
    prevalence: Prevalence
    alpha: float
    latent_added: frozenset[str]
    fully_recorded: frozenset[str] = frozenset()

    @property
    def rejected(self) -> list[TestResult]:
        return [t for t in self.tests if t.rejected]

    def tests_from(self, source: str) -> list[TestResult]:
        return [t for t in self.tests if t.implication.source == source]


def check(graph: MGraph, table, target: str = "Yk", measured: Iterable[str] | None = None, alpha: float = 0.05,
          permutations: int = 999, bootstrap: int = 200, one_per_patient: bool = True, seed: int = 0) -> DataCheck:
    measured = set(measured) if measured is not None else analysis_table.measured_nodes(table) & graph.nodes
    graph, table, complete = fully_recorded(graph, table)
    g = analysis_graph(graph, measured)
    items = implications(g)
    r = recover(g, [target])
    assumptions = formula_assumptions(g, r["expr"]) if r.get("expr") else None
    rows = analysis_table.one_per_patient(table, seed) if one_per_patient and "anon_id" in table else table
    tests = local_tests(g, rows, items, alpha=alpha, permutations=permutations, seed=seed)
    if assumptions:
        tests += local_tests(g, rows, assumptions, alpha=alpha, permutations=permutations, seed=seed)
    prevalence = estimate(g, table, target, measured=measured, bootstrap=bootstrap, seed=seed, recovery=r)
    version = run_r({})["dagitty_version"]
    return DataCheck(g, target, len(table), len(rows), version, items, assumptions, tests, prevalence, alpha,
                     frozenset(g.latent - graph.latent), frozenset(complete))


def fully_recorded(graph: MGraph, table):
    """Treat a partially observed variable as fully observed when the data never miss it.

    Applies when R_X is 0 in every row and R_X has no edges except R_X -> X_star: then
    X_star = X, and R_X, X_star can be removed without changing any other
    independence. Returns the new graph, the table with a column X, and the variables changed.
    """
    done = []
    for v in sorted(graph.partially_observed):
        r, star = "R_" + v, v + "_star"
        if r not in table or star not in table or (table[r] != 0).any():
            continue
        if graph.parents(r) or graph.children(r) != {star} or graph.children(star):
            continue
        done.append(v)
    if not done:
        return graph, table, done
    drop = {n for v in done for n in ("R_" + v, v + "_star")}
    edges = [e for e in graph.edges if not (set(e) & drop)]
    nodes = set(graph.nodes) - drop
    g = MGraph(edges, latent=graph.latent, nodes=nodes, name=graph.name,
               positions={k: xy for k, xy in graph.positions.items() if k in nodes})
    table = table.copy()
    for v in done:
        table[v] = table[v + "_star"]
    return g, table, done


# ---------------------------------------------------------------------- report


def _p(v: float | None) -> str:
    if v is None:
        return "–"
    return f"{v:.2g}" if v < 0.001 else f"{v:.3f}"


def _row(t: TestResult) -> str:
    rmsea = "–" if t.rmsea is None else f"{t.rmsea:.3f}"
    flag = " (sparse)" if t.sparse else ""
    return (f"| `{t.implication.recorded}` | {t.n} | {_p(t.p)}{flag} | {_p(t.p_perm)} | {_p(t.p_holm)} | {rmsea} | "
            f"{'**rejected**' if t.rejected else 'not rejected' if t.p_holm is not None else t.note} |")


HEADER = "| Statement tested (recorded data) | n | DAGitty p | permutation p | Holm p | RMSEA | result |\n|---|---|---|---|---|---|---|"


def report(c: DataCheck, truth: float | None = None, show_all: bool = True) -> str:
    g, prev = c.graph, c.prevalence
    tested = [t for t in c.tests if t.p_holm is not None]
    graph_tests = [t for t in tested if t.implication.source != "formula"]
    formula_tests = [t for t in tested if t.implication.source == "formula"]
    untestable_graph = [i for i in c.implications if not i.testable]
    lines = [f"# Data check: {g.name or 'graph'}, target P({c.target} = 1)", ""]
    lines += [
        f"DAGitty {c.dagitty_version}. {c.rows} orders; the independence tests use {c.test_rows} "
        f"({'one order per patient' if c.test_rows < c.rows else 'every order'}). "
        f"{len(tested)} tests; Holm's correction within each family (graph claims, formula assumptions) at α = {c.alpha}.",
        "",
    ]
    if c.fully_recorded:
        names = ", ".join(sorted(c.fully_recorded))
        lines += [f"Never missing in the data, so treated as fully observed (their indicators and proxies removed): {names}.", ""]
    if c.latent_added:
        lines += [f"Not in the data, so treated as latent: {', '.join(sorted(c.latent_added))}.", ""]

    lines += ["## 1. Does the data contradict the graph?", ""]
    n_rej = len([t for t in graph_tests if t.rejected])
    lines.append(
        f"DAGitty lists {len(c.implications)} implied independences (one per missing edge, plus "
        f"{sum(i.source == 'engine' for i in c.implications)} testable alternatives found by this package). "
        f"{sum(i.testable for i in c.implications)} can be checked in recorded data; "
        f"{len(untestable_graph)} cannot (Theorem 4, or a needed indicator is the tested variable). "
        f"{len(graph_tests)} tests had variation to test."
    )
    lines.append("")
    if n_rej:
        lines.append(f"**{n_rej} implied independence{'s are' if n_rej > 1 else ' is'} rejected.** The data contradict the graph here:")
        lines += ["", HEADER] + [_row(t) for t in graph_tests if t.rejected] + [""]
    else:
        lines.append("No implied independence is rejected. This means the data did not contradict the graph in the "
                     "places it can be checked. It does not show the graph is right: other graphs fit as well, "
                     "and small departures can go undetected.")
        lines.append("")

    lines += [f"## 2. What the recovery formula for P({c.target}) assumes", ""]
    if prev.recoverable:
        lines += [f"Recoverable ({prev.method}): {prev.reason}", "", f"`{prev.formula}`", ""]
        if c.assumptions is None:
            lines.append("The formula is not an ordered factorisation, so its assumptions are not listed separately.")
        else:
            checked = [a for a in c.assumptions if a.testable]
            unchecked = [a for a in c.assumptions if not a.testable]
            lines.append(f"The formula uses {len(c.assumptions)} independences. {len(checked)} can be checked in data "
                         f"(results below); {len(unchecked)} cannot be checked in recorded data:")
            lines.append("")
            lines += [f"- `{a.statement}`: {a.reason}" for a in unchecked]
            lines.append("")
            lines.append("These untestable statements carry the recovery. They must be justified by how results are "
                         "produced, released and transferred (who is tested, cascade reporting rules), not by the tests.")
            lines.append("")
            if formula_tests:
                lines += [HEADER] + [_row(t) for t in formula_tests] + [""]
    else:
        lines += [f"Not recoverable ({prev.method}): {prev.reason}", "",
                  "No formula can give this prevalence from the recorded data under this graph, whatever the sample size.", ""]

    lines += [f"## 3. Prevalence of {c.target}", ""]
    ci = prev.intervals
    fmt = lambda k, v: "–" if v is None else (f"{v:.4f}" + (f" ({ci[k][0]:.4f} to {ci[k][1]:.4f})" if k in ci else ""))  # noqa: E731
    lines += ["| Estimate | Value (95% bootstrap interval) |", "|---|---|",
              f"| Complete cases ({prev.n_observed} of {prev.n} results present) | {fmt('complete_case', prev.complete_case)} |"]
    if prev.recoverable:
        plug = fmt("plugin", prev.plugin) if prev.plugin is not None else "not defined: a stratum the formula needs has no records"
        if prev.plugin is not None and "plugin" not in ci and prev.undefined.get("plugin"):
            plug += f" (no interval: {prev.undefined['plugin']:.0%} of bootstrap samples have an empty stratum)"
        lines += [f"| Recovery formula, plug-in | {plug} |",
                  f"| Recovery formula, logistic factors | {fmt('logistic', prev.logistic)} |"]
    if truth is not None:
        lines.append(f"| Truth (synthetic data) | {truth:.4f} |")
    lines.append("")
    if prev.bootstrap:
        lines.append(f"Intervals: {prev.bootstrap} bootstrap samples of patients.")
        lines.append("")

    if show_all:
        lines += ["## Appendix: every test", "", HEADER] + [_row(t) for t in c.tests if t.implication.source != "formula"]
        lines += ["", "### Implied independences recorded data cannot check", ""]
        lines += [f"- `{i.statement}`: {i.reason}" for i in untestable_graph]
    return "\n".join(lines) + "\n"
