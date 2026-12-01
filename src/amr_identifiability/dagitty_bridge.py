"""Check an m-graph against recorded data with the dagitty R package.

DAGitty (Textor et al. 2016, Int J Epidemiol 45:1887) lists the conditional independences a
graph implies and tests them on data. It does not know about missing data, so this module
puts Mohan & Pearl's (2021, Section 4) rules around it:

1. The graph DAGitty sees has the recorded proxies removed (they are sinks, so removing them
   changes no independence among the other nodes) and every node absent from the data marked
   latent. Partially observed variables stay in as ordinary variables.
2. DAGitty lists the implied independences (`impliedConditionalIndependencies`).
3. Each one is put in a form recorded data can check (Theorem 5): the indicator R_X of every
   partially observed X involved must be in the conditioning set, fixed at R_X = 0, and X is
   then read from its proxy X*. When the statement does not have its indicators, they are
   added if the separation still holds. A statement X _||_ R_X | ... can never be checked
   (Theorem 4), and neither can one that conditions on X while testing R_X.
4. DAGitty tests each recorded form with `ciTest(type = "cis.chisq")`, a stratified
   chi-square test for categorical data, among the records with every needed R = 0.
   P-values get Holm's correction; the RMSEA with its interval is the effect size.

Passing these tests cannot show that a prevalence is recovered correctly: the independences
a recovery formula needs most, X _||_ R_X | Z, are of the untestable kind (Theorem 4).
`formula_assumptions` lists what a formula uses, so the report can say which parts the data
checked and which parts rest on knowledge of how results are produced.

Requires R with the dagitty and jsonlite packages (`Rscript` on the PATH, or RSCRIPT set).
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from amr_identifiability.mgraph import PROXY_SUFFIX, R_PREFIX, Independence, MGraph

R_SCRIPT = Path(__file__).with_name("r") / "dagitty_bridge.R"


# ---------------------------------------------------------------------- running R


def rscript() -> str | None:
    """Path of Rscript, or None when R is not installed."""
    return os.environ.get("RSCRIPT") or shutil.which("Rscript")


def dagitty_available() -> bool:
    """True when Rscript runs and has the dagitty and jsonlite packages."""
    exe = rscript()
    if not exe:
        return False
    probe = 'q(status = !all(sapply(c("dagitty", "jsonlite"), requireNamespace, quietly = TRUE)))'
    try:
        return subprocess.run([exe, "-e", probe], capture_output=True, timeout=60).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def run_r(request: dict, timeout: float = 600) -> dict:
    """Send one request to the R bridge and return its response."""
    exe = rscript()
    if not exe:
        raise RuntimeError("Rscript was not found; install R and the dagitty package, or set RSCRIPT")
    with tempfile.TemporaryDirectory() as tmp:
        req, res = Path(tmp) / "request.json", Path(tmp) / "response.json"
        req.write_text(json.dumps(request))
        done = subprocess.run([exe, str(R_SCRIPT), str(req), str(res)], capture_output=True, text=True, timeout=timeout)
        if done.returncode != 0:
            raise RuntimeError(f"dagitty bridge failed:\n{done.stderr.strip()}")
        return json.loads(res.read_text())


# ---------------------------------------------------------------------- the graph DAGitty sees


def analysis_graph(graph: MGraph, measured: Iterable[str] | None = None) -> MGraph:
    """The graph with every substantive node that is not in the data marked latent.

    `measured` names the fully and partially observed variables the data has (indicators and
    proxies follow their variable). None means every non-latent node is measured.
    """
    if measured is None:
        return graph
    measured = set(measured)
    unknown = measured - set(graph.nodes)
    if unknown:
        raise KeyError(f"not in the graph: {sorted(unknown)}")
    hidden = set()
    for v in graph.fully_observed - measured:
        hidden.add(v)
    for v in graph.partially_observed - measured:
        hidden |= {v, R_PREFIX + v, v + PROXY_SUFFIX}
    return graph.with_changes(latent=hidden) if hidden else graph


def dagitty_text(graph: MGraph) -> str:
    """DAGitty text without proxies, latent nodes marked."""
    proxies = graph.proxies
    nodes = sorted(n for n in graph.nodes if n not in proxies)
    lines = ["dag {"]
    lines += [f"{n} [latent]" if n in graph.latent else n for n in nodes]
    lines += [f"{a} -> {b}" for a, b in sorted(graph.edges) if b not in proxies and a not in proxies]
    lines.append("}")
    return "\n".join(lines)


# ---------------------------------------------------------------------- testability


@dataclass
class Implication:
    """One implied independence and how recorded data can check it."""

    statement: Independence           # over substantive variables, as derived
    status: str                       # "testable", "testable with indicators", "untestable"
    test: Independence | None         # the statement that is tested (indicators in z)
    recorded: str | None              # the test in recorded variables
    reason: str
    source: str = "dagitty"           # "dagitty", "formula" or "engine"
    holds_in_graph: bool | None = None

    @property
    def testable(self) -> bool:
        return self.test is not None


def _needed(graph: MGraph, nodes: Iterable[str]) -> frozenset[str]:
    return frozenset(R_PREFIX + v for v in set(nodes) & graph.partially_observed)


def classify(graph: MGraph, ind: Independence, source: str = "dagitty") -> Implication:
    """Whether recorded data can check `ind`, and the form to test (Mohan & Pearl Theorems 4–5)."""
    holds = graph.implies(ind)
    sides = ind.x | ind.y
    for v in sorted(sides & graph.partially_observed):
        if R_PREFIX + v in sides:
            return Implication(ind, "untestable", None, None,
                               f"{v} against its own indicator R_{v} is never testable (Theorem 4): "
                               f"{v} is unseen exactly when R_{v} = 1", source, holds)
    if (ind.x | ind.y | ind.z) & graph.latent:
        return Implication(ind, "untestable", None, None, "involves a latent variable", source, holds)
    needed = _needed(graph, ind.x | ind.y | ind.z)
    clash = needed & sides
    if clash:
        names = ", ".join(sorted(clash))
        return Implication(ind, "untestable", None, None,
                           f"its variables are seen only when {names} = 0, but {names} is the variable being tested",
                           source, holds)
    if needed <= ind.z:
        return Implication(ind, "testable", ind, graph.recorded_form(ind),
                           "every partially observed variable has its indicator in the conditioning set (Theorem 5)",
                           source, holds)
    extended = Independence.of(ind.x, ind.y, ind.z | needed)
    if holds and graph.implies(extended):
        added = ", ".join(sorted(needed - ind.z))
        return Implication(ind, "testable with indicators", extended, graph.recorded_form(extended),
                           f"adding {added} keeps the separation, so the statement can be checked among records "
                           f"with those results present", source, holds)
    return Implication(ind, "untestable", None, None,
                       "adding the indicators of its partially observed variables opens a path, "
                       "so recorded data cannot check this form", source, holds)


def implications(graph: MGraph, measured: Iterable[str] | None = None, *, alternatives: bool = True) -> list[Implication]:
    """DAGitty's implied independences for the graph, each classified for recorded data.

    With `alternatives`, a pair whose DAGitty statement cannot be checked gets a second
    statement from this package's search for a separating set that contains the needed
    indicators (MGraph.testable_implications), when one is found.
    """
    g = analysis_graph(graph, measured)
    res = run_r({"dag": dagitty_text(g), "implications": ["missing.edge"]})
    out = []
    for ci in res["implications"]["missing.edge"]:
        ind = Independence.of(ci["x"], ci["y"], ci["z"])
        item = classify(g, ind)
        if item.holds_in_graph is False:
            raise AssertionError(f"DAGitty and this package disagree on {ind}; please report this graph")
        out.append(item)
    if alternatives:
        covered = {frozenset(i.statement.x | i.statement.y) for i in out if i.testable}
        for ind in g.testable_implications():
            pair = frozenset(ind.x | ind.y)
            if pair not in covered:
                item = classify(g, ind, source="engine")
                if item.testable:
                    out.append(item)
                    covered.add(pair)
    return out


def cross_check(graph: MGraph, statements: Sequence[Independence]) -> list[bool]:
    """dagitty::dseparated for each statement (proxies cannot appear). Used to confirm the two
    implementations agree."""
    res = run_r({"dag": dagitty_text(graph), "dseparated": [{"x": sorted(s.x), "y": sorted(s.y), "z": sorted(s.z)} for s in statements]})
    return list(res["dseparated"]) if statements else []


# ---------------------------------------------------------------------- what a formula assumes


def _factors(expr: dict) -> list[dict] | None:
    body = expr["body"] if expr.get("t") == "sum" else expr
    if body.get("t") == "P":
        return [body]
    if body.get("t") == "prod" and all(f.get("t") == "P" for f in body["factors"]):
        return body["factors"]
    return None


def formula_assumptions(graph: MGraph, expr: dict) -> list[Implication] | None:
    """The independences an ordered-factorisation formula (Theorem 1) uses, classified.

    Factor i is P(V_i* | G_i, R = 0 ...), listed so that later factors are earlier in the
    ordering. It equals P(V_i | everything earlier) when (a) V_i is independent of the earlier
    variables left out of G_i, given G_i, and (b) P(V_i | G_i, R = 0) = P(V_i | G_i), which
    holds when V_i is independent of the fixed indicators given G_i. Part (b) is written as a
    chain, V_i _||_ R_1 | G_i, then V_i _||_ R_2 | G_i, R_1, and so on, which together are
    equivalent to independence from all of them. Returns None for formulas of another shape
    (R-factorisation, do-calculus), whose assumptions are not listed here.
    """
    factors = _factors(expr)
    if factors is None:
        return None
    unstar = {v + PROXY_SUFFIX: v for v in graph.partially_observed}
    out, earlier = [], set()
    for f in reversed(factors):
        target = {unstar.get(c, c) for c, _ in f["vars"]}
        given = {unstar.get(c, c) for c, _ in f["given"] if c not in graph.indicators}
        fixed = sorted(c for c, v in f["given"] if c in graph.indicators and v == 0)
        structural = earlier - given - target
        if structural:
            out.append(classify(graph, Independence.of(target, structural, given), source="formula"))
        for k, r in enumerate(fixed):
            out.append(classify(graph, Independence.of(target, {r}, given | set(fixed[:k])), source="formula"))
        earlier |= target
    return out


# ---------------------------------------------------------------------- tests on data


@dataclass
class TestResult:
    """One DAGitty test. `p` is DAGitty's asymptotic chi-square p-value; `p_perm`, when
    computed, comes from permuting X within the strata of the conditioning set and
    recomputing DAGitty's statistic, which stays valid when strata are small. Holm's
    correction uses `p_perm` when there is one."""

    implication: Implication
    n: int
    x2: float | None = None
    df: float | None = None
    p: float | None = None
    p_perm: float | None = None
    p_holm: float | None = None
    rmsea: float | None = None
    rmsea_ci: tuple[float, float] | None = None
    strata: int | None = None
    permutations: int = 0
    note: str = ""
    alpha: float = 0.05

    @property
    def p_used(self) -> float | None:
        return self.p_perm if self.p_perm is not None else self.p

    @property
    def sparse(self) -> bool:
        """Fewer than five records per degree of freedom: the chi-square approximation is poor."""
        return bool(self.df) and self.n < 5 * self.df

    @property
    def rejected(self) -> bool | None:
        return None if self.p_holm is None else self.p_holm < self.alpha


def _column(graph: MGraph, node: str) -> str:
    return node + PROXY_SUFFIX if node in graph.partially_observed else node


def test_spec(graph: MGraph, ind: Independence) -> dict:
    """The rows and columns DAGitty tests for a testable statement."""
    fixed = _needed(graph, ind.x | ind.y | ind.z)
    if not fixed <= ind.z:
        raise ValueError(f"not in testable form: {ind}")
    col = lambda nodes: sorted(_column(graph, n) for n in nodes)  # noqa: E731
    return {"x": col(ind.x), "y": col(ind.y), "z": col(ind.z - fixed), "where": {r: 0 for r in sorted(fixed)}}


def _holm(ps: Sequence[float]) -> list[float]:
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, running, m = [0.0] * len(ps), 0.0, len(ps)
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * ps[i]))
        adj[i] = running
    return adj


def write_csv(path: Path, data, columns: Sequence[str]) -> None:
    """Write the columns of a pandas DataFrame (or a mapping of column to values) as text."""
    if hasattr(data, "to_csv"):
        out = data[list(columns)].copy()
        for c in out.columns:
            if out[c].dtype.kind == "f" and np.all(np.isnan(out[c]) | (out[c] == np.round(out[c]))):
                out[c] = out[c].astype("Int64")
            elif out[c].dtype.kind == "b":
                out[c] = out[c].astype(int)
        out.to_csv(path, index=False, na_rep="")
        return
    get = (lambda c: list(data[c])) if not hasattr(data, "to_csv") else (lambda c: data[c].tolist())
    cols = {c: get(c) for c in columns}
    n = len(next(iter(cols.values()))) if cols else 0
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(columns)
        for i in range(n):
            w.writerow(["" if _missing(cols[c][i]) else _text(cols[c][i]) for c in columns])


def _missing(v) -> bool:
    return v is None or (isinstance(v, float) and v != v)


def _text(v) -> str:
    if isinstance(v, bool):
        return str(int(v))
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return str(v)


def _codes(values) -> np.ndarray:
    _, inverse = np.unique(np.asarray(values, dtype=str), return_inverse=True)
    return inverse.astype(np.int64)


def chisq_statistic(x: np.ndarray, y: np.ndarray, strata: np.ndarray, perms: np.ndarray | None = None):
    """DAGitty's stratified Pearson statistic (dagitty:::.ci.test.chisq) for integer codes.

    Within each stratum, rows and columns of the X-by-Y table with no records are dropped and
    a stratum with fewer than two non-empty rows or columns adds nothing. With `perms`
    (permutations x rows, indices into x), returns the statistic for each permuted X.
    """
    kx, ky, ks = x.max() + 1, y.max() + 1, strata.max() + 1
    xs = x[None, :] if perms is None else x[perms]
    cell = (strata[None, :] * kx + xs) * ky + y[None, :]
    b = xs.shape[0]
    counts = np.zeros((b, ks * kx * ky))
    for i in range(b):
        counts[i] = np.bincount(cell[i], minlength=ks * kx * ky)
    counts = counts.reshape(b, ks, kx, ky)
    rows, cols = counts.sum(3), counts.sum(2)
    n = rows.sum(2)
    valid = ((rows > 0).sum(2) >= 2) & ((cols > 0).sum(2) >= 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        expected = rows[..., :, None] * cols[..., None, :] / n[..., None, None]
        terms = np.where(expected > 0, (counts - expected) ** 2 / expected, 0.0)
    stat = (terms.sum((2, 3)) * valid).sum(1)
    return stat[0] if perms is None else stat


def _random_tables(rows: np.ndarray, cols: np.ndarray, m: int, rng: np.random.Generator) -> np.ndarray:
    """m random tables per stratum with the given row and column totals: shape (strata, m, kx, ky).

    Permuting X within a stratum gives exactly this distribution of tables (the multivariate
    hypergeometric distribution with both margins fixed), so drawing the tables directly is a
    permutation test whose cost does not grow with the number of records. Cells are drawn row
    by row with univariate hypergeometric draws, all strata and permutations at once.
    """
    v, kx = rows.shape
    ky = cols.shape[1]
    remaining = np.broadcast_to(cols[:, None, :], (v, m, ky)).astype(np.int64)
    out = np.zeros((v, m, kx, ky), dtype=np.int64)
    for a in range(kx):
        if a == kx - 1:
            out[:, :, a, :] = remaining
            break
        left = np.broadcast_to(rows[:, a][:, None], (v, m)).astype(np.int64)
        for b in range(ky):
            if b == ky - 1:
                draw = left
            else:
                good, bad = remaining[:, :, b], remaining[:, :, b + 1:].sum(axis=2)
                draw = np.zeros_like(left)
                k = left > 0
                if k.any():
                    draw[k] = rng.hypergeometric(good[k], bad[k], left[k])
            out[:, :, a, b] = draw
            remaining[:, :, b] -= draw
            left = left - draw
    return out


def permutation_p(x, y, strata, permutations: int, rng: np.random.Generator,
                  max_permutations: int = 99_999) -> tuple[float, float, int, int]:
    """Observed statistic, permutation p-value, number of strata, permutations used.

    X is permuted within strata (drawn as random tables with fixed margins, see
    _random_tables). Starts with `permutations`; while fewer than 10 permuted statistics reach
    the observed one, runs ten times as many (up to `max_permutations`), so small p-values are
    resolved finely enough for a multiple-testing correction.
    """
    x, y, strata = _codes(x), _codes(y), _codes(strata)
    kx, ky, ks = x.max() + 1, y.max() + 1, strata.max() + 1
    counts = np.zeros((ks, kx, ky))
    np.add.at(counts, (strata, x, y), 1)
    rows, cols = counts.sum(2), counts.sum(1)
    valid = ((rows > 0).sum(1) >= 2) & ((cols > 0).sum(1) >= 2)
    observed = chisq_statistic(x, y, strata)
    if not valid.any():
        return float(observed), 1.0, int(ks), 0
    R, C = rows[valid].astype(np.int64), cols[valid].astype(np.int64)
    n = R.sum(1)
    E = R[:, :, None] * C[:, None, :] / n[:, None, None]
    pos = E > 0
    inv = np.where(pos, 1 / np.where(pos, E, 1), 0.0)
    batch = int(max(1, min(2000, 4_000_000 // (len(R) * kx * ky))))
    hits, done, target = 0, 0, permutations
    while True:
        while done < target:
            m = min(batch, target - done)
            t = _random_tables(R, C, m, rng)
            stat = (((t - E[:, None]) ** 2) * inv[:, None]).sum(axis=(0, 2, 3))
            hits += int((stat >= observed - 1e-9 * max(1.0, observed)).sum())
            done += m
        if hits >= 10 or target >= max_permutations:
            break
        target = min(max_permutations, 10 * (target + 1) - 1)
    return float(observed), (1 + hits) / (1 + done), int(ks), done


def _rows(data, spec) -> np.ndarray:
    keep = np.ones(len(data), dtype=bool)
    for col, v in spec["where"].items():
        keep &= np.asarray(data[col], dtype=float) == v
    for col in spec["x"] + spec["y"] + spec["z"]:
        vals = data[col]
        if hasattr(vals, "isna"):
            keep &= ~vals.isna().to_numpy()
        else:
            keep &= ~np.asarray([_missing(v) for v in vals])
    return keep


def local_tests(graph: MGraph, data, items: Sequence[Implication], alpha: float = 0.05,
                conf_level: float = 0.95, permutations: int = 999, seed: int = 0,
                progress=None) -> list[TestResult]:
    """Test every testable item on the data with dagitty::ciTest (cis.chisq), Holm-corrected.

    `data` is a pandas DataFrame (or a mapping of column to values) with one column per
    fully observed variable, X_star (missing where unrecorded) and R_X for each partially
    observed X. Values are treated as categories. With `permutations` > 0 each test also gets
    a permutation p-value (X permuted within strata of the conditioning set), and the
    statistic is checked against DAGitty's.
    """
    testable = [i for i in items if i.testable]
    specs, seen = [], {}
    for k, item in enumerate(testable):
        s = test_spec(graph, item.test)
        key = json.dumps(s, sort_keys=True)
        seen.setdefault(key, []).append(k)
        if len(seen[key]) == 1:
            specs.append({"id": key, **s})
    results: list[TestResult] = [None] * len(testable)  # type: ignore[list-item]
    if specs:
        columns = sorted({c for s in specs for c in s["x"] + s["y"] + s["z"] + list(s["where"])})
        missing = [c for c in columns if c not in data]
        if missing:
            raise KeyError(f"the data has no column for: {missing}")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.csv"
            write_csv(path, data, columns)
            res = run_r({"data": str(path), "tests": specs, "conf_level": conf_level})
        rng = np.random.default_rng(seed)
        for done, (spec, r) in enumerate(zip(specs, res["tests"])):
            if progress:
                progress(done, len(specs))
            if "error" in r:
                out = TestResult(None, r["n"], note=r["error"], alpha=alpha)
            elif "constant" in r:
                out = TestResult(None, r["n"], note=f"{r['constant']} has one value in these records, so nothing can be tested",
                                 alpha=alpha)
            else:
                out = TestResult(None, r["n"], r["x2"], r["df"], r["p"], None, None, r["rmsea"],
                                 (r["rmsea_lo"], r["rmsea_hi"]), alpha=alpha)
                if permutations and r["df"]:
                    rows = _rows(data, spec)
                    pick = lambda cols: [np.asarray(data[c])[rows] for c in cols]  # noqa: E731
                    (xv,), (yv,) = pick(spec["x"]), pick(spec["y"])
                    zv = pick(spec["z"])
                    strata = (np.array(["|".join(map(_text, t)) for t in zip(*zv)]) if zv else np.zeros(rows.sum(), dtype=int))
                    stat, out.p_perm, out.strata, out.permutations = permutation_p(xv, yv, strata, permutations, rng)
                    if not np.isclose(stat, r["x2"], rtol=1e-8, atol=1e-8):
                        raise AssertionError(f"statistic {stat} differs from DAGitty's {r['x2']} for {spec}")
                if not r["df"]:
                    out.note = "no stratum has both variables varying (df = 0), so nothing can be tested"
            for k in seen[spec["id"]]:
                results[k] = TestResult(**{**out.__dict__, "implication": testable[k]})
    informative = [r for r in results if r.p_used is not None and r.df]
    for r, p in zip(informative, _holm([r.p_used for r in informative])):
        r.p_holm = p
    return results
