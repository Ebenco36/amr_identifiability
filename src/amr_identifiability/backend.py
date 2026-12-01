"""Run the data check on large tables, for the explorer's Data tab in server mode.

The page sends a graph and how the table's columns map to its nodes; this module prepares the
table the same way the page does (core/datatest.js `prepare`), runs the dagitty-based tests
and the prevalence estimate, and returns JSON the page draws. Rows never leave this process:
the page receives column summaries and results only.

    prepared = prepare(graph, frame, mapping)          # like MG.datatest.prepare
    result = run_check(prepared, target="Yk", by="site")
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Iterable, Mapping

import numpy as np

from amr_identifiability.dagitty_bridge import (
    Implication,
    TestResult,
    classify,
    formula_assumptions,
    implications,
    local_tests,
    run_r,
)
from amr_identifiability.mgraph import PROXY_SUFFIX, R_PREFIX, Independence, MGraph
from amr_identifiability.prevalence import estimate_layers

MISSING = {"", "na", "nan", "null", "none", "."}


class Cancelled(Exception):
    pass


# ---------------------------------------------------------------------- columns


def _is_missing(series) -> np.ndarray:
    import pandas as pd

    text = series.astype("string").str.strip().str.lower()
    return (series.isna() | text.isin(MISSING) | text.isna()).to_numpy(dtype=bool)


def encode(series) -> tuple[np.ndarray, list[str]]:
    """Integer codes (NaN where missing) and labels, numeric labels sorted numerically (as the page)."""
    missing = _is_missing(series)
    text = series.astype("string").str.strip()
    present = sorted(set(text[~missing].tolist()))
    try:
        nums = [float(v) for v in present]
        present = [v for _, v in sorted(zip(nums, present))]
    except ValueError:
        pass
    index = {v: i for i, v in enumerate(present)}
    codes = np.full(len(series), np.nan)
    codes[~missing] = [index[v] for v in text[~missing].tolist()]
    return codes, present


def summarise(frame) -> list[dict]:
    """Per column: name, share empty, number of distinct values (no values are returned)."""
    out = []
    for c in frame.columns:
        missing = _is_missing(frame[c])
        out.append({"name": str(c), "empty": float(missing.mean()) if len(frame) else 0.0,
                    "levels": int(frame[c][~missing].nunique())})
    return out


def variables(graph: MGraph) -> list[str]:
    return sorted(graph.fully_observed | graph.partially_observed)


def guess_mapping(graph: MGraph, columns: Iterable[str]) -> dict:
    """Column for each variable by name (mirrors MG.datatest.guessMapping)."""
    columns = list(columns)
    lower = {c.lower(): c for c in columns}

    def find(*names):
        for n in names:
            if n in columns:
                return n
        for n in names:
            if n.lower() in lower:
                return lower[n.lower()]
        return None

    out = {}
    for v in variables(graph):
        partial = v in graph.partially_observed
        out[v] = {"column": find(v + PROXY_SUFFIX, v) if partial else find(v),
                  "indicator": find(R_PREFIX + v) if partial else None}
    return out


@dataclass
class Prepared:
    graph: MGraph
    frame: object                   # pandas DataFrame in the graph's naming, integer codes
    labels: dict[str, list[str]]
    latent_added: list[str]
    collapsed: list[str]
    problems: list[str]
    cluster: str | None = None
    groups: object = None           # the `by` column (site), if any
    n: int = 0
    notes: list[str] = field(default_factory=list)


def prepare(graph: MGraph, frame, mapping: Mapping | None = None, cluster: str | None = None,
            by: str | None = None) -> Prepared:
    """The analysis graph and coded table (mirrors MG.datatest.prepare)."""
    import pandas as pd

    mapping = mapping or guess_mapping(graph, frame.columns)
    out, labels, problems, hidden, collapsed = {}, {}, [], set(), []
    for v in variables(graph):
        m = mapping.get(v) or {}
        col = m.get("column")
        if not col:
            hidden.add(v)
            if v in graph.partially_observed:
                hidden |= {R_PREFIX + v, v + PROXY_SUFFIX}
            continue
        if col not in frame.columns:
            raise KeyError(f"no column {col} in the table")
        codes, levels = encode(frame[col])
        empty = int(np.isnan(codes).sum())
        if v not in graph.partially_observed:
            if empty:
                problems.append(f"{v} is fully observed in the graph, but {empty} rows of {col} are empty. Make {v} "
                                f"partially observed (drop Missingness R on it in the Build panel), or fill the gaps.")
            out[v], labels[v] = codes, levels
            continue
        r = np.isnan(codes).astype(int)
        if m.get("indicator"):
            given = frame[m["indicator"]].astype("string").str.strip().to_numpy()
            ok = ((given == "1") & (r == 1)) | ((given == "0") & (r == 0))
            if not ok.all():
                bad = int(np.flatnonzero(~ok)[0])
                problems.append(f"{m['indicator']} must be 1 exactly where {col} is empty (R = 1 means missing); "
                                f"row {bad + 2} disagrees.")
        r_name, star = R_PREFIX + v, v + PROXY_SUFFIX
        lone = not graph.parents(r_name) and graph.children(r_name) <= {star} and not graph.children(star)
        if not empty and lone:
            collapsed.append(v)
            out[v], labels[v] = codes, levels
        else:
            out[star], labels[star] = codes, levels
            out[r_name], labels[r_name] = r, ["0", "1"]
    drop = {n for v in collapsed for n in (R_PREFIX + v, v + PROXY_SUFFIX)}
    g = MGraph([e for e in graph.edges if not (set(e) & drop)], latent=(graph.latent | hidden) - drop,
               nodes=set(graph.nodes) - drop, name=graph.name)
    table = pd.DataFrame(out, index=frame.index)
    if cluster:
        table["anon_id"] = frame[cluster].astype("string").to_numpy()
    groups = frame[by].astype("string").fillna("(empty)").to_numpy() if by else None
    return Prepared(g, table, labels, sorted(hidden), sorted(collapsed), problems, cluster, groups, len(frame))


# ---------------------------------------------------------------------- running a check


def _num(v):
    if v is None:
        return None
    v = float(v)
    return None if math.isnan(v) or math.isinf(v) else v


def _result_json(t: TestResult) -> dict:
    out = {"n": t.n, "x2": _num(t.x2), "df": _num(t.df), "p": _num(t.p), "pPerm": _num(t.p_perm), "permutations": t.permutations,
           "pHolm": _num(t.p_holm), "rmsea": _num(t.rmsea), "strata": t.strata, "sparse": t.sparse, "note": t.note}
    if t.p_holm is not None:
        out["pUsed"], out["rejected"] = _num(t.p_used), bool(t.rejected)
    return out


def _item_json(i: Implication) -> dict:
    return {"x": sorted(i.statement.x), "y": sorted(i.statement.y), "statement": str(i.statement), "testable": i.testable,
            "test": str(i.test) if i.test else None, "recorded": i.recorded, "reason": i.reason, "source": i.source}


def _one_per_cluster(frame, seed: int):
    if "anon_id" not in frame:
        return frame
    from amr_identifiability.analysis_table import one_per_patient

    return one_per_patient(frame, seed)


def _parse(text: str) -> Independence:
    return Independence.parse(text)


def families(g: MGraph, lay: dict | None) -> dict[str, list[Implication]]:
    """The statements each layer puts to the data, grouped so each family gets its own Holm correction.

        conditional     every independence the graph implies (DAGitty), Theorems 4–5
        mcar, vmar      what MCAR and v-MAR would imply (Theorem 6, Corollary 3); rejections show
                        the simpler mechanisms do not fit, whatever the graph says
        sequential      the independences the sequential factorisation uses
        rfactorisation  the independences each R-factorisation factor uses
    """
    out = {"conditional": implications(g)}
    if lay:
        mech = lay.get("mechanism") or {}
        out["mcar"] = [classify(g, _parse(t), source="mcar") for t in mech.get("mcarTests", [])]
        out["vmar"] = [classify(g, _parse(t), source="vmar") for t in mech.get("vmarTests", [])] if mech.get("vmarTestable") else []
        seq = lay.get("sequential") or {}
        out["sequential"] = formula_assumptions(g, seq["expr"]) or [] if seq.get("found") else []
        rf = lay.get("rfactorisation") or {}
        rf_items = []
        for f in rf.get("factors", []) if rf.get("found") else []:
            for key in ("drop", "add"):
                if f.get(key):
                    rf_items.append(classify(g, _parse(f[key]), source="rfactorisation"))
        out["rfactorisation"] = rf_items
    return out


LAMBDAS = [round(-2 + 0.25 * i, 2) for i in range(17)]


def _sensitivity(frame, target: str, lay: dict, bootstrap: int, seed: int, lambdas, graph=None) -> dict | None:
    """The self-masking tilt curve (sensitivity.curve) with the same Poisson patient bootstrap."""
    from amr_identifiability.prevalence import poisson_replicates
    from amr_identifiability.sensitivity import curve

    groups = frame["anon_id"].to_numpy() if "anon_id" in frame else np.arange(len(frame))
    reps = poisson_replicates(groups, bootstrap, seed) if bootstrap else None
    c = curve(frame, target, lay, lambdas, replicates=reps, kinds=("logistic",), graph=graph)
    if not c:
        return None
    return {"lambdas": c["lambdas"], "route": c["route"],
            "kinds": {k: {kk: vv for kk, vv in v.items() if kk != "draws"} for k, v in c["kinds"].items()}}


def run_check(prepared: Prepared, target: str | None = "Yk", alpha: float = 0.05, permutations: int = 999,
              bootstrap: int = 200, one_per_cluster: bool = True, seed: int = 0, by_groups: bool = True, lambdas=LAMBDAS,
              progress: Callable[[str, float], None] | None = None,
              cancelled: Callable[[], bool] | None = None) -> dict:
    """Mohan & Pearl's workflow on the table, layer by layer, as JSON for the page.

    Layers: conditional independences (DAGitty), the missingness mechanism, complete and
    available cases (Corollary 2), sequential factorisation (Theorem 1), R-factorisation
    (Section 3.2, Theorem 2), recovery by intervention (Section 3.3) and Theorem 3. Every layer
    that recovers the target is estimated from the same bootstrap samples, so their agreement
    can be judged. With `prepared.groups` (a site column), everything is also run per group.
    """
    if prepared.problems:
        raise ValueError(" ".join(prepared.problems))
    g = prepared.graph
    say = progress or (lambda stage, share: None)
    stop = cancelled or (lambda: False)
    say("Working out each method for the graph", 0.01)
    lay = engine_layers(g, target) if target else None
    say("Listing the graph's claims with DAGitty", 0.03)
    fam = families(g, lay)
    out = {
        "dagitty": run_r({})["dagitty_version"],
        "graph": {"latentAdded": prepared.latent_added, "collapsed": prepared.collapsed, "name": g.name},
        "rows": prepared.n, "target": target, "alpha": alpha,
        "layers": lay,
        "families": {k: [_item_json(i) for i in v] for k, v in fam.items()},
        "groups": {},
    }
    groups = [("All rows", np.ones(prepared.n, dtype=bool))]
    if prepared.groups is not None and by_groups:
        for name in sorted(set(prepared.groups.tolist())):
            groups.append((str(name), prepared.groups == name))
    total_tests = sum(sum(i.testable for i in v) for v in fam.values())
    for k, (name, rows) in enumerate(groups):
        if stop():
            raise Cancelled()
        frame = prepared.frame[rows]
        share = lambda x, k=k: (k + x) / len(groups)  # noqa: E731
        test_rows = _one_per_cluster(frame, seed) if one_per_cluster else frame
        group = {"rows": int(rows.sum()), "testedRows": len(test_rows), "tests": {}}
        done_before = 0
        for fname, items in fam.items():
            def tick(done, total, name=name, share=share, before=done_before):
                if stop():
                    raise Cancelled()
                say(f"{name}: test {before + done + 1} of {total_tests}", share(0.05 + 0.6 * (before + done) / max(1, total_tests)))

            tests = local_tests(g, test_rows, items, alpha=alpha, permutations=permutations, seed=seed, progress=tick) if items else []
            testable = [i for i in items if i.testable]
            done_before += len(testable)
            by_item = {id(i): t for i, t in zip(testable, tests)}
            group["tests"][fname] = [_result_json(by_item[id(i)]) if id(i) in by_item else None for i in items]
        if lay and target:
            def boot(done, total, name=name, share=share):
                if stop():
                    raise Cancelled()
                say(f"{name}: bootstrap {done + 1} of {total}", share(0.7 + 0.3 * done / max(1, total)))

            say(f"{name}: estimating", share(0.7))
            try:
                group["estimates"] = estimate_layers(g, frame, target, lay, bootstrap=bootstrap, seed=seed, progress=boot)
            except (ValueError, KeyError) as exc:
                group["estimates"] = {"error": str(exc)}
            say(f"{name}: self-masking sensitivity", share(0.95))
            group["sensitivity"] = _sensitivity(frame, target, lay, bootstrap, seed, lambdas, g)
        out["groups"][name] = group
    say("Done", 1.0)
    return out


def engine_layers(g: MGraph, target: str) -> dict:
    from amr_identifiability.engine import layers

    return layers(g, target)
