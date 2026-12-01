"""Bridges to other libraries, so graphs and checks are not rebuilt from scratch.

    as_mgraph(obj)            an MGraph from an MGraph, DAGitty text or file, an edge list,
                              a networkx DiGraph, or a DoWhy CausalModel
    from_networkx(g)          node attribute latent=True marks a latent node
    from_dowhy(model)         the graph of a dowhy.CausalModel (DoWhy is not imported here)
    to_networkx(graph)        the m-graph as a networkx DiGraph with role attributes
    ananke_full_law(graph)    Ananke's full-law check (Nabi, Bhattacharya & Shpitser 2020), run
                              in Ananke's own Python 3.11 environment through uv; None if uv
                              is not installed
    dosearch(graph, target)   the dosearch R package (Tikka, Hyttinen & Karvanen 2021): is
                              P(target | given) identifiable, with its formula; a second,
                              independent engine. The package is looked for in AMR_R_LIB
                              (default ~/.cache/amr-mdag/r-lib) and R's own libraries

Indicators are nodes named R_<variable>; a variable with an indicator is partially observed.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

from amr_identifiability.mgraph import PROXY_SUFFIX, R_PREFIX, MGraph

ANANKE_HELPER = Path(__file__).with_name("ananke_full_law.py")
ANANKE_ENV = ["uv", "run", "--quiet", "--no-project", "--python", "3.11", "--with", "ananke-causal",
              "--with", "statsmodels>=0.14.4", "--with", "scipy>=1.15", "python", "-I", str(ANANKE_HELPER)]


def with_proxies(graph: MGraph) -> MGraph:
    """Add the proxy X_star (with X -> X_star <- R_X) for every indicator R_X whose proxy is absent."""
    edges, nodes = set(graph.edges), set(graph.nodes)
    for r in [n for n in nodes if n.startswith(R_PREFIX)]:
        v = r[len(R_PREFIX):]
        if v in nodes and v + PROXY_SUFFIX not in nodes:
            edges |= {(v, v + PROXY_SUFFIX), (r, v + PROXY_SUFFIX)}
            nodes.add(v + PROXY_SUFFIX)
    if nodes == set(graph.nodes):
        return graph
    return MGraph(edges, latent=graph.latent, nodes=nodes, name=graph.name, positions=graph.positions)


def from_networkx(g) -> MGraph:
    latent = [n for n, d in g.nodes(data=True) if d.get("latent") or d.get("observed") in (False, "no")]
    return with_proxies(MGraph([(str(a), str(b)) for a, b in g.edges()], latent=[str(n) for n in latent], nodes=[str(n) for n in g.nodes()]))


def from_dowhy(model) -> MGraph:
    """The graph of a dowhy.CausalModel; DoWhy marks unobserved nodes with observed="no"."""
    inner = getattr(model, "_graph", None)
    g = getattr(inner, "_graph", inner)
    if g is None or not hasattr(g, "edges"):
        raise TypeError("not a DoWhy CausalModel (no _graph)")
    return from_networkx(g)


def to_networkx(graph: MGraph):
    import networkx as nx

    g = nx.DiGraph()
    for n in graph.nodes:
        role = ("latent" if n in graph.latent else "indicator" if n in graph.indicators else "proxy" if n in graph.proxies
                else "partially observed" if n in graph.partially_observed else "fully observed")
        g.add_node(n, role=role, latent=n in graph.latent)
    g.add_edges_from(graph.edges)
    return g


def as_mgraph(obj) -> MGraph:
    if isinstance(obj, MGraph):
        return obj
    if hasattr(obj, "_graph") and hasattr(obj, "identify_effect"):
        return from_dowhy(obj)
    if hasattr(obj, "nodes") and hasattr(obj, "edges") and hasattr(obj, "is_directed"):
        return from_networkx(obj)
    if isinstance(obj, Path) or (isinstance(obj, str) and "\n" not in obj and len(obj) < 4096 and Path(obj).is_file()):
        obj = Path(obj).read_text(encoding="utf-8")
    if isinstance(obj, str):
        from amr_identifiability.dagitty import _strip_comments, parse_dagitty

        text = obj.strip()
        if _strip_comments(text).strip().startswith(("dag", "pdag")):      # a file may open with comments
            return with_proxies(parse_dagitty(text))
        from amr_identifiability.viz import run_node

        parsed = json.loads(run_node({"action": "parse", "texts": [text]}))[0]
        if "spec" not in parsed:
            raise ValueError(f"cannot read the graph: {parsed.get('error', 'unrecognised format')}")
        spec = parsed["spec"]
        return MGraph([tuple(e) for e in spec["edges"]], latent=[n["id"] for n in spec["nodes"] if n.get("latent")],
                      nodes=[n["id"] for n in spec["nodes"]])
    if isinstance(obj, (list, tuple)):
        return with_proxies(MGraph([tuple(e) for e in obj]))
    raise TypeError(f"cannot read a graph from {type(obj).__name__}")


def _latent_projection(graph: MGraph, observed: set[str]):
    """Directed edges a -> b through latent-only chains, and bidirected a <-> b for nodes that
    share a latent ancestor through latent-only paths (Verma & Pearl's latent projection)."""
    import networkx as nx

    g = nx.DiGraph(list(graph.edges))
    g.add_nodes_from(graph.nodes)
    hidden = set(graph.nodes) - observed

    def reach(start):   # observed nodes reached from start through hidden nodes only
        out, stack, seen = set(), [start], {start}
        while stack:
            x = stack.pop()
            for c in g.successors(x):
                if c in seen:
                    continue
                seen.add(c)
                if c in observed:
                    out.add(c)
                elif c in hidden:
                    stack.append(c)
        return out

    di = {(a, b) for a in observed for b in reach(a) if a != b}
    bi = set()
    for u in hidden:
        kids = sorted(reach(u))
        for i, a in enumerate(kids):
            for b in kids[i + 1:]:
                bi.add((a, b))
    return di, bi


def ananke_full_law(graph: MGraph, timeout: float = 600) -> bool | None:
    """Is the full law p(X, R) identified (Nabi et al. 2020)? None when uv is unavailable.

    Hidden variables are passed as bidirected edges between their observed children, which
    is Ananke's ADMG form of the m-graph's latent projection.
    """
    if shutil.which("uv") is None:
        return None
    vm = sorted(graph.partially_observed)
    names = {v: f"X_{i}" for i, v in enumerate(vm, 1)}
    names.update({R_PREFIX + v: f"R_{i}" for i, v in enumerate(vm, 1)})
    names.update({v: f"V_{v}" for v in graph.fully_observed})
    proxies = {v + PROXY_SUFFIX for v in vm}
    keep = [n for n in graph.nodes if n in names]
    di, bi = _latent_projection(graph, set(names))
    di = {(names[a], names[b]) for a, b in di}
    bi = {tuple(sorted((names[a], names[b]))) for a, b in bi}
    payload = [{"vertices": [names[n] for n in keep], "di": sorted(map(list, di)), "bi": sorted(map(list, bi))}]
    out = subprocess.run(ANANKE_ENV, input=json.dumps(payload), capture_output=True, text=True, timeout=timeout)
    if out.returncode != 0:
        raise RuntimeError(out.stderr.strip().splitlines()[-1] if out.stderr.strip() else "Ananke failed")
    return bool(json.loads(out.stdout)[0])


DOSEARCH_BRIDGE = Path(__file__).resolve().parents[1] / "r" / "dosearch_bridge.R"
R_LIB = os.environ.get("AMR_R_LIB", "~/.cache/amr-mdag/r-lib")


def dosearch_problem(graph: MGraph, target, given=()) -> dict:
    """The problem in dosearch's syntax: edges among substantive nodes and indicators, latent
    nodes projected to bidirected edges, X* for each partially observed X."""
    observed = (graph.fully_observed | graph.partially_observed | graph.indicators)
    di, bi = _latent_projection(graph, set(observed))
    lines = [f"{a} -> {b}" for a, b in sorted(di)] + [f"{a} <-> {b}" for a, b in sorted(bi)]
    # dosearch reads only edges; an isolated node cannot change the identification of others
    used = {n for line in lines for n in line.replace("<->", "->").split(" -> ")}
    pm = sorted(v for v in graph.partially_observed if v in used or R_PREFIX + v in used)
    md = ", ".join(f"{R_PREFIX}{v} : {v}" for v in pm)
    data = ", ".join(sorted(v for v in graph.fully_observed if v in used) + [v + "*" for v in pm] + [R_PREFIX + v for v in pm])
    q = ", ".join(target) + (" | " + ", ".join(given) if given else "")
    return {"graph": "\n".join(lines), "missing_data": md, "data": f"p({data})", "query": f"p({q})"}


def dosearch_outcome(result: dict, seconds: float, problem: dict | None = None) -> str:
    """What a dosearch run established: "identified", "size_limit", "timeout", "search_exhausted"
    (its incomplete search ended without a formula) or "error". Only "identified" is a verdict;
    none of the others is evidence of non-identification."""
    if result.get("identifiable"):
        return "identified"
    error = str(result.get("error", ""))
    if "more than 30 nodes" in error:
        return "size_limit"
    if error:
        if problem is not None and _dosearch_nodes(problem) > 30:
            return "size_limit"                 # large inputs can fail inside dosearch before its own check
        return "error"
    elapsed = result.get("elapsed_ms")
    if elapsed is None or elapsed != elapsed:   # no timing: a failed search cannot be called exhausted
        return "timeout"
    return "timeout" if float(elapsed) >= 0.95 * seconds * 1000 else "search_exhausted"


def _dosearch_nodes(problem: dict) -> int:
    """dosearch's internal node count: each variable or proxy, plus an intervention node for each."""
    names = {n for line in problem["graph"].splitlines() for n in line.replace("<->", "->").split(" -> ")}
    proxies = [m for m in problem["missing_data"].split(",") if m.strip()]
    return 2 * (len(names) + len(proxies))


_DOSEARCH_R: list = []


def _dosearch_rscript() -> str | None:
    """RSCRIPT if set; otherwise the first R that can load dosearch. A package compiled for one R
    installation can crash another, so the R first on PATH is not always usable."""
    if os.environ.get("RSCRIPT"):
        return os.environ["RSCRIPT"]
    if _DOSEARCH_R:
        return _DOSEARCH_R[0]
    first = shutil.which("Rscript")
    lib = str(Path(R_LIB).expanduser())
    # run it, not only load it: a mismatched build can load and then abort R on the first search
    probe = (f'.libPaths(c({json.dumps(lib)}, .libPaths())); r <- dosearch::dosearch("p(x, y)", "p(y | do(x))", "x -> y"); '
             'q(status = !isTRUE(r$identifiable))')
    for exe in dict.fromkeys(x for x in (first, "/opt/homebrew/bin/Rscript", "/usr/local/bin/Rscript") if x and Path(x).exists()):
        try:
            if subprocess.run([exe, "-e", probe], capture_output=True, timeout=120).returncode == 0:
                _DOSEARCH_R.append(exe)
                return exe
        except (OSError, subprocess.TimeoutExpired):
            continue
    return first


def dosearch(problems, seconds: float = 10, timeout: float = 3600) -> list[dict] | None:
    """Run dosearch on [(graph, target, given)]; None when R or dosearch is not available. Each result
    carries `outcome` (dosearch_outcome), so a size limit or a timeout is never read as a verdict."""
    import tempfile

    exe = _dosearch_rscript()
    if exe is None:
        return None
    items = [{**dosearch_problem(g, t, gv), "seconds": seconds} for g, t, gv in problems]
    with tempfile.TemporaryDirectory() as tmp:
        req, res = Path(tmp) / "req.json", Path(tmp) / "res.json"
        lib = str(Path(R_LIB).expanduser())
        req.write_text(json.dumps({"lib": lib if Path(lib).exists() else None, "items": items}))
        done = subprocess.run([exe, str(DOSEARCH_BRIDGE), str(req), str(res)], capture_output=True, text=True, timeout=timeout)
        if done.returncode != 0:
            if "there is no package called" in done.stderr:
                return None
            raise RuntimeError(done.stderr.strip().splitlines()[-1] if done.stderr.strip() else "dosearch failed")
        results = json.loads(res.read_text())["items"]
    for result, item in zip(results, items):
        result["outcome"] = dosearch_outcome(result, seconds, item)
    return results
