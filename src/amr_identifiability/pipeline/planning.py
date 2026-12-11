"""Plan a run (no data needed): the graphs, Mohan & Pearl's layers, and the counts each site must return.

For every model and target the plan records
  - the graph (DAGitty text) after nodes the data lack are made latent,
  - engine.layers: mechanism, Corollary 2, sequential factorisation, R-factorisation,
    intervention, Theorem 3,
  - the statements put to the data, by family (graph claims from DAGitty, MCAR, v-MAR, and each
    formula's assumptions), each with the test it needs,
and a list of count queries: the columns whose combinations a site must count. Test queries are
counted on one record per patient; the estimation query of each model and target is counted on
every record, with bootstrap replicates. Sites return only these counts.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from mgraph_explorer.io.dagitty import load_dagitty, to_dagitty
from mgraph_explorer.graph.mgraph import PROXY_SUFFIX, R_PREFIX, MGraph
from amr_identifiability.models import build_model
from amr_identifiability.pipeline.config import reporting_nodes

PLAN_VERSION = 1


def graphs(study) -> dict[str, MGraph]:
    """Every model of the study, with nodes the data lack made latent."""
    from mgraph_explorer.adapters.dagitty import analysis_graph

    from .cascade_prior import cascade_informed, load_evidence

    n = len(study.upstream)
    out: dict[str, MGraph] = {}
    evidence = load_evidence(study.evidence, study) if study.evidence else None
    reporting = reporting_nodes(study)
    for name in study.models:
        if name in ("M1", "M2", "M3"):
            out[name] = build_model(name, n, reporting)
        elif name == "M1-cascade":
            if evidence is None:
                continue  # needs cascade.evidence
            out[name] = cascade_informed(build_model("M1", n, reporting), evidence, name="M1-cascade")
        else:
            raise ValueError(f"unknown model {name}; use M1, M2, M3, M1-cascade, or [models] files")
    for f in study.model_files:
        g = load_dagitty(f)
        out[Path(f).stem] = g
    absent = {v for v, policy in study.absent.items() if policy == "latent"}
    for name, g in list(out.items()):
        if absent & g.nodes:
            measured = (g.fully_observed | g.partially_observed) - absent
            out[name] = analysis_graph(g, measured)
    return out


def column(g: MGraph, v: str) -> str:
    return v + PROXY_SUFFIX if v in g.partially_observed else v


def estimation_columns(g: MGraph, target: str, lay: dict) -> list[str]:
    """Every column any layer's estimator reads, for one count query."""
    from mgraph_explorer.estimation.prevalence import expression_columns

    cols = {target + PROXY_SUFFIX, R_PREFIX + target}
    for key in ("sequential", "intervention"):
        if (lay.get(key) or {}).get("found"):
            cols |= set(expression_columns(lay[key]["expr"]))
    rf = lay.get("rfactorisation") or {}
    if rf.get("found"):
        cols |= set(g.indicators)
        for f in rf["factors"]:
            cols |= {column(g, v) for v in f["given"]} | set(f["zeros"]) | {f["indicator"]}
            if f.get("expr"):
                cols |= set(expression_columns(f["expr"]))
    for c in list(cols):
        if c.startswith(R_PREFIX) and c[len(R_PREFIX):] in g.partially_observed:
            cols.add(c[len(R_PREFIX):] + PROXY_SUFFIX)
    return sorted(cols)


def make(study, progress=print) -> dict:
    from mgraph_explorer.viz.backend import _item_json, families
    from mgraph_explorer.adapters.dagitty import test_spec
    from mgraph_explorer.identification.engine import layers

    from .cascade_prior import load_evidence

    queries: dict[str, dict] = {}

    def query(sample: str, columns, replicates: bool) -> str:
        cols = sorted(set(columns))
        key = json.dumps([sample, cols, replicates])
        qid = "q" + hashlib.sha256(key.encode()).hexdigest()[:10]
        queries.setdefault(qid, {"sample": sample, "columns": cols, "replicates": replicates})
        return qid

    models = {}
    for name, g in graphs(study).items():
        progress(f"plan: {name}")
        entry = {"dagitty": to_dagitty(g), "latent": sorted(g.latent), "targets": {}}
        for target in study.targets:
            if target not in g.partially_observed:
                entry["targets"][target] = {"error": f"{target} is not partially observed in {name}"}
                continue
            lay = layers(g, target)
            fam = families(g, lay)
            fams = {}
            for fname, items in fam.items():
                rows = []
                for it in items:
                    j = _item_json(it)
                    if it.testable:
                        spec = test_spec(g, it.test)
                        j["spec"] = spec
                        j["query"] = query("tests", spec["x"] + spec["y"] + spec["z"] + list(spec["where"]), False)
                    rows.append(j)
                fams[fname] = rows
            recoverable = any((lay.get(k) or {}).get("found") for k in ("sequential", "rfactorisation", "intervention"))
            est = query("all", estimation_columns(g, target, lay), True) if recoverable else \
                query("all", [target + PROXY_SUFFIX, R_PREFIX + target], True)
            entry["targets"][target] = {"layers": lay, "families": fams, "estimation_query": est}
        models[name] = entry
    plan = {
        "version": PLAN_VERSION,
        "study": study.name,
        "study_digest": study.digest(),
        "models": models,
        "queries": queries,
        "evidence": load_evidence(study.evidence, study) if study.evidence else None,
    }
    plan["digest"] = hashlib.sha256(json.dumps({k: plan[k] for k in ("study_digest", "models", "queries")},
                                               sort_keys=True, default=str).encode()).hexdigest()[:16]
    return plan


def graph_of(plan: dict, model: str) -> MGraph:
    from mgraph_explorer.io.dagitty import parse_dagitty

    entry = plan["models"][model]
    g = parse_dagitty(entry["dagitty"], name=model)
    return g.with_changes(latent=set(entry["latent"]) & g.nodes)


def write(plan: dict, out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    path = out / "plan.json"
    path.write_text(json.dumps(plan, indent=1, default=str))
    return path


def read(out: Path) -> dict:
    path = Path(out) / "plan.json"
    if not path.exists():
        raise FileNotFoundError(f"{path}: run `amr-mdag pipeline plan` first")
    return json.loads(path.read_text())
