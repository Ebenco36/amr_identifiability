"""Graphs to plain data for the browser explorer."""

from __future__ import annotations

import re
from typing import Iterable

import networkx as nx

from amr_identifiability.mgraph import MGraph
from amr_identifiability.models import MODEL_NAMES, NODE_DESCRIPTIONS, build_model

SCALE = 90.0  # pixels per DAGitty layout unit


def describe(node: str) -> str:
    """A readable description of a node, including the numbered upstream antibiotics."""
    if node in NODE_DESCRIPTIONS:
        return NODE_DESCRIPTIONS[node]
    m = re.fullmatch(r"(R_)?Yj(\d*)(_star)?", node)
    if m:
        which = f"upstream antibiotic {m.group(2)}" if m.group(2) else "the upstream antibiotic"
        if m.group(1):
            return f"missingness of the result for {which}"
        if m.group(3):
            return f"recorded resistance to {which}"
        return f"resistance to {which}"
    return ""


def _fallback_positions(graph: MGraph) -> dict[str, tuple[float, float]]:
    """Layered layout for nodes without DAGitty coordinates: depth down, alphabetical across."""
    g = graph.graph
    depth: dict[str, int] = {}
    for n in nx.topological_sort(g):
        depth[n] = max((depth[p] + 1 for p in g.predecessors(n)), default=0)
    layers: dict[int, list[str]] = {}
    for n, d in depth.items():
        layers.setdefault(d, []).append(n)
    out = {}
    for d, members in layers.items():
        members.sort()
        for i, n in enumerate(members):
            out[n] = ((i - (len(members) - 1) / 2) * 1.7, d * 1.5)
    return out


def labelled(labels: dict[str, str]):
    """A describe() for a model family with its own node labels: X, R_X, X_star and trigger L_X."""
    def describe_with(node: str) -> str:
        if node in labels:
            return labels[node]
        m = re.fullmatch(r"(R_|L_)?(.+?)(_star)?", node)
        base = labels.get(m.group(2)) if m else None
        if not base:
            return ""
        base = base.split(":")[0]
        if m.group(1) == "R_":
            return f"missingness of {base} (1 = missing)"
        if m.group(1) == "L_":
            return f"trigger: {base} recorded as resistant"
        if m.group(3):
            return f"{base}, as recorded"
        return base
    return describe_with


def model_payload(graph: MGraph, key: str | None = None, family: str | None = None, upstream: int | None = None,
                  *, variant: str | None = None, variant_label: str | None = None, group: str | None = None,
                  title: str | None = None, labels: dict[str, str] | None = None) -> dict:
    """One graph as JSON-ready data: nodes with layout and descriptions, and edges. `group`, `variant`
    and `title` place a built-in model in the explorer's switch (family x variant within a group)."""
    desc = labelled(labels) if labels else describe
    positions = dict(graph.positions)
    missing = graph.nodes - set(positions)
    if missing:
        fallback = _fallback_positions(graph)
        if positions:  # place unplaced nodes below the existing layout
            base = max(y for _, y in positions.values()) + 2
            for n in missing:
                positions[n] = (fallback[n][0], base + fallback[n][1])
        else:
            positions = fallback
    out = {
        "key": key or graph.name or "graph",
        "name": graph.name or key or "graph",
        "family": family,
        "upstream": upstream,
        "nodes": [
            {
                "id": n,
                "latent": n in graph.latent,
                "x": round(positions[n][0] * SCALE, 2),
                "y": round(positions[n][1] * SCALE, 2),
                "description": desc(n),
            }
            for n in sorted(graph.nodes)
        ],
        "edges": sorted([list(e) for e in graph.edges]),
    }
    for k, v in (("variant", variant), ("variantLabel", variant_label), ("group", group), ("title", title)):
        if v is not None:
            out[k] = v
    return out


def default_models(upstream: Iterable[int] = (4, 1)) -> list[tuple[MGraph, str, str, int]]:
    """M1, M2 and M3 for each upstream count, as (graph, key, family, upstream)."""
    return [(build_model(name, n), f"{name}-{n}", name, n) for n in upstream for name in MODEL_NAMES]


EARLIER_GROUP = "Earlier AMR models (Oct 2026)"


def builtin_payloads() -> tuple[list[dict], dict[str, MGraph]]:
    """The explorer's built-in models: the meropenem family M_base ... M4 (each as drawn, as the
    analysis graph, and per hospital), then the earlier M1-M3 (4 and 1 upstream)."""
    from amr_identifiability.amr import meropenem as mp

    payloads, graphs = [], {}
    for e in mp.explorer_entries():
        payloads.append(model_payload(e["graph"], e["key"], e["family"], None, variant=e["variant"],
                                      variant_label=e["variant_label"], group=e["group"], title=e["title"], labels=mp.LABELS))
        graphs[e["key"]] = e["graph"]
    for g, k, f, n in default_models():
        payloads.append(model_payload(g, k, f, n, group=EARLIER_GROUP))
        graphs[k] = g
    return payloads, graphs
