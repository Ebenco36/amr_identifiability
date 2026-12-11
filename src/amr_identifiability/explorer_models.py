"""The AMR models in the explorer: the meropenem family M_base ... M4 (as drawn, as the analysis
graph and per hospital), then the earlier M1-M3 (4 and 1 upstream antibiotics), with node
descriptions. Registered with mgraph_explorer.plugins when amr_identifiability is imported."""

from __future__ import annotations

import re
from typing import Iterable

from mgraph_explorer.graph.mgraph import MGraph
from mgraph_explorer.viz.payload import model_payload

from amr_identifiability.models import MODEL_NAMES, NODE_DESCRIPTIONS, build_model

EARLIER_GROUP = "Earlier AMR models (Oct 2026)"


def describe(node: str) -> str:
    """A readable description of an AMR node, including the numbered upstream antibiotics."""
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


def default_models(upstream: Iterable[int] = (4, 1)) -> list[tuple[MGraph, str, str, int]]:
    """M1, M2 and M3 for each upstream count, as (graph, key, family, upstream)."""
    return [(build_model(name, n), f"{name}-{n}", name, n) for n in upstream for name in MODEL_NAMES]


def builtin_payloads() -> tuple[list[dict], dict[str, MGraph]]:
    """The explorer's built-in list for the AMR application."""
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
