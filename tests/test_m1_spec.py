
"""Structural checks for the partial M1 specification."""

from pathlib import Path

import networkx as nx
import pytest
import yaml


MODEL = (
    Path(__file__).resolve().parents[1]
    / "research"
    / "graphs"
    / "m1.yaml"
)

# the specification is planned (dir.txt) but not written yet
pytestmark = pytest.mark.skipif(not MODEL.exists(), reason=f"{MODEL.relative_to(MODEL.parents[2])} not written yet")


def load():
    return yaml.safe_load(
        MODEL.read_text(encoding="utf-8")
    )


def test_scope():
    spec = load()

    assert spec["model_id"] == "M1"
    assert spec["graph_completeness"] == "partial"
    assert spec["identification_status"] == "not_established"

    assert spec["target"]["outcome"] == "Y_k"
    assert spec["target"]["eligibility"] == "E_k"


def test_nodes_and_edges():
    spec = load()

    ids = [
        node["id"]
        for node in spec["nodes"]
    ]

    assert len(ids) == len(set(ids))

    edges = [
        (edge["source"], edge["target"])
        for edge in spec["edges"]
    ]

    assert len(edges) == len(set(edges))

    assert all(
        src in ids and dst in ids
        for src, dst in edges
    )

    assert all(
        edge["rationale"] and edge["example"]
        for edge in spec["edges"]
    )

    assert all(
        edge["source"] in ids
        and edge["target"] in ids
        for edge in spec["excluded_direct_edges"]
    )


def test_observation_connections():
    spec = load()

    assert spec["missingness"]["observed_value"] == 0
    assert spec["missingness"]["missing_value"] == 1

    ids = {
        node["id"]
        for node in spec["nodes"]
    }

    edges = {
        (edge["source"], edge["target"])
        for edge in spec["edges"]
    }

    for mapping in spec["missingness"]["observation_mappings"]:
        v = mapping["underlying"]
        r = mapping["indicator"]
        proxy = mapping["recorded"]

        assert {v, r, proxy} <= ids
        assert (v, proxy) in edges
        assert (r, proxy) in edges


def test_acyclic_and_excluded_edges():
    spec = load()

    graph = nx.DiGraph()

    graph.add_nodes_from(
        node["id"]
        for node in spec["nodes"]
    )

    graph.add_edges_from(
        (edge["source"], edge["target"])
        for edge in spec["edges"]
    )

    assert nx.is_directed_acyclic_graph(graph)

    for edge in spec["excluded_direct_edges"]:
        assert not graph.has_edge(
            edge["source"],
            edge["target"]
        )


def test_assumptions_unverified():
    spec = load()

    assumptions = spec["assumptions_to_evaluate"]

    assert {
        item["id"]
        for item in assumptions
    } == {"M1.1", "M1.2"}

    assert all(
        item["statement"] and item["example"]
        for item in assumptions
    )

    assert all(
        item["status"] == "unverified"
        for item in assumptions
    )
