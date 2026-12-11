#!/usr/bin/env python3
"""Stage 6B.1: executable, auditable candidate m-DAGs.

No patient data are read. No identification or d-separation claim is made.
The AST observation convention is 1=available, 0=unavailable.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

ROLES = {
    "I": ("observed_context", "Institution"),
    "T": ("observed_context", "Culture calendar period"),
    "G": ("observed_proxy", "Recorded age group"),
    "W": ("observed_proxy", "Recorded care setting; unknown allowed"),
    "S": ("observed_context", "Specimen category; field provenance requires verification"),
    "B": ("latent_true", "Underlying demographic category"),
    "B_star": ("observed_proxy", "Recorded demographic category"),
    "R_B": ("observed_indicator", "Demographic recording available, 1=yes"),
    "D": ("latent_true", "Underlying deprivation"),
    "D_star": ("observed_proxy", "Recorded ADI"),
    "R_D": ("observed_indicator", "ADI available, 1=yes"),
    "C": ("latent_true", "Underlying comorbidity"),
    "C_rec": ("observed_proxy", "Documented comorbidity-history proxy"),
    "A_hist": ("latent_true", "Underlying prior antibiotic exposure"),
    "A_rec": ("observed_proxy", "Documented prior medication proxy"),
    "H": ("latent_true", "Underlying prior organism history"),
    "H_rec": ("observed_proxy", "Documented organism history proxy"),
    "N": ("latent_true", "Underlying nursing-facility history"),
    "N_rec": ("observed_proxy", "Documented nursing history proxy"),
    "P_C": ("latent_true", "Underlying prior procedures"),
    "P_C_rec": ("observed_proxy", "Documented prior-procedure proxy"),
    "P_R": ("latent_true", "Underlying historical resistance"),
    "P_R_rec": ("audit_only", "Recorded historical resistance; provenance unverified"),
    "U_Hist": ("latent_process", "Completeness of accessible historical records"),
    "U_B": ("latent_process", "Unobserved biological resistance determinants"),
    "U_W": ("latent_process", "Laboratory testing and panel-selection policy"),
    "U_L": ("latent_process", "Laboratory reporting and interpretation"),
    "U_E": ("latent_process", "Data transfer and extraction"),
    "Q_A": ("latent_process", "Upstream laboratory information available for downstream decisions"),
    "Y_A": ("latent_outcome", "Underlying resistance for upstream antibiotic A"),
    "Y_K": ("latent_outcome", "Underlying resistance for downstream antibiotic K"),
    "R_A": ("observed_indicator", "Upstream strict S/R available, 1=yes"),
    "R_K": ("observed_indicator", "Downstream strict S/R available, 1=yes"),
    "Y_A_star": ("observed_outcome", "Upstream observed strict binary resistance; NA if R_A=0"),
    "Y_K_star": ("observed_outcome", "Downstream observed strict binary resistance; NA if R_K=0"),
    "E_A": ("design_indicator", "Upstream antibiotic eligible"),
    "E_K": ("design_indicator", "Downstream antibiotic eligible"),
    "U_C": ("latent_process", "Common unmeasured resistance and observation cause (M2/M3)"),
}

BASE_EDGES = [
    ("I", "U_W"), ("I", "U_L"), ("I", "U_E"),
    ("T", "U_W"), ("T", "U_L"), ("T", "U_E"),
    ("S", "U_W"), ("S", "U_L"), ("W", "U_W"), ("W", "U_L"),
    ("G", "C"), ("G", "W"), ("B", "C"), ("D", "W"),
    ("C", "W"), ("A_hist", "U_B"), ("H", "U_B"),
    ("N", "U_B"), ("T", "U_B"),
    ("C", "U_B"), ("C", "U_W"),
    ("A_hist", "U_W"), ("H", "U_W"), ("N", "U_W"),
    ("P_R", "U_W"), ("P_C", "U_W"),
    ("U_B", "Y_A"), ("U_B", "Y_K"),
    ("U_W", "R_A"), ("U_W", "R_K"),
    ("U_L", "R_A"), ("U_L", "R_K"),
    ("U_E", "R_A"), ("U_E", "R_K"),
    ("Y_A", "Q_A"), ("U_W", "Q_A"), ("Q_A", "R_K"),
    ("B", "B_star"), ("R_B", "B_star"),
    ("D", "D_star"), ("R_D", "D_star"),
    ("I", "R_B"), ("T", "R_B"),
    ("I", "R_D"), ("T", "R_D"), ("W", "R_D"), ("D", "R_D"),
    ("C", "C_rec"), ("U_Hist", "C_rec"),
    ("A_hist", "A_rec"), ("U_Hist", "A_rec"),
    ("H", "H_rec"), ("U_Hist", "H_rec"),
    ("N", "N_rec"), ("U_Hist", "N_rec"),
    ("P_C", "P_C_rec"), ("U_Hist", "P_C_rec"),
    ("P_R", "P_R_rec"), ("U_Hist", "P_R_rec"),
    ("Y_A", "Y_A_star"), ("R_A", "Y_A_star"),
    ("Y_K", "Y_K_star"), ("R_K", "Y_K_star"),
]
MODEL_ADDITIONS = {
    "M1": [],
    "M2": [("U_C", "U_B"), ("U_C", "U_W")],
    "M3": [("U_C", "U_B"), ("U_C", "U_W"), ("Y_K", "R_K")],
}
MANDATORY = {
    ("Y_A", "Y_A_star"), ("R_A", "Y_A_star"),
    ("Y_K", "Y_K_star"), ("R_K", "Y_K_star"),
    ("B", "B_star"), ("R_B", "B_star"),
    ("D", "D_star"), ("R_D", "D_star"),
}


def topo_sort(nodes: set[str], edges: set[tuple[str, str]]) -> list[str]:
    incoming = {n: 0 for n in nodes}
    children: dict[str, list[str]] = defaultdict(list)
    for u, v in edges:
        incoming[v] += 1
        children[u].append(v)
    ready = sorted(n for n in nodes if incoming[n] == 0)
    order = []
    while ready:
        node = ready.pop(0)
        order.append(node)
        for child in sorted(children[node]):
            incoming[child] -= 1
            if incoming[child] == 0:
                ready.append(child)
                ready.sort()
    if len(order) != len(nodes):
        raise ValueError("Cycle detected in graph")
    return order


def build_model(model: str) -> dict:
    if model not in MODEL_ADDITIONS:
        raise ValueError(f"Unknown model: {model}")
    active = set(ROLES) - ({"U_C"} if model == "M1" else set())
    edges = set(BASE_EDGES) | set(MODEL_ADDITIONS[model])
    if any(u not in active or v not in active or u == v for u, v in edges):
        raise ValueError(f"Invalid endpoint or self-edge in {model}")
    if not MANDATORY.issubset(edges):
        raise ValueError(f"Missing mandatory observation edges in {model}")
    if model in {"M1", "M2"} and ("Y_K", "R_K") in edges:
        raise ValueError("Only M3 may contain direct target-outcome selection")
    if model == "M3" and ("Y_K", "R_K") not in edges:
        raise ValueError("Missing M3 outcome-dependent edge")
    if ("R_A", "R_K") in edges or ("R_K", "R_A") in edges:
        raise ValueError("Arbitrary causal relation between observation indicators")
    order = topo_sort(active, edges)
    return {
        "model": model,
        "status": "candidate_graph_not_identification_proof",
        "observation_convention": "1=available, 0=unavailable",
        "node_count": len(active), "edge_count": len(edges),
        "nodes": [{"id": n, "role": ROLES[n][0], "definition": ROLES[n][1]} for n in sorted(active)],
        "edges": [{"source": u, "target": v} for u, v in sorted(edges)],
        "topological_order": order,
        "assumptions_not_verified": [
            "Source-level validation of S/R outcome assignments is outstanding",
            "A strict binary biological resistance state may not be defined for all I/conflict opportunities",
            "No reported-data availability establishes the chronology or internal lab signal Q_A",
            "Historical clinical proxies can be mismeasured even when nonmissing",
            "Specimen and history temporal provenance require independent validation",
            "DAG arrows are scientific hypotheses, not established empirical mechanisms",
        ],
    }


def export_dot(graph: dict) -> str:
    colours = {
        "observed_context": "#DCEAFE", "observed_proxy": "#DCEAFE",
        "observed_indicator": "#FDE68A", "observed_outcome": "#FDE68A",
        "latent_true": "#E9D5FF", "latent_process": "#E9D5FF",
        "latent_outcome": "#E9D5FF", "design_indicator": "#D1FAE5",
        "audit_only": "#FECACA",
    }
    parts = ["digraph G {", "  rankdir=LR;", "  graph [fontname=Helvetica];", "  node [shape=box, style=filled, fontname=Helvetica];"]
    for node in graph["nodes"]:
        n = node["id"]
        color = colours[node["role"]]
        parts.append(f'  "{n}" [fillcolor="{color}"];')
    for edge in graph["edges"]:
        parts.append(f'  "{edge["source"]}" -> "{edge["target"]}";')
    parts.append("}")
    return "\n".join(parts) + "\n"


def write_outputs(folder: Path) -> None:
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f"Refusing nonempty output directory: {folder}")
    folder.mkdir(parents=True, exist_ok=True)
    manifest = {"stage": "6B.1", "convention": "1=available", "models": {}}
    for model in MODEL_ADDITIONS:
        graph = build_model(model)
        js = folder / f"{model.lower()}_mdag.json"
        dot = folder / f"{model.lower()}_mdag.dot"
        ed = folder / f"{model.lower()}_edges.csv"
        js.write_text(json.dumps(graph, indent=2) + "\n", encoding="utf-8")
        dot.write_text(export_dot(graph), encoding="utf-8")
        with ed.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["source", "target"])
            writer.writerows((x["source"], x["target"]) for x in graph["edges"])
        manifest["models"][model] = {
            "node_count": graph["node_count"], "edge_count": graph["edge_count"],
            "json_sha256": hashlib.sha256(js.read_bytes()).hexdigest(),
        }
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("STAGE 6B.1 STRUCTURAL GATES: PASSED")
    for model, item in manifest["models"].items():
        print(f"{model}: {item['node_count']} nodes, {item['edge_count']} edges")
    print("OUTPUT:", folder)


def self_test() -> None:
    graphs = {name: build_model(name) for name in MODEL_ADDITIONS}
    for g in graphs.values():
        assert len(g["topological_order"]) == g["node_count"]
        assert {"R_A", "R_K", "Y_A_star", "Y_K_star"}.issubset(x["id"] for x in g["nodes"])
        assert not any(x["id"] == "T_obs" for x in g["nodes"])
    m1 = {(x["source"], x["target"]) for x in graphs["M1"]["edges"]}
    m2 = {(x["source"], x["target"]) for x in graphs["M2"]["edges"]}
    m3 = {(x["source"], x["target"]) for x in graphs["M3"]["edges"]}
    assert m2 - m1 == set(MODEL_ADDITIONS["M2"])
    assert m3 - m2 == {("Y_K", "R_K")}
    for g in graphs.values():
        assert "digraph G" in export_dot(g)
    try:
        topo_sort({"a", "b"}, {("a", "b"), ("b", "a")})
    except ValueError:
        pass
    else:
        raise AssertionError("Cycle should have been rejected")
    print("STAGE 6B.1 SELF-TESTS: PASSED")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("reports/audit/step06b1_v1"))
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        write_outputs(args.out)


if __name__ == "__main__":
    main()
