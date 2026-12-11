#!/usr/bin/env python3
"""Fill docs/m_graph_design_template.md from amr/graphs.py and the engine: node table, edge
tables, identification variants and testable implications -> docs/m_graph_design.md."""

import json
import sys
import time
from pathlib import Path

from mgraph_explorer.identification.engine import recover
from amr_identifiability.amr.graphs import ALL, NODES, build, edges

ROOT = Path(__file__).resolve().parents[1]
Z = ["I", "T", "S", "W", "K", "A_rec", "C_rec", "H_rec", "N_rec", "PR_rec"]


def node_table():
    rows = ["| Node | Role | Meaning |", "|---|---|---|"]
    role = {"observed": "fully observed", "partial": "partially observed (R_X, X_star)", "latent": "latent"}
    for n, (r, d) in NODES.items():
        rows.append(f"| `{n}` | {role[r]} | {d} |")
    rows.append("| `Yj` (or `Yj1`…`Yj4`) | partially observed (R_X, X_star) | Resistance to the upstream antibiotic(s): ampicillin, ceftriaxone, ciprofloxacin, TMP-SMX |")
    return "\n".join(rows)


def edge_tables():
    es = edges(1)
    blocks = {}
    for e in es:
        blocks.setdefault(e.block, []).append(e)
    out = []
    for block, items in blocks.items():
        out.append(f"#### {block[0].upper() + block[1:]}\n")
        out.append("| Arrow | Mechanism | Example | Evidence | Models |")
        out.append("|---|---|---|---|---|")
        for e in items:
            models = "all" if set(e.models) == set(ALL) else ", ".join(e.models)
            out.append(f"| {e.a} → {e.b} | {e.mechanism} | {e.example} | {e.evidence} | {models} |")
        out.append("")
    out.append("Deterministic observation arrows, in every model: X → X_star ← R_X for B, D and each Y. With four upstream drugs, "
               "each Yj_i has its own triplet and the arrows above, and the ARMD within-upstream cascades Y_ampicillin, "
               "Y_ciprofloxacin, Y_TMP-SMX → R_ceftriaxone and Y_ciprofloxacin → R_TMP-SMX are added.")
    return "\n".join(out)


def variant_table():
    m1 = build("M1", 1)
    variants = [
        ("M1", m1), ("M2", build("M2", 1)), ("M3", build("M3", 1)), ("M1Q", build("M1Q", 1)),
        ("M1, record depth K not constructed", m1.with_changes(latent=["K"])),
        ("M1, prior resistance PR_rec not usable (ECUH and UTSW today)", m1.with_changes(latent=["PR_rec"])),
        ("M1, nursing-facility record N_rec dropped", m1.with_changes(latent=["N_rec"])),
        ("M1, comorbidity record C_rec dropped", m1.with_changes(latent=["C_rec"])),
        ("M1, care setting W not available", m1.with_changes(latent=["W"])),
        ("M1 + U_Sev → U_W (severity drives testing directly)", m1.with_changes(add=[("U_Sev", "U_W")])),
        ("M1 + C → U_W (true comorbidity drives testing, as in the draft)", m1.with_changes(add=[("C", "U_W")])),
        ("M1 + U_Out → U_W (outside care known to the clinician, not in ARMD)", m1.with_changes(add=[("U_Out", "U_W")])),
    ]
    rows = ["| Graph | M1.2 by d-separation (given Z, Yj) | Engine verdict for P(Yk \\| I) |", "|---|---|---|"]
    res = []
    for label, g in variants:
        z = {v for v in Z if v in g.nodes and v not in g.latent}
        m12 = g.is_d_separated({"Yk"}, {"R_Yj", "R_Yk"}, z | {"Yj"})
        t = time.time()
        r = recover(g, ["Yk"], ["I"], time_limit=60)
        verdict = {True: f"recoverable ({r['method']})", False: f"**not recoverable** ({r['method']}: {r['reason'].split(', so ')[0]})",
                   None: "no verdict (search stopped)" if r.get("timedOut") else "no verdict"}[r["recoverable"]]
        rows.append(f"| {label} | {'holds' if m12 else 'fails'} | {verdict} |")
        res.append({"variant": label, "m12": m12, "recoverable": r["recoverable"], "method": r.get("method"),
                    "reason": r.get("reason"), "seconds": round(time.time() - t)})
        print(rows[-1], file=sys.stderr, flush=True)
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports/m_graph_identification.json").write_text(json.dumps(res, indent=1))
    return "\n".join(rows)


def implications():
    ti = build("M1", 1).testable_implications()
    return f"The graph implies {len(ti)} testable independences (one per non-adjacent pair, in testable form):\n\n" + \
        "\n".join(f"- `{t}`" for t in ti)


def main():
    tpl = (ROOT / "docs/m_graph_design_template.md").read_text()
    doc = (tpl.replace("{NODE_TABLE}", node_table()).replace("{EDGE_TABLES}", edge_tables())
              .replace("{VARIANT_TABLE}", variant_table()).replace("{IMPLICATIONS}", implications()))
    (ROOT / "docs/m_graph_design.md").write_text(doc)
    print("wrote docs/m_graph_design.md")


if __name__ == "__main__":
    main()
