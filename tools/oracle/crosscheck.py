#!/usr/bin/env python3
"""Cross-check the recovery engine against Ananke's full-law criterion on random m-graphs.

The engine's own full-law check (MG.missing.fullLaw) must agree with Ananke's on every graph.
Full-law identification (Nabi, Bhattacharya & Shpitser 2020) implies that the joint P(V) is
recoverable, and a joint that is not recoverable means the full law is not identified either. So:

    Ananke True   =>  the engine must recover P(V)           (else: the engine is incomplete)
    engine False  =>  Ananke must say False                  (else: one of the two is wrong)

Ananke False with the engine True is expected: P(V) can be recoverable when the full law is not
(Mohan & Pearl 2021, Example 4b). Every formula the engine returns is also evaluated on random
discrete models and compared with the truth. Writes a JSON report; exits 1 on any violation.

    .venv/bin/python tools/oracle/crosscheck.py --graphs 200 --seed 1 --out reports/oracle/crosscheck.json

With --dosearch, each query (the joint and each partially observed variable) is also put to the
dosearch R package (Tikka, Hyttinen & Karvanen 2021): the engine proving non-recoverability where
dosearch finds a formula is a violation; dosearch finding one where the engine gives no verdict is
reported as a gap in the engine (both are sound; neither is complete).

Ananke runs in its own Python 3.11 environment through uv (see amr_identifiability/adapters/ananke_full_law.py).
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import subprocess
import sys
import time
from pathlib import Path

from amr_identifiability import MGraph
from amr_identifiability.estimand import evaluate
from amr_identifiability.simulate import RandomModel
from amr_identifiability.viz import run_node

HERE = Path(__file__).resolve().parent
UV = ["uv", "run", "--quiet", "--no-project", "--python", "3.11", "--with", "ananke-causal",
      "--with", "statsmodels>=0.14.4", "--with", "scipy>=1.15", "python", "-I", str(HERE.parents[1] / "src/amr_identifiability/adapters/ananke_full_law.py")]

# Textbook cases with known full-law verdicts (Nabi et al. 2020; Mohan & Pearl 2021).
KNOWN = {
    "MCAR": (["X1 -> X2"], True),
    "MAR": (["X1 -> R_X2", "X1 -> X2"], True),
    "self-censoring": (["X1 -> R_X1"], False),
    "colluder": (["X1 -> R_X2", "R_X1 -> R_X2"], False),
    "no self-censoring, crossed": (["X2 -> R_X1", "X1 -> R_X2"], True),
}


def random_graph(rng: random.Random, n_partial: tuple[int, int] = (2, 3), n_full: int = 1, p_bi: float = 0.05) -> list[str]:
    k = rng.randint(*n_partial)
    X = [f"X{i}" for i in range(1, k + 1)]
    O = [f"O{i}" for i in range(1, n_full + 1)] if rng.random() < 0.5 else []
    V = O + X
    R = [f"R_{x}" for x in X]
    lines = [f"{V[i]} -> {V[j]}" for i in range(len(V)) for j in range(i + 1, len(V)) if rng.random() < 0.4]
    for i, r in enumerate(R):
        lines += [f"{v} -> {r}" for v in V if rng.random() < 0.3]
        lines += [f"{R[j]} -> {r}" for j in range(i) if rng.random() < 0.3]
    lines += [f"{a} <-> {b}" for a, b in itertools.combinations(V + R, 2) if rng.random() < p_bi]
    return lines + V + R


def to_ananke(lines: list[str]) -> dict:
    """Our names to Ananke's: Xk -> X_k, R_Xk -> R_k; fully observed variables keep their names."""
    def name(n: str) -> str:
        if n.startswith("R_X"):
            return "R_" + n[3:]
        if n.startswith("X"):
            return "X_" + n[1:]
        return n
    vertices, di, bi = [], [], []
    for line in lines:
        for sep, out in ((" -> ", di), (" <-> ", bi)):
            if sep in line:
                a, b = line.split(sep)
                out.append([name(a), name(b)])
                break
        else:
            vertices.append(name(line))
    return {"vertices": vertices, "di": di, "bi": bi}


def domains_for(expr: dict, g: MGraph, levels: int) -> dict:
    """Sum domains from the columns each symbol is bound to (renamed symbols such as X1′ included)."""
    from amr_identifiability.prevalence import expression_columns

    out = {}
    for col, syms in expression_columns(expr).items():
        k = 2 if col in g.indicators else levels
        for sym in syms:
            out[sym] = range(k + 1) if sym.endswith("*") else range(k)
    return out


def mgraph(spec: dict) -> MGraph:
    return MGraph([tuple(e) for e in spec["edges"]], latent=[n["id"] for n in spec["nodes"] if n.get("latent")],
                  nodes=[n["id"] for n in spec["nodes"]])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--graphs", type=int, default=200)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--max-partial", type=int, default=3, help="partially observed variables per graph: 2 to this")
    ap.add_argument("--p-bi", type=float, default=0.05, help="chance of a bidirected edge between any two variables")
    ap.add_argument("--levels", type=int, default=2, help="values of each substantive variable in the random models")
    ap.add_argument("--models", type=int, default=2, help="random models per recovered formula")
    ap.add_argument("--time-limit", type=float, default=60.0, help="seconds per query")
    ap.add_argument("--out", type=Path, default=Path("reports/oracle/crosscheck.json"))
    ap.add_argument("--dosearch", action="store_true", help="also compare with the dosearch R package, per query")
    ap.add_argument("--dosearch-seconds", type=float, default=10.0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    cases = [(name, lines + ["X1", "X2", "R_X1", "R_X2"], expect) for name, (lines, expect) in KNOWN.items()]
    cases += [(f"random-{i}", random_graph(rng, (2, args.max_partial), p_bi=args.p_bi), None) for i in range(args.graphs)]
    texts = ["\n".join(c[1]) for c in cases]

    t0 = time.time()
    ananke = json.loads(subprocess.run(UV, input=json.dumps([to_ananke(c[1]) for c in cases]), capture_output=True,
                                       text=True, check=True).stdout)
    print(f"  Ananke: {time.time() - t0:.0f} s", file=sys.stderr, flush=True)
    specs = [p["spec"] for p in json.loads(run_node({"action": "parse", "texts": texts}))]
    graphs = [mgraph(s) for s in specs]
    def queries(g):
        qs = [{"target": sorted(g.fully_observed | g.partially_observed)}]
        if args.dosearch:
            qs += [{"target": [v]} for v in sorted(g.partially_observed)]
        return qs

    items = [{"text": t, "queries": queries(g)} for t, g in zip(texts, graphs)]
    ours = []
    for k in range(0, len(items), 25):   # small batches: one slow graph cannot hold up the rest
        t1 = time.time()
        ours += json.loads(run_node({"action": "recover", "items": items[k:k + 25], "timeLimitMs": args.time_limit * 1000}))
        if time.time() - t1 > 30:
            print(f"  graphs {k}-{k + 24}: {time.time() - t1:.0f} s", file=sys.stderr, flush=True)

    print(f"  engine: {time.time() - t0:.0f} s", file=sys.stderr, flush=True)
    rows, violations, wrong = [], [], []
    ds_table: dict[str, int] = {}
    ds_gaps, ds_errors = [], []
    if args.dosearch:
        from amr_identifiability.adapters import dosearch

        problems = [(g, q["target"], ()) for g, it in zip(graphs, items) for q in it["queries"]]
        ds = dosearch(problems, seconds=args.dosearch_seconds)
        if ds is None:
            sys.exit("dosearch is not available: install it in R (see amr_identifiability.adapters.dosearch)")
        print(f"  dosearch: {time.time() - t0:.0f} s", file=sys.stderr, flush=True)
        k = 0
        for (name, lines, _), res in zip(cases, ours):
            for r in res["results"]:
                d = ds[k]
                k += 1
                if "error" in d:
                    key = f"engine={r['recoverable']} dosearch=error"
                    ds_errors.append({"case": name, "target": r["target"], "error": d["error"]})
                else:
                    key = f"engine={r['recoverable']} dosearch={d['identifiable']}"
                    if r["recoverable"] is False and d["identifiable"]:
                        violations.append({"case": name, "graph": lines, "target": r["target"],
                                           "problem": "engine proves non-recoverability but dosearch finds a formula", "dosearch": d["formula"]})
                    if r["recoverable"] is None and d["identifiable"]:
                        ds_gaps.append({"case": name, "graph": lines, "target": r["target"], "dosearch": d["formula"]})
                ds_table[key] = ds_table.get(key, 0) + 1
    for (name, lines, expect), full, g, res in zip(cases, ananke, graphs, ours):
        r = res["results"][0]
        native = (res.get("fullLaw") or {}).get("identified")
        row = {"case": name, "graph": lines, "ananke_full_law": full, "native_full_law": native, "engine_joint": r["recoverable"],
               "method": r.get("method")}
        if native != full:
            violations.append({**row, "problem": f"native full-law check gives {native}, Ananke {full}",
                               "witnesses": (res.get("fullLaw") or {}).get("witnesses")})
        if expect is not None and full != expect:
            violations.append({**row, "problem": f"Ananke gives {full}, the literature {expect}"})
        if full and r["recoverable"] is not True:
            violations.append({**row, "problem": "full law identified but the engine does not recover P(V)"})
        if r["recoverable"] is False and full:
            violations.append({**row, "problem": "engine proves P(V) non-recoverable but Ananke identifies the full law"})
        if r["recoverable"] is True:
            t1 = time.time()
            T = r["target"]
            for seed in range(args.models):
                m = RandomModel(g, seed=seed, levels=args.levels)
                obs, truth = m.observed(), m.truth(T, [])
                dom = domains_for(r["expr"], g, args.levels)
                err = max(abs(evaluate(r["expr"], obs, dict(zip(T, v)), domains=dom) - p) for v, p in truth.items())
                if err > 1e-8:
                    wrong.append({**row, "error": err})
                    break
            if time.time() - t1 > 10:
                print(f"  {name}: checking the formula took {time.time() - t1:.0f} s ({r['method']})", file=sys.stderr, flush=True)
        rows.append(row)

    table: dict[str, int] = {}
    for row in rows:
        k = f"ananke={row['ananke_full_law']} engine={row['engine_joint']}"
        table[k] = table.get(k, 0) + 1
    methods: dict[str, int] = {}
    for row in rows:
        if row["ananke_full_law"] and row["engine_joint"]:
            methods[row["method"]] = methods.get(row["method"], 0) + 1
    report = {"graphs": len(rows), "seed": args.seed, "seconds": round(time.time() - t0, 1), "agreement": table,
              "methods_when_full_law_identified": methods, "dosearch_agreement": ds_table, "dosearch_only": ds_gaps, "dosearch_errors": ds_errors,
              "violations": violations, "wrong_formulas": wrong, "rows": rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    print(json.dumps({k: report[k] for k in ("graphs", "seconds", "agreement", "methods_when_full_law_identified", "dosearch_agreement")}, indent=1))
    if ds_gaps:
        print(f"dosearch finds a formula where the engine gives no verdict: {len(ds_gaps)} queries (see dosearch_only)")
    print(f"violations: {len(violations)}   wrong formulas: {len(wrong)}   report: {args.out}")
    sys.exit(1 if violations or wrong else 0)


if __name__ == "__main__":
    main()
