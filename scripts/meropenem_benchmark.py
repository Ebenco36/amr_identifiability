"""Benchmark of the meropenem model family (decision 3 in docs/meropenem_decisions.md).

Each tool answers its own question, and the columns keep them apart. Ananke decides the FULL LAW and
is never a verdict on meropenem prevalence. dosearch decides the target, but only "identified" is a
verdict: size_limit, timeout and search_exhausted are unresolved.

    .venv/bin/python scripts/meropenem_benchmark.py --out reports/meropenem_analysis/benchmark.csv
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from mgraph_explorer.adapters.ananke import ananke_full_law
from mgraph_explorer.adapters.dosearch import dosearch
from amr_identifiability.amr import meropenem as M
from mgraph_explorer.identification.engine import full_law, recover


def row(item, seconds):
    kind, site, model, graph = item
    target = recover(graph, [M.TARGET], time_limit=60)["recoverable"]
    result = (dosearch([(graph, [M.TARGET], ())], seconds=seconds, timeout=seconds + 120) or [{"outcome": "not_available"}])[0]
    return {"graphs": kind, "site": site, "model": model,
            "engine_target_P(YM)": {True: "recovered", False: "not recoverable"}.get(target, "unresolved"),
            "engine_full_law": full_law(graph)["identified"], "ananke_full_law_only": ananke_full_law(graph),
            "dosearch_target_outcome": result["outcome"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("reports/meropenem_analysis/benchmark.csv"))
    ap.add_argument("--seconds", type=float, default=120)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    items = [("full", s or "all", m, M.build(m, site=s)) for s in (None, *M.SITES) for m in M.MODELS]
    items += [("miniature", "N measured" if not u else "N unmeasured", m, M.miniature(m, n_unmeasured=u)) for u in (False, True) for m in M.MODELS]
    with ThreadPoolExecutor(args.workers) as pool:
        table = pd.DataFrame(pool.map(lambda it: row(it, args.seconds), items))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    print(table.groupby(["graphs", "dosearch_target_outcome"]).size().to_string())
    print("engine and Ananke agree on the full law:", int((table["engine_full_law"] == table["ananke_full_law_only"]).sum()), "of", len(table))


if __name__ == "__main__":
    main()
