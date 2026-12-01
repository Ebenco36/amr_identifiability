"""Ananke's full-law check (Nabi, Bhattacharya & Shpitser 2020), run in Ananke's own environment.

Reads a JSON list of graphs from stdin, each {"vertices": [...], "di": [[a, b], ...], "bi": [...]}
in Ananke's naming (X_i for a partially observed variable, R_i for its indicator, any other name
for a fully observed one), and prints a JSON list of booleans: is the full law identified?

Ananke's pins clash with this project's Python, so adapters.ananke and tools/oracle/crosscheck.py run this file with

    uv run --no-project --python 3.11 --with ananke-causal --with "statsmodels>=0.14.4" \
        --with "scipy>=1.15" python -I src/amr_identifiability/adapters/ananke_full_law.py
"""

import json
import sys

from ananke.graphs import MissingADMG
from ananke.identification import MissingFullID


def main() -> None:
    graphs = json.load(sys.stdin)
    out = []
    for g in graphs:
        # MissingADMG adds X_i -> Xp_i <- R_i itself, but the proxies must be listed as vertices
        proxies = ["Xp_" + v[2:] for v in g["vertices"] if v.startswith("X_")]
        m = MissingADMG(g["vertices"] + proxies, di_edges=[tuple(e) for e in g["di"]], bi_edges=[tuple(e) for e in g["bi"]])
        out.append(bool(MissingFullID(m).id()))
    json.dump(out, sys.stdout)


if __name__ == "__main__":
    main()
