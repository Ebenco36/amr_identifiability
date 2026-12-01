"""End-to-end example for docs/USER_GUIDE.md, on simulated data with a known answer.

    .venv/bin/python docs/examples/quickstart.py

A downstream result Yk (think meropenem) is released more often after upstream resistance Yj
(think ceftriaxone), and both tests depend on specimen S and care setting W. Shared biology U_B
links the two resistances. Every number the script prints can be checked against `truth`.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from amr_identifiability.bounds import BoundedOdds, MonotoneSelection
from amr_identifiability.design import Strategy, cheapest
from amr_identifiability.model import MissingDataModel

OUT = Path(__file__).resolve().parent / "output"
OUT.mkdir(exist_ok=True)

# ---------------------------------------------------------------- 1. data: one row per unit, NaN = missing
rng = np.random.default_rng(2026)
n = 40000
expit = lambda v: 1 / (1 + np.exp(-v))  # noqa: E731
S = rng.choice(["urine", "blood"], n, p=[0.75, 0.25])
W = np.where(rng.random(n) < np.where(S == "blood", 0.8, 0.4), "inpatient", "outpatient")
U_B = rng.random(n) < 0.15 + 0.10 * (W == "inpatient")                     # resistant lineage
Yj = (rng.random(n) < np.where(U_B, 0.7, 0.05)).astype(float)
Yk = (rng.random(n) < np.where(U_B, 0.35, 0.02)).astype(float)
R_Yj = rng.random(n) < expit(-1.5 + 0.8 * (S == "blood"))                  # 1 = missing
R_Yk = rng.random(n) < expit(0.8 - 2.5 * Yj - 0.7 * (W == "inpatient"))   # cascade: released after Yj = R
df = pd.DataFrame({"S": S, "W": W,
                   "Yj": np.where(R_Yj, np.nan, Yj), "Yk": np.where(R_Yk, np.nan, Yk)})
truth = Yk.mean()

# ---------------------------------------------------------------- 2. the m-graph (DAGitty text)
GRAPH = """dag {
  U_B [latent]
  S -> W
  W -> U_B
  U_B -> Yj
  U_B -> Yk
  S -> R_Yj
  S -> R_Yk
  W -> R_Yk
  Yj -> R_Yk
}"""

m = MissingDataModel(df, GRAPH, target="Yk")
print("specification problems:", m.problems)

# ---------------------------------------------------------------- 3. draw it with the explorer's renderer
m.draw(OUT / "quickstart_graph.svg")              # also .pdf or .html (the interactive explorer)

# ---------------------------------------------------------------- 4. identify
ident = m.identify()
print(ident)
print("full law identified:", ident.full_law, "| witnesses:", [w["text"] for w in ident.full_law_witnesses])

# ---------------------------------------------------------------- 5. test what the graph implies
for t in m.test(permutations=199):
    print(f"  test {t.statement}: n = {t.n}, p = {t.p:.3f}, rejected (Holm) = {t.rejected}")

# ---------------------------------------------------------------- 6. estimate
est = m.estimate("plugin", bootstrap=200)
print(est)
print(m.estimate("logistic"))
print(f"truth {truth:.4f}; complete cases {df['Yk'].mean():.4f}")

# ---------------------------------------------------------------- 7. bounds and sensitivity (no graph needed)
print("worst case:", m.bound())
print("monotone selection:", m.bound(assumptions=[MonotoneSelection("missing_lower", within=("S", "W"))]))
print("bounded odds, gamma 2:", m.bound(assumptions=[BoundedOdds(2.0, within=("S", "W"))]))
sens = m.sensitivity(gammas=(1, 1.5, 2, 4), within=("S", "W"), threshold=0.10)
for g, lo, hi in sens["rows"]:
    print(f"  gamma {g:>4}: [{lo:.4f}, {hi:.4f}]")
print("tipping gamma for 10%:", sens["tipping_gamma"])

# ---------------------------------------------------------------- 8. odds ratio between the two resistances
print("odds ratio:", {k: v for k, v in m.odds_ratio("Yj", "Yk").items() if k in ("status", "method", "odds_ratio")})

# ---------------------------------------------------------------- 9. measurement design
# suppose W were not recorded: what would make P(Yk) identified, at least cost?
m_noW = MissingDataModel(df.drop(columns=["W"]), GRAPH, target="Yk")
print("without W:", m_noW.identify().status.value)
opts = m_noW.design([Strategy("record care setting W", 1.0, measure=("W",)),
                     Strategy("make Yk routine (no cascade)", 5.0, remove=(("Yj", "R_Yk"), ("W", "R_Yk")))], max_size=2)
for o in opts:
    print(f"  cost {o.cost:>4}: {' + '.join(o.strategies) or 'status quo':45s} -> {o.recoverable} ({o.method})")
print("cheapest:", [o.strategies for o in cheapest(opts)])
plan = m.validation_plan(["S", "W"], budget=400)
print("validation plan:", plan.allocation, f"width {plan.width_before:.3f} -> {plan.width_after:.3f}, se {plan.se_after:.4f}")

# ---------------------------------------------------------------- 10. one report
(OUT / "quickstart_report.md").write_text(m.report())
print("wrote", OUT / "quickstart_report.md")
