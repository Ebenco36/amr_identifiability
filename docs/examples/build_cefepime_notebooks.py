"""Builds the cefepime teaching notebooks in docs/notebooks/cefepime/: twelve ways to recover the
prevalence of cefepime resistance, Q = P(B = 1), when cefepime results are missing, each worked
through the same nine-step workflow on data simulated from a known model, so every recovered
value can be checked against the truth.

    python docs/examples/build_cefepime_notebooks.py            # write and run every notebook
    python docs/examples/build_cefepime_notebooks.py --no-run   # write only
    python docs/examples/build_cefepime_notebooks.py 02 06      # only these

The scenarios (equations, the exact truth, the simulator) are in src/amr_identifiability/teaching.py
and are tested in tests/test_teaching.py. Needs Node.js (the identification engine) and nbclient.
"""

from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "notebooks" / "cefepime"

SETUP = r'''
import os, sys, tempfile, warnings
from pathlib import Path
for p in [Path.cwd(), *Path.cwd().parents]:          # use the repository's package
    if (p / "src" / "amr_identifiability").exists():
        sys.path.insert(0, str(p / "src")); ROOT = p
        break
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from IPython.display import SVG, Markdown, display

from amr_identifiability import teaching as T
from mgraph_explorer.io import as_mgraph
from mgraph_explorer.analysis.model import MissingDataModel

pd.set_option("display.width", 140); pd.set_option("display.max_colwidth", 90)
N = 200_000                                           # episodes simulated: large, so sampling noise is small
W = {}                                                # this notebook's answers to the nine workflow questions


def draw(graph_text):
    """Show an m-graph (proxies B* and the arrows into them are added by the tool)."""
    from mgraph_explorer.viz import Explorer
    path = os.path.join(tempfile.mkdtemp(), "g.svg")
    Explorer(as_mgraph(graph_text)).save(path, caption=False)
    display(SVG(path))


def pct(x):
    return f"{100 * x:.2f}%"
'''

WORKFLOW_MD = """
**The workflow.** Every notebook in this series answers the same nine questions, in this order:

| Step | Question | Output |
|---|---|---|
| 1. Graphical verification | Does the assumed graph imply the independence the method needs? | True or False (d-separation) |
| 2. Testability | Can that independence be examined with the observed data? | Testable or untestable restriction |
| 3. Statistical testing | Do the observations contradict the testable restrictions? | Statistic, p-value |
| 4. Recoverability | Is Q uniquely determined under the assumptions? | A recovery formula, or a proof that none exists |
| 5. Estimation | What is the numerical value? | Point estimate and interval, against the truth |
| 6. Non-recoverability | When the method's assumption fails, can two models fit the data and disagree? | A counterexample, or the bias |
| 7. Partial identification | What values remain possible without the assumptions? | An interval |
| 8. Sensitivity analysis | How much does the answer depend on what cannot be tested? | A curve |
| 9. Measurement design | What extra information would settle it? | A plan, and what it buys |
"""


class Notebook:
    def __init__(self, key: str, title: str):
        self.key, self.title, self.cells = key, title, []

    def md(self, s: str):
        self.cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))

    def code(self, s: str):
        self.cells.append(nbf.v4.new_code_cell(s.strip("\n")))

    def write(self) -> Path:
        nb = nbf.v4.new_notebook()
        nb["cells"] = self.cells
        nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                          "language_info": {"name": "python"}}
        OUT.mkdir(parents=True, exist_ok=True)
        path = OUT / f"{self.key}.ipynb"
        nbf.write(nb, path)
        return path


BOOKS: list[Notebook] = []


def notebook(key, title):
    nb = Notebook(key, title)
    BOOKS.append(nb)
    return nb


def opening(nb, number, problem, how, must, fails, source):
    nb.md(f"""
# {nb.title}

Approach {number} of 12 in the cefepime series. **Target:** Q = P(B = 1), the true prevalence of cefepime
resistance, when some cefepime results are missing (R_B = 1). Source: {source}.

| | |
|---|---|
| **What problem does it solve?** | {problem} |
| **How does it solve it?** | {how} |
| **What must be true?** | {must} |
| **When does it fail?** | {fails} |
""")
    nb.md(WORKFLOW_MD)
    nb.code(SETUP)


def scenario_cells(nb, key, extra=""):
    nb.md("## The scenario: a known model of the laboratory")
    nb.code(f'''
sc = T.SCENARIOS["{key}"]
G = sc.graph()
print(sc.story)
display(T.equations_table(sc))
draw(G)
''')
    nb.md("""
Each variable is drawn from a logistic equation of its parents (log-odds effects above). An indicator R_X = 1 means
X's result is missing. Because the equations are known, the true Q is computed exactly; the data are then simulated and
every value whose indicator is 1, and every unobserved variable, is hidden, as in a laboratory record.
""" + extra)
    nb.code('''
obs, full = T.simulate(sc, N, seed=1)
Q = T.exact(sc) if sc.target == "B" else None
missing = {v: pct(full["R_" + v].mean()) for v in sc.partially_observed}
print(f"{N:,} episodes; results missing: {missing}")
if Q is not None:
    print(f"true Q = P(B = 1) = {pct(Q)} (exact);  in this sample {pct(full['B'].mean())};  recorded results only: {pct(T.naive(obs))}")
obs.head()
''')


def standard(nb, *, dsep, strata, after_estimate="", fail_md, fail_code, bounds_extra="", design_md="", design_code=""):
    """Steps 1-9 for a notebook whose target is Q."""
    nb.md("## Step 1. Graphical verification: does the graph imply what the method needs?")
    nb.code(f'''
checks = T.dsep_table(G, {dsep!r})
display(checks)
W["Graphical verification"] = "; ".join(f"{{r.claim}}: {{r['implied by the graph']}}" for _, r in checks.iterrows())
''')
    nb.md("## Steps 2 and 3. Testability and statistical testing")
    nb.code('''
m = MissingDataModel(obs, graph=G, target="B")
tests = T.testability(m)
display(tests)
tested = tests[tests.testable]
W["Testability"] = (f"{int(tests.testable.sum())} testable, {int((~tests.testable).sum())} untestable: "
                    + "; ".join(tests.loc[~tests.testable, "claim"]))
W["Statistical testing"] = ("no testable claim" if tested.empty else
                            f"{int(tested.rejected.sum())} of {len(tested)} rejected (Holm); smallest p = {tested.p.min():.3g}")
''')
    nb.md("""
**Reading it.** A *testable* claim involves only values that are observed whenever the claim needs them, so a
stratified chi-square test can contradict it; none is rejected here, as the data come from this graph. The
*untestable* claims are the ones recovery rests on: they involve a value exactly when it is missing, so no amount of
these data can confirm or refute them (Mohan & Pearl 2014). That is why steps 7 to 9 exist.
""")
    nb.md("## Step 4. Recoverability: is Q determined by the observed data?")
    nb.code('''
ident = m.identify()
print(f"{ident.status.value}  by  {ident.method}")
print("formula:", ident.formula)
W["Recoverability"] = f"{ident.status.value} by {ident.method}: {ident.formula}"
''')
    nb.md("""
**Every criterion on its own.** The engine stops at the first criterion that succeeds; the panel below runs each one
separately (Corollary 2, Theorems 1 to 3, R-factorisation, criss-cross, intervention, do-calculus with proxies, no
self-censoring, fixing, fixing schedules, shadow variables) and says what holds, what fails and why.
""")
    nb.code('''
from mgraph_explorer.analysis.workflow import theorem_panel
theorem_panel(G, "B", time_limit=30)
''')
    nb.md("## Step 5. Estimation, against the truth")
    nb.code('''
est = m.estimate(bootstrap=200, seed=1)
q_hat, (lo, hi) = est.distribution[1.0], est.intervals[1.0]
display(pd.DataFrame([{"truth Q": pct(Q), "recorded only": pct(T.naive(obs)), "recovered": pct(q_hat),
                       "95% interval": f"{pct(lo)} to {pct(hi)}", "truth inside": lo <= Q <= hi}]))
W["Estimation"] = f"{pct(q_hat)} ({pct(lo)} to {pct(hi)}); truth {pct(Q)}; recorded only {pct(T.naive(obs))}"
''' + after_estimate)
    nb.md("## Step 6. When it fails\n\n" + fail_md)
    nb.code(fail_code)
    nb.md("""
## Step 7. Partial identification: what is possible without the graph's assumptions?

The worst-case (Manski) bounds set every missing result to susceptible, then to resistant. They need no assumption
about why results are missing, so they hold here and in the failing case alike.
""")
    nb.code('''
b = m.bound()
print(f"Q lies between {pct(b.lower)} and {pct(b.upper)} (width {pct(b.upper - b.lower)}); truth {pct(Q)} inside: {b.lower <= Q <= b.upper}")
W["Partial identification"] = f"{pct(b.lower)} to {pct(b.upper)} (worst case)"
''' + bounds_extra)
    nb.md("""
## Step 8. Sensitivity analysis: what if the missing results differ from what the method assumes?

The recovery formula implies a resistant share among the *missing* results. Let the true odds of resistance among them
be up to Γ times higher or lower than that. Γ = 1 reproduces the estimate; the interval widens with Γ. The tipping
point printed below is the smallest Γ at which the recorded-only answer would be as plausible as the method's.
""")
    nb.code('''
curve = T.tilt_curve(obs, q_hat, gammas=(1, 1.25, 1.5, 2, 3, 5, 10))
display(curve.assign(lower=curve.lower.map(pct), upper=curve.upper.map(pct)))
tip = next((r["Γ"] for _, r in curve.iterrows() if r.lower <= T.naive(obs) <= r.upper), None)
print("smallest Γ that makes the recorded-only answer plausible:", tip)
W["Sensitivity analysis"] = (f"Γ = 2: {pct(curve.iloc[3].lower)} to {pct(curve.iloc[3].upper)}; "
                             f"the recorded-only answer needs Γ ≥ {tip}")
''')
    nb.md("## Step 9. Measurement design: what would settle it?\n\n" + (design_md or f"""
Re-test a random sample of the isolates whose cefepime result is missing (double sampling), stratified by
{', '.join(strata) or 'nothing'}. In a stratum with a re-tested sample, the missing results are no longer unknown: the
estimate needs no assumption there. The plan spends a budget of re-tests where they remove the most width.
"""))
    nb.code(design_code or f'''
plan = m.validation_plan({list(strata)!r}, budget=1500)
print("re-tests per stratum:", plan.allocation)
print(f"worst-case width: {{pct(plan.width_before)}} before, {{pct(plan.width_after)}} after (plus sampling error {{pct(plan.se_after)}})")
draws = [T.validation_estimate(obs, full, "B", {list(strata)!r}, plan.allocation, seed=k) for k in range(30)]
print(f"double sampling, 30 independent re-test samples: {{pct(np.mean(draws))}} ± {{pct(np.std(draws))}} (sd); truth {{pct(Q)}}")
print("no assumption about why results were missing: only that the re-tested isolates are a random sample of the missing ones")
W["Measurement design"] = (f"re-test {{sum(plan.allocation.values())}} missing isolates: {{pct(np.mean(draws))}} ± {{pct(np.std(draws))}}, "
                           "without assumptions")
''')
    nb.md("## The workflow, answered")
    nb.code("T.workflow_table(W)")


# ======================================================================== 00 overview
nb = notebook("00_overview", "00 · Recovering cefepime resistance: the series, the variables and the workflow")
nb.md("""
# 00 · Recovering cefepime resistance: the series, the variables and the workflow

Cefepime is not tested on every isolate. When it is tested only for some, the recorded results are not a random
sample, and their resistant share is not the prevalence. This series shows twelve ways to recover the true prevalence
Q = P(B = 1), when each works, and what to do when none does.

## The variables

| Symbol | Meaning |
|---|---|
| A | True ceftriaxone resistance |
| B | True cefepime resistance |
| C | True meropenem resistance |
| R_B | Whether the cefepime result is missing: R_B = 0 observed, R_B = 1 missing |
| B* | The recorded cefepime result: B when R_B = 0, missing otherwise |
| Q = P(B = 1) | The true population prevalence of cefepime resistance: the target |
| U | An unobserved factor affecting the data-generating process |

R_A and R_C mark missing ceftriaxone and meropenem results where those are partly recorded too; one notebook (09)
needs a fourth drug, D.

## Why simulated data

Every dataset, public or clinical, records B only where it was tested. To check that a method recovers Q, Q must be
known, so each notebook simulates its data from a known model (src/amr_identifiability/teaching.py): logistic
equations with fixed coefficients, from which Q is computed exactly. 200,000 episodes keep sampling noise small, so
the difference between a method and the truth shows the method, not chance. The biology is shared: ceftriaxone
resistance (often an ESBL) makes cefepime resistance far more likely, and meropenem resistance is rare.
""")
nb.md(WORKFLOW_MD)
nb.md("""
## The twelve approaches

| # | Approach | What problem does it solve? | How does it solve it? | What must be true? | When does it fail? |
|---|---|---|---|---|---|
| 01 | Direct recovery | Some results are missing, but the observed ones are representative. | Prevalence among the observed results. | Resistance is independent of its own missingness. | Resistant and susceptible isolates are tested at different rates. |
| 02 | Conditional recovery | Recorded results are not representative overall but are within groups. | Resistance within groups, combined with the population's group sizes. | Resistance and missingness are independent given suitable observed variables. | No suitable conditioning set exists, or it cannot be recovered. |
| 03 | Sequential factorisation (Theorem 1) | Several variables are missing; ordinary adjustment is hard. | Break the distribution into factors and recover them in a suitable order. | Every factor is recoverable in the chosen order. | Every order meets an unrecoverable factor. |
| 04 | R-factorisation (Theorem 2) | The substantive factors cannot be recovered directly. | Recover the probability that results are jointly observed and divide the observed joint by it. | The missingness factors are recoverable. | A required observation probability is not identified, or positivity fails. |
| 05 | Intervention and Verma constraints | Ordinary conditioning cannot produce the needed independence. | Remove a selected missingness mechanism and use independence in the transformed distribution. | The transformation is identified and creates the independence. | The dependence survives the transformation. |
| 06 | Matrix inversion (Example 8) | A variable drives its own missingness. | Use an informative auxiliary variable and solve the probability equations. | A valid auxiliary (shadow) variable with full rank. | The auxiliary is uninformative or invalid. |
| 07 | Causal-effect recovery (Example 9) | The target is a causal effect. | Identify the effect, then recover the probabilities in its formula. | The effect is identified and its formula recoverable. | Confounding cannot be resolved. |
| 08 | Direct causal-query recovery (Example 10) | The effect's usual formula has unrecoverable factors. | Use do-calculus and missingness independences for another observable expression. | The graph supports it. | No alternative expression exists. |
| 09 | Complex graphical recovery (Appendix A.2) | Several interlocking mechanisms defeat each single method. | Combine factorisation, interventions and marginalisation. | Every component is expressible from observed data. | One essential component remains unidentified. |
| 10 | Partial identification | The data and assumptions do not determine Q. | The smallest and largest Q compatible with the data and assumptions. | A well-defined set of compatible distributions. | The bounds may be too wide to be useful. |
| 11 | Sensitivity analysis | Key assumptions are untestable. | How Q changes over plausible departures. | Meaningful parameters and ranges. | Arbitrary ranges. |
| 12 | Measurement-based identification | The existing data cannot recover Q. | Collect the information that resolves the unidentified part. | A defensible sampling design. | New measurements miss the problem or add selection. |
""")
nb.md("## Every scenario at a glance: the truth, the recorded-only answer, and the engine's verdict")
nb.code(SETUP)
nb.code('''
from mgraph_explorer.identification import engine
rows = []
for key, sc in T.SCENARIOS.items():
    obs, full = T.simulate(sc, 50_000, seed=1)
    if sc.target != "B":
        continue
    r = engine.recover(sc.graph(), ["B"], time_limit=60)
    rows.append({"scenario": key, "story": sc.name, "true Q": pct(T.exact(sc)), "recorded only": pct(T.naive(obs)),
                 "recoverable": r["recoverable"], "by": r.get("method")})
pd.DataFrame(rows)
''')
nb.md("""
**Reading it.** The recorded-only prevalence is close to the truth only when testing ignores the results (MCAR). In
every other scenario it is biased, often doubled, because cefepime is tested mostly where resistance is likely. The
engine's verdict says which formula, if any, removes the bias; the notebooks show each one at work, and where it stops.
""")


# ======================================================================== 01 direct
nb = notebook("01_direct_recovery", "01 · Direct recovery: when the recorded results are representative")
opening(nb, 1, "Some resistance results are missing, but the observed results are representative.",
        "Calculate the prevalence using the observed results: P(B* = 1 | R_B = 0).",
        "Resistance is independent of its own missingness: B ⊥⊥ R_B.",
        "Resistant and susceptible isolates have different observation probabilities.",
        "Mohan, Pearl & Tian 2013, Corollary 2 (complete cases)")
scenario_cells(nb, "mcar", "Here cefepime is tested on a random share of isolates: R_B has no parents (MCAR).")
standard(nb, dsep=[("B", "R_B", [], "the recorded share equals Q")], strata=[],
         fail_md="""
Make testing depend on ceftriaxone (a cascade rule: cefepime mostly when ceftriaxone is resistant). Resistant isolates are
then tested more often, B ⊥⊥ R_B no longer holds, and the recorded share is biased. Q is still recoverable, by
conditioning on A: that is notebook 02.
""", fail_code='''
bad = T.SCENARIOS["mar_a"]
obs_b, full_b = T.simulate(bad, N, seed=1)
print(T.dsep_table(bad.graph(), [("B", "R_B", [], "direct recovery needs it")]).to_string(index=False))
print(f"truth {pct(T.exact(bad))}; direct (recorded only) {pct(T.naive(obs_b))}: biased by {pct(T.naive(obs_b) - T.exact(bad))}")
W["Non-recoverability"] = f"direct recovery fails when testing follows A: {pct(T.naive(obs_b))} against {pct(T.exact(bad))}"
''')


# ======================================================================== 02 conditional
nb = notebook("02_conditional_recovery", "02 · Conditional recovery: representative within groups")
opening(nb, 2, "Recorded results are not representative overall but are representative within particular groups.",
        "Calculate resistance within groups of A and combine with the population's group sizes: Σ_a P(B* | a, R_B = 0) P(a).",
        "Resistance and missingness become independent given suitable observed variables: B ⊥⊥ R_B | A.",
        "No suitable conditioning set exists, or the necessary variables cannot be recovered.",
        "Mohan, Pearl & Tian 2013; Mohan & Pearl 2021, Theorem 1")
scenario_cells(nb, "mar_a", "Cefepime is tested mostly when ceftriaxone is resistant: R_B depends on A only (MAR).")
standard(nb, dsep=[("B", "R_B", [], "direct recovery"), ("B", "R_B", ["A"], "conditional recovery")], strata=["A"],
         after_estimate='''
by_a = obs.groupby("A")["B"].agg(["mean", "count"])
by_a["P(A)"] = obs["A"].value_counts(normalize=True)
by_a.columns = ["P(B* = 1 | A, R_B = 0)", "recorded results", "P(A)"]
display(by_a)
print("Σ_a P(B* = 1 | a, R_B = 0) P(a) =", pct(float((by_a.iloc[:, 0] * by_a["P(A)"]).sum())), "— the formula by hand")
''', fail_md="""
Add an unobserved factor U that raises both cefepime resistance and cefepime testing (and meropenem resistance). Now
B and R_B are linked through U, which no observed variable blocks: Theorem 3 says Q is not recoverable. The proof is
constructive: two models of this graph give exactly the same observed data and different Q.
""", fail_code='''
bad = T.SCENARIOS["u_confounded"]
obs_b, full_b = T.simulate(bad, N, seed=1)
mb = MissingDataModel(obs_b, graph=bad.graph(), target="B")
ib = mb.identify()
print(ib.status.value, "—", ib.reason)
w = mb.counterexample(seed=0)
print(f"counterexample found: {w.found}; observed laws differ by {w.observed_gap:.1e}; Q differs by {w.target_gap:.3f} "
      f"({pct(w.truth_a[(1,)])} against {pct(w.truth_b[(1,)])})")
print(f"conditional recovery used anyway: {pct(MissingDataModel(obs_b, graph=T.SCENARIOS['mar_a'].graph(), target='B').estimate().distribution[1.0])}"
      f" against the truth {pct(T.exact(bad))}")
W["Non-recoverability"] = f"with U, two models fit the data and differ in Q by {w.target_gap:.3f}; conditioning on A is biased"
''')


# ======================================================================== 03 sequential
nb = notebook("03_sequential_factorisation", "03 · Sequential factorisation (Theorem 1): several results missing")
opening(nb, 3, "Several variables are missing, making ordinary adjustment difficult.",
        "Break P(A, B, C) into factors and recover them in a suitable order: P(C) P(A | C, R_A = 0) P(B | A, C, R_A = 0, R_B = 0).",
        "Every factor admits a recoverable substitution in the chosen order.",
        "Every admissible order meets an unrecoverable factor.",
        "Mohan & Pearl 2021, Theorem 1; Mohan, Pearl & Tian 2013")
scenario_cells(nb, "sequential", "Ceftriaxone is now partly missing too (R_A, driven by meropenem resistance), and cefepime is "
               "tested when ceftriaxone is resistant and rarely when ceftriaxone was not reported.")
standard(nb, dsep=[("B", "R_B", ["A"], "conditional recovery alone"), ("B", ["R_A", "R_B"], ["A", "C"], "factor P(B | A, C)"),
                   ("A", "R_A", ["C"], "factor P(A | C)")], strata=["C"],
         after_estimate='''
from mgraph_explorer.identification.recovery import find_recovery
for rec in find_recovery(as_mgraph(G), "B", limit=1):
    print(rec.report())
''', fail_md="""
Let each result's reporting depend on the other drug's result: ceftriaxone is suppressed more often when cefepime is
resistant (B → R_A) while cefepime is tested when ceftriaxone is resistant (A → R_B). Every order now needs a factor
conditioned on a value that is missing exactly when it matters, and Theorem 1 finds none. Q is still recoverable, by
R-factorisation: that is notebook 04.
""", fail_code='''
from mgraph_explorer.identification.recovery import find_recovery
bad = T.SCENARIOS["rfact"]
found = list(find_recovery(as_mgraph(bad.graph()), "B", limit=1))
print("Theorem 1 orders that work:", len(found))
from mgraph_explorer.identification import engine
r = engine.recover(bad.graph(), ["B"], time_limit=60)
print("the engine instead:", r["recoverable"], r.get("method"))
W["Non-recoverability"] = "when each result's reporting depends on the other's result, no Theorem 1 order exists (R-factorisation still works)"
''')


# ======================================================================== 04 R-factorisation
nb = notebook("04_r_factorisation", "04 · R-factorisation (Theorem 2): divide by the probability of being observed")
opening(nb, 4, "The substantive factors cannot be recovered directly, but the observation mechanisms may be.",
        "Recover the probability that the results are jointly observed, P(R_A = 0, R_B = 0 | A, B, C), and divide the observed joint by it.",
        "Graphical restrictions allow each missingness factor to be recovered.",
        "A required observation probability cannot be identified, or positivity fails.",
        "Mohan & Pearl 2021, Theorem 2")
scenario_cells(nb, "rfact", "Each result's reporting depends on the other drug's result: B → R_A and A → R_B.")
standard(nb, dsep=[("A", "R_B", [], "R_B depends on A"), ("R_A", "B", ["A"], "R_A depends on B"),
                   ("B", "R_A", ["A", "R_B"], "needed by a Theorem 1 order (fails)"), ("R_B", "B", ["A", "R_A"], "P(R_B | A) is recoverable")],
         strata=["C"], fail_md="""
Add one more arrow: cefepime is tested more often when ceftriaxone was suppressed (R_A → R_B). Now
B → R_A → R_B ← A with A and B adjacent: a criss-cross. The observation probabilities can no longer be recovered,
and the joint law P(A, B) is provably not recoverable. For Q alone the engine reports that it cannot decide: it never
claims a formula it cannot prove.
""", fail_code='''
from mgraph_explorer.identification import engine
bad = T.SCENARIOS["criss_cross"]
joint = engine.recover(bad.graph(), ["A", "B"], time_limit=60)
print("P(A, B):", joint["recoverable"], joint.get("method"), "—", (joint.get("reason") or "")[:160])
q_only = engine.recover(bad.graph(), ["B"], time_limit=60)
print("P(B):", q_only["recoverable"], "—", (q_only.get("reason") or "")[:160])
W["Non-recoverability"] = "with R_A → R_B added (a criss-cross), P(A, B) is not recoverable; the engine leaves P(B) undecided"
''')


# ======================================================================== 05 intervention + Verma
nb = notebook("05_intervention_and_verma", "05 · Recovery by intervention, and Verma constraints")
opening(nb, 5, "Ordinary conditioning cannot produce the independence needed for recovery.",
        "Transform the distribution by intervening on a missingness mechanism, then use the independence that holds in the transformed distribution.",
        "The transformation is identifiable and creates the required independence.",
        "The problematic dependence survives the transformation, or the transformed distribution is not identifiable.",
        "Mohan & Pearl 2021, Example 6 and Figure 5(a); Nabi & Bhattacharya 2023 (Verma constraints)")
scenario_cells(nb, "intervention", "This is Mohan & Pearl's Figure 5(a), relabelled: a chain of reporting decisions, and an "
               "unobserved workflow U behind both ceftriaxone and cefepime reporting.")
standard(nb, dsep=[("B", "R_B", [], "direct recovery"), ("B", "R_B", ["R_A", "R_C"], "conditioning on the other indicators (fails)"),
                   ("B", "R_B", ["R_C"], "in the graph after intervening on R_A", ["R_A"])], strata=[],
         after_estimate='''
print("""In the graph where R_A is set by intervention (its arrows in removed), B is independent of R_B given R_C,
so P(B) = P(B | do(R_A), R_C = 0, R_B = 0) averaged as the formula shows; the do() is identified from the observed data.""")
''', fail_md="""
If U also affects cefepime resistance itself (U → B), B and R_B share an unobserved cause that no intervention on the
indicators removes: Theorem 3 applies.

**Verma constraints.** Interventions also create *testable* restrictions that are not ordinary independences. In the
second scenario below, ceftriaxone and cefepime resistance are independent, but meropenem resistance drives whether
cefepime is reported, and cefepime reporting drives ceftriaxone reporting. Among recorded results A and B look
associated (conditioning on reporting opens a path), yet in the distribution where R_B is set by intervention they are
independent: a Verma constraint, tested by reweighting the recorded results.
""", fail_code='''
from mgraph_explorer.identification import engine
r = engine.recover(T.add_arrows(sc, [("U", "B")]), ["B"], time_limit=60)
print("with U → B:", r["recoverable"], r.get("method"))

from mgraph_explorer.testing.verma import verma_constraints, test_verma
vsc = T.SCENARIOS["verma"]
vobs, vfull = T.simulate(vsc, N, seed=3)
vg = as_mgraph(vsc.graph())
vm = MissingDataModel(vobs, graph=vsc.graph(), target="B")
vcs = verma_constraints(vg)
for vc in vcs:
    res = test_verma(vm.frame(), vg, vc)
    print(f"Verma constraint: {vc.statement} in do({', '.join(vc.intervene)} = 0): p = {res.p:.3f} (holds in these data)")
print("ordinary test among recorded results:", T.testability(vm)[["claim", "testable", "p"]].to_string(index=False))
W["Non-recoverability"] = "with U → B no intervention removes the dependence (Theorem 3); a Verma constraint is testable after intervening on R_B"
''')


# ======================================================================== 06 matrix inversion
nb = notebook("06_matrix_inversion", "06 · Matrix inversion (Example 8): when cefepime drives its own missingness")
opening(nb, 6, "A variable influences its own missingness, preventing ordinary graph-based recovery.",
        "Use another informative variable (a shadow) and solve a system of probability equations: P(A, R_B = 1) = Σ_b P(A, B = b, R_B = 0) × odds(R_B = 1 | b).",
        "A valid auxiliary variable: recorded for everyone, associated with B, independent of R_B given B; a full-rank recorded table.",
        "The auxiliary variable is uninformative, the independence is invalid, or the matrix is singular.",
        "Mohan & Pearl 2021, Example 8; d'Haultfoeuille 2010; Miao & Tchetgen Tchetgen 2016")
scenario_cells(nb, "self_masking", "Resistant cefepime results are released, susceptible ones often suppressed: B → R_B.")
nb.md("## Step 1. Graphical verification")
nb.code('''
checks = T.dsep_table(G, [("B", "R_B", ["A", "C"], "ordinary recovery (fails: B → R_B)"), ("A", "R_B", ["B"], "A is a shadow"),
                           ("C", "R_B", ["B"], "C is a shadow")])
display(checks)
W["Graphical verification"] = "B → R_B: no conditioning set; A and C are shadows (independent of R_B given B)"
''')
nb.md("## Steps 2 and 3. Testability and statistical testing")
nb.code('''
m = MissingDataModel(obs, graph=G, target="B")
tests = T.testability(m)
display(tests)
W["Testability"] = f"{int(tests.testable.sum())} testable, {int((~tests.testable).sum())} untestable"
W["Statistical testing"] = "no testable claim rejected" if not tests[tests.testable].rejected.any() else "rejections"
''')
nb.md("## Step 4. Recoverability: not in Mohan & Pearl's sense, but generically identified by the shadow")
nb.code('''
ident = m.identify()
print(ident.status.value, "—", ident.reason)
print("shadow route:", ident.generic["text"])
W["Recoverability"] = "not recoverable by any graphical formula (Theorem 3); generically identified by the shadow variables A, C"
''')
nb.code('''
from mgraph_explorer.analysis.workflow import theorem_panel
theorem_panel(G, "B", time_limit=30)          # every criterion on its own
''')
nb.md("""
## The matrix by hand

Within the recorded results, write Q_zb = P(A = z, B* = b, R_B = 0). For each value z of the shadow A,
P(A = z, R_B = 1) = Σ_b Q_zb · o_b, where o_b is the odds of a missing result at B = b. Two equations (z = 0, 1),
two unknowns (o_0, o_1): invert the 2 x 2 matrix Q. Then P(B = b) = Σ_z Q_zb (1 + o_b).
""")
nb.code('''
rec = obs["B"].notna()
Qm = np.array([[((obs.A == z) & rec & (obs.B == b)).mean() for b in (0, 1)] for z in (0, 1)])
s_ = np.array([((obs.A == z) & ~rec).mean() for z in (0, 1)])
odds = np.linalg.solve(Qm, s_)
q_matrix = float(Qm[:, 1].sum() * (1 + odds[1]))
print("recorded table Q (rows A = 0, 1; columns B = 0, 1):\\n", Qm.round(4))
print("missingness odds o_b:", odds.round(3), " smallest singular value:", round(float(np.linalg.svd(Qm)[1].min()), 4))
print(f"P(B = 1) by matrix inversion: {pct(q_matrix)}; truth {pct(Q)}; recorded only {pct(T.naive(obs))}")
''')
nb.md("## Step 5. Estimation with the tool (maximum likelihood, both shadows)")
nb.code('''
est = m.estimate(method="shadow", bootstrap=200, seed=1)
q_hat, (lo, hi) = est.distribution[1.0], est.intervals[1.0]
print(f"shadow estimate {pct(q_hat)} ({pct(lo)} to {pct(hi)}); truth {pct(Q)} inside: {lo <= Q <= hi}")
W["Estimation"] = f"{pct(q_hat)} ({pct(lo)} to {pct(hi)}); truth {pct(Q)}; recorded only {pct(T.naive(obs))}"
''')
nb.md("""
## Step 6. When it fails

If the shadow carries no information about B (ceftriaxone and cefepime resistance unrelated), the matrix is singular
and Q is not identified: two models then fit the data with different Q. If the shadow itself affects testing (A → R_B),
the exclusion is false and the estimate is biased.
""")
nb.code('''
flat = T.Scenario("uninformative shadow", "", {"A": (-1.1, {}), "B": (-1.6, {}), "R_B": (1.2, {"B": -2.4})})
fo, ff = T.simulate(flat, N, seed=1)
rec = fo["B"].notna()
Qf = np.array([[((fo.A == z) & rec & (fo.B == b)).mean() for b in (0, 1)] for z in (0, 1)])
print("uninformative A: smallest singular value of Q", round(float(np.linalg.svd(Qf)[1].min()), 5), "(rank-deficient: no solution)")
w = MissingDataModel(fo, graph=flat.graph(), target="B").counterexample(seed=0)
print(f"counterexample: {w.found}; Q differs by {w.target_gap:.3f} with the same observed law")
inval = T.SCENARIOS["self_masking"].with_equation("R_B", 1.2, {"B": -2.4, "A": -1.5}, name="invalid shadow")
io, _ = T.simulate(inval, N, seed=1)
q_bad = MissingDataModel(io, graph=T.SCENARIOS["self_masking"].graph(), target="B").estimate(method="shadow").distribution[1.0]
print(f"invalid shadow (A also drives testing): estimate {pct(q_bad)} against the truth {pct(T.exact(inval))}")
W["Non-recoverability"] = f"uninformative shadow: singular matrix, counterexample gap {w.target_gap:.3f}; invalid shadow biased"
''')
nb.md("## Step 7. Partial identification")
nb.code('''
b = m.bound()
print(f"worst case {pct(b.lower)} to {pct(b.upper)}: the shadow narrows this to a point, if its assumptions hold")
W["Partial identification"] = f"{pct(b.lower)} to {pct(b.upper)} without the shadow"
''')
nb.md("## Step 8. Sensitivity analysis")
nb.code('''
curve = T.tilt_curve(obs, q_hat, gammas=(1, 1.25, 1.5, 2, 3, 5))
display(curve.assign(lower=curve.lower.map(pct), upper=curve.upper.map(pct)))
mar = m.sensitivity(gammas=(1,), within=["A"])["rows"][0][1]
print(f"for comparison, missing at random given A (the assumption of notebook 02) gives {pct(mar)}: far off, because B drives its own testing")
W["Sensitivity analysis"] = f"around the shadow estimate, Γ = 2: {pct(curve.iloc[3].lower)} to {pct(curve.iloc[3].upper)}; MAR given A gives {pct(mar)}"
''')
nb.md("## Step 9. Measurement design")
nb.code('''
plan = m.validation_plan(["A"], budget=1500)
draws = [T.validation_estimate(obs, full, "B", ["A"], plan.allocation, seed=k) for k in range(30)]
print("re-tests:", plan.allocation, f"→ {pct(np.mean(draws))} ± {pct(np.std(draws))} over 30 samples; truth {pct(Q)}; "
      "a check on the shadow's answer that needs none of its assumptions")
W["Measurement design"] = f"re-testing {sum(plan.allocation.values())} missing isolates gives {pct(np.mean(draws))} ± {pct(np.std(draws))}"
''')
nb.md("## The workflow, answered")
nb.code("T.workflow_table(W)")


# ======================================================================== 07 causal effect
def causal(nb, key, treatment, fail_md, fail_code, intro):
    scenario_cells(nb, key, intro)
    nb.md("## Step 1. Graphical verification")
    nb.code(f'''
checks = T.dsep_table(G, [("C", "R_B", ["A", "B"], "the outcome's factor can use recorded B"),
                           ("B", "R_B", ["A"], "the confounder or treatment B is MAR given A")])
display(checks)
W["Graphical verification"] = "; ".join(f"{{r.claim}}: {{r['implied by the graph']}}" for _, r in checks.iterrows())
''')
    nb.md("## Steps 2 and 3. Testability and statistical testing")
    nb.code('''
m = MissingDataModel(obs, graph=G, target="C")
tests = T.testability(m)
display(tests)
W["Testability"] = f"{int(tests.testable.sum())} testable, {int((~tests.testable).sum())} untestable"
W["Statistical testing"] = f"{int(tests[tests.testable].rejected.sum())} rejected"
''')
    nb.md(f"## Step 4. Recoverability of the effect P(C = 1 | do({treatment} = x))")
    nb.code(f'''
eff = m.effect(["{treatment}"], ["C"])
print(eff.get("recoverable"), "by", eff.get("method"))
print("formula:", eff.get("text"))
W["Recoverability"] = f"{{eff.get('method')}}: {{eff.get('text')}}"
''')
    nb.md("## Step 5. Estimation, against the exact effect")
    nb.code(f'''
rows = []
for x in (0, 1):
    val, (lo, hi) = T.evaluate_formula(m, eff["expr"], {{"{treatment}": x, "C": 1}}, bootstrap=100, seed=x)
    truth = T.exact(sc, "C", do={{"{treatment}": x}})
    rows.append({{"do({treatment} = x)": x, "truth": pct(truth), "recovered": pct(val), "95% interval": f"{{pct(lo)}} to {{pct(hi)}}",
                  "inside": lo <= truth <= hi}})
tab = pd.DataFrame(rows); display(tab)
naive = obs.dropna().groupby("{treatment}")["C"].mean()
print("complete-case contrast (ignores confounding and selection):", {{k: pct(v) for k, v in naive.items()}})
W["Estimation"] = "; ".join(f"do = {{r['do({treatment} = x)']}}: {{r.recovered}} (truth {{r.truth}})" for _, r in tab.iterrows())
''')
    nb.md("## Step 6. When it fails\n\n" + fail_md)
    nb.code(fail_code)
    nb.md("""
## Steps 7 to 9. Bounds, sensitivity and design for the missing variable

The effect's formula reads B only through recorded results. Its uncertainty from missing B is that of P(B | ...):
the worst-case bounds on Q below show how much the missing cefepime results leave open, and a validation sample of the
missing results removes it.
""")
    nb.code('''
mb = MissingDataModel(obs, graph=G, target="B")
b = mb.bound()
s = mb.sensitivity(gammas=(1, 2, 3), within=["A"] if "A" in obs else [])
plan = mb.validation_plan(["A"], budget=1500)
print(f"Q worst case {pct(b.lower)} to {pct(b.upper)}; Γ = 2: {pct(s['rows'][1][1])} to {pct(s['rows'][1][2])}; re-tests {plan.allocation}")
W["Partial identification"] = f"Q {pct(b.lower)} to {pct(b.upper)} (worst case)"
W["Sensitivity analysis"] = f"Γ = 2: {pct(s['rows'][1][1])} to {pct(s['rows'][1][2])}"
W["Measurement design"] = f"re-test {sum(plan.allocation.values())} missing cefepime results, stratified by A"
''')
    nb.md("## The workflow, answered")
    nb.code("T.workflow_table(W)")


nb = notebook("07_causal_effect_recovery", "07 · Causal-effect recovery (Example 9): identify, then recover")
opening(nb, 7, "The target is a causal effect rather than a prevalence.",
        "Identify the effect (here by adjustment for B), then recover each probability in the identifying formula.",
        "The effect is identifiable, and every factor of its formula is recoverable.",
        "Causal confounding cannot be resolved, or the identifying expression cannot be recovered.",
        "Mohan & Pearl 2021, Example 9 and Section 3.5")
causal(nb, "effect_a", "A", fail_md="""
Add an unobserved factor W behind both ceftriaxone and meropenem resistance. The effect is then not identifiable even
with complete data, so no missing-data method can recover it.
""", fail_code='''
from mgraph_explorer.identification import engine
r = engine.effect(T.add_arrows(sc, [("W", "A"), ("W", "C")], latent=("W",)), ["A"], ["C"])
print(r.get("recoverable"), r.get("method"), "—", r.get("reason"))
W["Non-recoverability"] = "with unobserved confounding of A and C the effect is not identifiable even without missing data"
''', intro="An illustrative causal query: what meropenem resistance would be if ceftriaxone resistance were set to x. "
          "Cefepime resistance B, partly recorded, confounds it.")


nb = notebook("08_direct_causal_query", "08 · Direct causal-query recovery (Example 10): the effect when Q itself is lost")
opening(nb, 8, "The causal estimand's usual factors are not recoverable.",
        "Use do-calculus and missingness independences to derive another observable expression: P(C | do(B)) = Σ_a P(a) P(C | a, B*, R_B = 0).",
        "The graph supports the alternative derivation.",
        "No valid alternative identifying expression exists.",
        "Mohan & Pearl 2021, Example 10")
causal(nb, "effect_b", "B", fail_md="""
**The point of this notebook.** Let cefepime resistance drive its own testing (B → R_B). Q = P(B) is then *not*
recoverable (Theorem 3), yet the effect of B on C still is: within recorded results, C's testing does not depend on
B beyond what B itself explains. Then let meropenem resistance also drive cefepime testing (C → R_B): the engine finds no
observable expression left.
""", fail_code='''
from mgraph_explorer.identification import engine
g1 = T.add_arrows(sc, [("B", "R_B")])
print("with B → R_B:  P(B):", engine.recover(g1, ["B"], time_limit=60).get("method"), "| effect:", engine.effect(g1, ["B"], ["C"]).get("method"))
g2 = T.add_arrows(sc, [("B", "R_B"), ("C", "R_B")])
r2 = engine.effect(g2, ["B"], ["C"])
print("with B → R_B and C → R_B:", r2.get("recoverable"), "—", r2.get("reason"))
W["Non-recoverability"] = "with B → R_B the effect stays recoverable though Q is not; with C → R_B too, no expression is found"
''', intro="The causal query is the effect of cefepime resistance itself, the partly recorded variable: P(C | do(B = b)).")


# ======================================================================== 09 complex
nb = notebook("09_complex_graphical_recovery", "09 · Complex graphical recovery (Appendix A.2): interlocking mechanisms")
opening(nb, 9, "Several interdependent missingness mechanisms prevent a single method from succeeding.",
        "Combine R-factorisation, interventions on indicators (a fixing schedule), conditional independence and marginalisation.",
        "Every required component can ultimately be expressed with observed quantities.",
        "At least one essential component remains unidentified.",
        "Mohan & Pearl 2021, Appendix A.2 and Figure 5(c); Bhattacharya et al. 2020")
scenario_cells(nb, "complex", "Mohan & Pearl's Figure 5(c), relabelled: four drugs, three partly recorded, reporting decisions "
               "that depend on other results and on each other.")
standard(nb, dsep=[("B", "R_B", ["A"], "conditional recovery (fails: D → R_B)"), ("B", "R_B", ["A", "D"], "needs D, itself missing"),
                   ("A", "R_A", ["B", "D", "R_B"], "R_A's factor")], strata=["C"],
         fail_md="""
If cefepime resistance also drives its own testing (B → R_B), the component P(R_B | B, ...) can no longer be identified
from any combination of the routes above: Theorem 3.
""", fail_code='''
from mgraph_explorer.identification import engine
r = engine.recover(T.add_arrows(sc, [("B", "R_B")]), ["B"], time_limit=60)
print(r["recoverable"], r.get("method"), "—", (r.get("reason") or "")[:160])
W["Non-recoverability"] = "with B → R_B one essential component, P(R_B | B), is not identified (Theorem 3)"
''')


# ======================================================================== 10-12: the unrecoverable case
def unrecoverable(nb, number, focus):
    scenario_cells(nb, "u_confounded", "No shadow variable exists here: U also affects meropenem resistance, so C is not "
                   "independent of R_B given B.")
    nb.md("## Steps 1 to 4. The graph, its tests, and the verdict")
    nb.code('''
display(T.dsep_table(G, [("B", "R_B", ["A"], "conditional recovery (fails: U)"), ("C", "R_B", ["B"], "C as a shadow (fails: U)")]))
m = MissingDataModel(obs, graph=G, target="B")
tests = T.testability(m)
if tests.empty:
    print("This graph implies no independence among the observable variables: there is nothing the data could test, and "
          "nothing to rest a recovery on (every pair is linked, through U if not directly).")
else:
    display(tests)
ident = m.identify()
print(ident.status.value, "—", ident.reason, "| shadow:", ident.generic)
w = m.counterexample(seed=0)
print(f"counterexample: {w.found}; two models with the same observed law differ in Q by {w.target_gap:.3f}")
W["Graphical verification"] = "B and R_B are linked through U: no conditioning set, no shadow"
W["Testability"] = f"{int(tests.testable.sum())} testable, {int((~tests.testable).sum())} untestable"
W["Statistical testing"] = f"{int(tests[tests.testable].rejected.sum())} rejected"
W["Recoverability"] = "not recoverable (Theorem 3); no shadow"
W["Estimation"] = f"no point estimate; truth {pct(Q)} (known only because the data are simulated)"
W["Non-recoverability"] = f"two models fit the data and differ in Q by {w.target_gap:.3f}"
''')
    nb.md("**Why no theorem recovers Q here**, criterion by criterion:")
    nb.code('''
from mgraph_explorer.analysis.workflow import theorem_panel
theorem_panel(G, "B", time_limit=30)
''')
    nb.md(focus)


nb = notebook("10_partial_identification", "10 · Partial identification: what the data can still say")
opening(nb, 10, "The observed data and available assumptions cannot determine a unique target.",
        "Calculate the smallest and largest Q compatible with the data and the assumptions.",
        "A well-defined set of compatible full-data distributions.",
        "The bounds may be too wide to answer the scientific question.",
        "Manski 2005; Mohan & Pearl 2021, Section 3.6")
unrecoverable(nb, 10, """
## Step 7. Bounds, from no assumption to stronger ones

Worst case: every missing result susceptible, then every one resistant. *Monotone selection*: missing results are no
more often resistant than recorded ones, within strata of A (true here: U raises both resistance and testing). Each
assumption narrows the interval; none needs the graph to be right.
""")
nb.code('''
from mgraph_explorer.partial.bounds import MonotoneSelection, WorstCase
rows = []
for label, a in [("worst case", [WorstCase()]), ("monotone selection", [MonotoneSelection("missing_lower")]),
                 ("monotone selection within A", [MonotoneSelection("missing_lower", within=("A",))])]:
    b = m.bound(assumptions=a)
    rows.append({"assumption": label, "lower": pct(b.lower), "upper": pct(b.upper), "width": pct(b.upper - b.lower),
                 "truth inside": b.lower <= Q <= b.upper})
display(pd.DataFrame(rows))
W["Partial identification"] = f"worst case {rows[0]['lower']} to {rows[0]['upper']}; monotone within A {rows[2]['lower']} to {rows[2]['upper']}"
''')
nb.md("""
**Reading it.** The worst case is honest but wide, because two thirds of results are missing. A defensible direction
for the selection (resistant isolates are more often tested) halves it and still contains the truth. Notebooks 11 and
12 continue from here: how far the answer moves under graded departures, and which measurement would close the gap.
""")
nb.code('''
s = m.sensitivity(gammas=(1, 2, 3), within=["A"])
W["Sensitivity analysis"] = f"Γ = 1 (MAR given A): {pct(s['rows'][0][1])}, which misses the truth {pct(Q)}; see notebook 11"
W["Measurement design"] = "see notebook 12"
T.workflow_table(W)
''')


nb = notebook("11_sensitivity_analysis", "11 · Sensitivity analysis: how far the answer moves")
opening(nb, 11, "Important recovery assumptions are scientifically uncertain or untestable.",
        "Examine how Q changes as the odds of resistance among missing results depart from those among recorded results by a factor Γ.",
        "Meaningful sensitivity parameters and justified ranges.",
        "The ranges are arbitrary or miss the relevant missingness mechanism.",
        "Rosenbaum-style odds bounds; Tchetgen Tchetgen, Wang & Sun 2018; Mohan & Pearl 2021")
unrecoverable(nb, 11, """
## Step 8. The sensitivity curve

Within strata of A, the odds of resistance among missing results are allowed to be up to Γ times (or 1/Γ of) those among
recorded results. Γ = 1 is missing at random given A, the assumption of notebook 02, which is false here.
""")
nb.code('''
import matplotlib.pyplot as plt
gammas = (1, 1.25, 1.5, 2, 2.5, 3, 4, 5)
s = m.sensitivity(gammas=gammas, within=["A"], threshold=Q)
rows = s["rows"]
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.fill_between([g for g, _, _ in rows], [100 * l for _, l, _ in rows], [100 * u for _, _, u in rows], alpha=0.25, color="#0072B2", label="identified interval")
ax.axhline(100 * Q, color="#D55E00", lw=1.5, label="truth (known in simulation)")
ax.axhline(100 * T.naive(obs), color="#555555", lw=1, ls="--", label="recorded only")
ax.set_xlabel("Γ: largest odds ratio of resistance, missing against recorded, within A"); ax.set_ylabel("Q, %")
ax.legend(frameon=False, loc="upper left"); ax.set_xscale("log")
ax.set_xticks(gammas); ax.set_xticklabels([f"{g:g}" for g in gammas]); ax.minorticks_off()
plt.tight_layout(); plt.show()
print("smallest Γ whose interval contains the truth:", s["tipping_gamma"])
U_eff = T.exact(sc, "B", given={"A": 1, "R_B": 1}), T.exact(sc, "B", given={"A": 1, "R_B": 0})
odds = lambda p: p / (1 - p)
print(f"the actual odds ratio within A = 1: {odds(U_eff[1]) / odds(U_eff[0]):.2f} (recorded against missing)")
W["Sensitivity analysis"] = f"the truth enters the interval at Γ = {s['tipping_gamma']}; MAR (Γ = 1) gives {pct(rows[0][1])}"
W["Partial identification"] = f"Γ = 5: {pct(rows[-1][1])} to {pct(rows[-1][2])}"
W["Measurement design"] = "see notebook 12"
T.workflow_table(W)
''')
nb.md("""
**Reading it.** The answer under missing-at-random given A is too low or too high depending on the hidden selection;
the curve shows the departure Γ at which conclusions change. A tipping point near 1 means the conclusion rests heavily
on an untestable assumption; a large one means it is robust. The actual departure in this simulation is printed, so you
can see where the truth lies on the curve, which in real data nobody can.
""")


nb = notebook("12_measurement_design", "12 · Measurement-based identification: collect what resolves it")
opening(nb, 12, "Existing observations provide insufficient information for recovery.",
        "Collect additional measurements that resolve the unidentified part: re-test a random sample of the missing isolates, or record U.",
        "The new measurements supply the missing information under a defensible sampling design.",
        "The new measurements do not resolve the relevant uncertainty, or introduce new selection.",
        "Mohan & Pearl 2021 (measurement); Glynn, Laird & Rubin 1993 (double sampling)")
unrecoverable(nb, 12, """
## Step 9. Two designs

**Structural:** record U (for example, the referral pathway). Then B ⊥⊥ R_B | A, U, and Q is recoverable by
conditional recovery. **Sampling:** obtain cefepime results for a random sample of the isolates whose result is missing,
stratified by A. The sample needs no assumption about why results were missing, only that it is random within strata.
""")
nb.code('''
from mgraph_explorer.design.measurement import Strategy, cheapest
opts = m.design([Strategy("record U (referral pathway)", 2.0, measure=("U",)),
                 Strategy("assume no U → R_B (laboratory statement)", 0.5, remove=(("U", "R_B"),))], max_size=2, time_limit=60)
display(pd.DataFrame([{"plan": " + ".join(o.strategies) or "nothing", "cost": o.cost, "recoverable": o.recoverable, "method": o.method}
                      for o in opts]))
rows = []
for budget in (250, 500, 1000, 2000, 4000):
    plan = m.validation_plan(["A"], budget=budget)
    ests = [T.validation_estimate(obs, full, "B", ["A"], plan.allocation, seed=k) for k in range(30)]
    rows.append({"re-tests": sum(plan.allocation.values()), "per stratum A = 0, 1": plan.allocation,
                 "estimate (mean of 30 samples)": pct(np.mean(ests)), "spread (sd)": pct(np.std(ests)), "truth": pct(Q)})
display(pd.DataFrame(rows))
W["Measurement design"] = (f"recording U makes Q recoverable; re-testing {rows[2]['re-tests']} missing isolates gives "
                           f"{rows[2]['estimate (mean of 30 samples)']} ± {rows[2]['spread (sd)']} against {pct(Q)}")
b = m.bound()
W["Partial identification"] = f"{pct(b.lower)} to {pct(b.upper)} before any new measurement"
W["Sensitivity analysis"] = "see notebook 11"
T.workflow_table(W)
''')
nb.md("""
**Reading it.** Both designs work, for different reasons. Recording U repairs the graph: an assumption about U's role
is still needed. Re-testing a random sample of missing isolates repairs the data: no assumption about why results were
missing is needed, and a thousand re-tests already pin Q to a fraction of a percentage point. A non-random "re-test"
(for example, only isolates a clinician asked about) would bring the selection back.
""")


# ======================================================================== build
def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    run = "--no-run" not in args
    keys = [a for a in args if not a.startswith("--")]
    for nb in BOOKS:
        if keys and not any(nb.key.startswith(k) for k in keys):
            continue
        path = nb.write()
        if run:
            from nbclient import NotebookClient

            doc = nbf.read(path, as_version=4)
            NotebookClient(doc, timeout=1800, kernel_name="python3", resources={"metadata": {"path": str(OUT)}}).execute()
            nbf.write(doc, path)
        print(f"wrote {path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
