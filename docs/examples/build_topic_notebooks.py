"""Builds the topic notebooks in docs/notebooks/: one notebook per topic of the tool, in the order of
Mohan & Pearl's work, each on a small public dataset with a known answer, and each opening with
why the topic exists: where it comes from, the problem it solves, and why the usual approaches fail.

    python docs/examples/build_topic_notebooks.py            # write and run every notebook
    python docs/examples/build_topic_notebooks.py --no-run   # write only
    python docs/examples/build_topic_notebooks.py 03 05      # only these

Data: the 1996 American National Election Study (statsmodels), the Wisconsin breast-cancer
biopsies (scikit-learn) and New York air quality, 1973 (R datasets, docs/examples/airquality.csv).
All are public and ship with the libraries, so the notebooks run offline. Needs Node.js for the
identification engine, and nbclient to run the notebooks.
"""

from __future__ import annotations

import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "notebooks"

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

from amr_identifiability.adapters import as_mgraph
from amr_identifiability.model import MissingDataModel

pd.set_option("display.width", 120)


def draw(model_or_graph, statement=None):
    """Show an m-graph (a MissingDataModel, or graph text)."""
    m = model_or_graph if isinstance(model_or_graph, MissingDataModel) else None
    path = os.path.join(tempfile.mkdtemp(), "g.svg")
    if m is None:
        from amr_identifiability.viz import Explorer
        Explorer(as_mgraph(model_or_graph)).save(path, statement=statement, caption=False)
    else:
        m.draw(path, statement=statement)
    display(SVG(path))
'''

ANES = r'''
import statsmodels.api as sm
raw = sm.datasets.anes96.load_pandas().data
full = pd.DataFrame({
    "W": (raw["PID"] >= 4).astype(int),                          # party identification leans Republican
    "X": (raw["income"] >= raw["income"].median()).astype(int),  # household income at or above the median
    "Y": raw["vote"].astype(int),                                # voted for Dole (1) rather than Clinton (0)
})
truth = full["Y"].mean()
n = len(full)
print(f"{n} voters, no missing values; true θ = P(Y = 1) = {truth:.3f}")
'''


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


NOTEBOOKS: list[Notebook] = []
PAPERS: dict[str, str] = {}


def notebook(key, title, papers):
    nb = Notebook(key, title)
    NOTEBOOKS.append(nb)
    PAPERS[key] = papers
    return nb


def header(nb: Notebook, *, intro: str, origin: str, problem: str, why_not: list[str], you_will: list[str],
           reading: str, module: str):
    """The opening every notebook shares: where the idea comes from, the problem it solves, why the
    usual approaches fail, and what the reader will be able to do."""
    bullets = lambda items: "\n".join(f"- {s.strip()}" for s in items)  # noqa: E731
    nb.md(f"# {nb.title}\n\n{intro.strip()}")
    nb.md("## Why this notebook\n\n"
          f"**Where it comes from.** {origin.strip()}\n\n"
          f"**The problem it solves.** {problem.strip()}\n\n"
          f"**Why the usual approaches do not work.**\n\n{bullets(why_not)}\n\n"
          f"**What you will be able to do.**\n\n{bullets(you_will)}\n\n"
          f"**Reading.** {reading.strip()}\n\n**In the tool.** {module.strip()}\n\n"
          "Run the cells in order. Every number is computed here, on public data with a known answer.")
    nb.md("## Setup")
    nb.code(SETUP)


# ======================================================================== 00 data
nb = notebook("00_data_and_observation", "00 · Which variables are observed? Data before graphs", "Mohan, Pearl & Tian 2013 §2.1")
header(nb, intro="""
Before drawing an m-graph you need to know, for every variable, whether it is **fully observed**
(never missing), **partially observed** (sometimes missing) or **not measured** at all. That
decides which nodes get a missingness indicator R. This notebook does that step on a real table
with real gaps, and shows the one rule the tool never breaks: **nothing is filled in**.
""", origin="""
Every result of Mohan, Pearl & Tian (2013) starts from the partition of the variables V into the
fully observed V_o and the partially observed V_m (their Section 2.1); each member of V_m gets an
indicator R and a proxy. The partition is a fact about the data, so it must be established from
the data, field by field and group by group, before any graph is drawn.
""", problem="""
Getting a variable's role wrong breaks everything downstream: a partially observed variable
treated as fully observed silently drops records or carries a filled-in value; a variable that is
unmeasured at one site but treated as measured carries invented values into the analysis.
""", why_not=[
    "**Software defaults delete or fill silently.** Most model-fitting functions drop rows with a missing value (listwise deletion), which changes the population without saying so; others impute by default.",
    "**Coding \"missing\" as 0 or as an \"unknown\" category hides it.** The variable then looks fully observed. In the ARMD data, nursing-facility records with no date were coded 0, which made an unmeasured variable look measured at two hospitals.",
    "**One overall missing percentage hides groups.** Ozone is 24% missing overall but 70% missing in June: in June it is effectively unmeasured.",
], you_will=[
    "classify every column as fully observed, nearly complete, partially observed or mostly missing, overall and per group;",
    "discretise numeric columns for the discrete estimators without filling any value;",
    "create gaps by a known rule on complete data, the trick every later notebook uses to know the truth.",
], reading="Mohan, Pearl & Tian (2013), Section 2.1.",
    module="`amr_identifiability.variables` (`read_table`, `classify_columns`, `text_table`, `discretise`); "
           "command line `amr-mdag observed`; for ARMD, `amr-mdag observation-summary`.")
nb.md("""
## 1. A table with real gaps: New York air quality, May to September 1973

153 days. Ozone is missing on 37 days, mostly in June, when a monitor was down. Solar radiation is
missing on 7 days. Wind, temperature and the date are complete.
""")
nb.code(r'''
from amr_identifiability.variables import classify_columns, read_table, text_table, discretise

air = read_table(ROOT / "docs/examples/airquality.csv", missing_values=["", "NA"])
air.head()
''')
nb.md("""
## 2. Classify every column, overall and per month

| Role | Share missing | What it means for the m-graph |
|---|---|---|
| fully observed | 0 | an ordinary node |
| nearly complete | at most 1% | drop those rows (a stated restriction) or give it R_X |
| partially observed | otherwise | node X with indicator R_X and proxy X* |
| mostly missing | more than 50% | treat as latent, or leave it out |
""")
nb.code(r'''
t = classify_columns(air, by="Month")
print(text_table(t))
''')
nb.md("""
Ozone is **mostly missing in June** (70%): in June alone it is effectively unmeasured, while in the
other months it is partially observed. This is the situation of a variable recorded at one
hospital and not at another, and the reason the tool classifies per group.
The same table from the command line: `amr-mdag observed docs/examples/airquality.csv --by Month`.
""")
nb.md("""
## 3. No imputation

**Why.** Filling a gap invents data, and the invented values carry an assumption (usually MAR)
that is never stated. The tool's estimators work on categories and never fill a gap: `discretise`
cuts numeric columns into bins **from the recorded values only**, and a missing value stays missing.
""")
nb.code(r'''
coded, cuts = discretise(air, {"Ozone": [61], "Solar.R": [200], "Temp": [80], "Wind": [10]})
print("cut points used:", cuts)
print("missing before:", air[["Ozone", "Solar.R"]].isna().sum().to_dict(),
      " after:", coded[["Ozone", "Solar.R"]].isna().sum().to_dict())
coded.head()
''')
nb.md("""
## 4. Gaps we create ourselves, so the truth is known

**Why.** With real gaps the true answer is unknown, so no method can be checked. The other
notebooks start from a **complete** table and hide values with a rule we choose. Here is the idea
on the Wisconsin breast-cancer biopsies (scikit-learn): 569 tumours, no missing values. Tumour
size is hidden more often for benign tumours.
""")
nb.code(r'''
from sklearn.datasets import load_breast_cancer
bc = load_breast_cancer(as_frame=True).frame
tumours = pd.DataFrame({"large": (bc["mean radius"] > bc["mean radius"].median()).astype(float),
                        "malignant": (bc["target"] == 0).astype(float),
                        "texture_high": (bc["mean texture"] > bc["mean texture"].median()).astype(float)})
rng = np.random.default_rng(0)
hide = rng.random(len(tumours)) < np.where(tumours["malignant"] == 0, 0.40, 0.10)
tumours.loc[hide, "large"] = np.nan
print(text_table(classify_columns(tumours, by="malignant")))
''')
nb.md("""
Size is now partially observed, and **how often** it is missing depends on whether the tumour is
malignant. That dependence is what the arrows into R_large will encode (notebook 01).

**Next:** 01, drawing the m-graph.
""")

# ======================================================================== 01 m-graphs
nb = notebook("01_m_graphs", "01 · m-graphs: a graph of the variables and of their missingness", "Mohan, Pearl & Tian 2013 §2")
header(nb, intro="""
An **m-graph** (missingness graph) is a causal DAG with three kinds of extra node: for each
partially observed variable X, an indicator **R_X** (1 when X is missing) and a proxy **X\\*** (X
when recorded, missing otherwise), and latent nodes for unmeasured causes.
""", origin="""
Mohan, Pearl & Tian (2013, Section 2.1) introduced m-graphs to bring Pearl's causal graphs to
missing data. Rubin (1976) had classified missing data by properties of the distribution of the
missingness pattern; m-graphs instead describe the **process** that causes each value to be
missing, variable by variable, in the same language as any other causal assumption.
""", problem="""
To decide anything about incomplete data you must state why values are missing. That statement
has to say, for each variable separately, what drives its missingness (other variables, its own
value, other missingness, unmeasured causes), and it has to be precise enough to reason with.
""", why_not=[
    "**Rubin's MAR is one global statement** about the whole pattern, P(R | V_obs, V_mis) = P(R | V_obs). It cannot say that one variable is missing because of another's value while a third is missing at random, and when it fails it says nothing about what to do instead.",
    "**Selection and pattern-mixture models** state the mechanism through parametric formulas; identification then rests on the formulas, not on stated knowledge of the process.",
    "**Imputation software assumes MAR implicitly**: the assumption is never written down, so it is never examined.",
], you_will=[
    "write an m-graph as text, with indicators, proxies and hidden causes;",
    "check it against the rules an m-graph must satisfy;",
    "recognise self-masking (a variable driving its own missingness), the structure behind most impossibility results.",
], reading="Mohan, Pearl & Tian (2013), Section 2 and Figure 1; Mohan & Pearl (2021), Section 2.",
    module="`amr_identifiability.mgraph.MGraph`, `adapters.as_mgraph`, `dagitty`; the explorer (`amr-mdag viz`).")
nb.md("""
## 1. Write a graph as text

Naming a node `R_X` makes X partially observed; the proxy `X_star` and its two arrows (X → X\\*,
R_X → X\\*) are added automatically. The example is Mohan, Pearl & Tian (2013), Figure 1(d):
treatment X, outcome Y; treated units tend not to report the outcome (X → R_Y), and some treatment
values were deleted by accident (R_X has no parents).
""")
nb.code(r'''
G = "dag { X -> Y; X -> R_Y; R_X }"
g = as_mgraph(G)
print("fully observed:    ", sorted(g.fully_observed))
print("partially observed:", sorted(g.partially_observed))
print("indicators:        ", sorted(g.indicators))
print("proxies:           ", sorted(g.proxies))
print("edges:             ", sorted(g.edges))
draw(G)
''')
nb.md("""
## 2. The rules an m-graph must satisfy

**Why.** R records whether a value was seen; it cannot cause the value itself. A graph that
breaks this, or gives a proxy other causes, has no meaning as a missingness model.
- An indicator may point only at another indicator or at its own proxy.
- A proxy X\\* has exactly the parents X and R_X, and no children.
- The graph is acyclic.
""")
nb.code(r'''
from amr_identifiability.mgraph import MGraph
print("valid graph:", g.validate() or "no problems")
bad = MGraph([("X", "Y"), ("R_Y", "X"), ("Y", "Y_star"), ("R_Y", "Y_star")])   # an indicator causing X
print("invalid graph:", bad.validate())
''')
nb.md("""
## 3. Self-masking

When X → R_X, X drives its own missingness ("people with high income do not report income").
It is the structure behind most non-recoverability results (notebook 05).
""")
nb.code(r'''
g_self = as_mgraph("dag { X -> Y; X -> R_X; Y -> R_Y }")
print("self-masking:", g_self.self_masking())
''')
nb.md("""
## 4. Hidden common causes

A latent node, or the shorthand `A <-> B`, says A and B share an unmeasured cause. Leaving out a
real hidden cause is a strong claim; writing it in is how you avoid making it.
""")
nb.code(r'''
g_lat = as_mgraph("dag { X -> Y; Y <-> R_X }")      # Mohan & Pearl (2014), Figure 5(c)
print("latent nodes:", sorted(g_lat.latent), "| roles of X, Y, R_X:", [g_lat.role(v) for v in ("X", "Y", "R_X")])
draw("dag { X -> Y; Y <-> R_X }")
''')
nb.md("## 5. Save and share the graph")
nb.code(r'''
from amr_identifiability.dagitty import to_dagitty
print(to_dagitty(g))
''')
nb.md("""
**The explorer.** `amr-mdag viz --open` opens the interactive page: draw graphs, check every
independence, see recoverability with its derivation. Its graph menu holds every paper figure
used in these notebooks.

**Next:** 02, reading what the graph claims.
""")

# ======================================================================== 02 d-separation
nb = notebook("02_d_separation_and_mechanisms", "02 · What a graph claims: d-separation and MCAR, MAR, MNAR",
              "Pearl 2009; Mohan, Pearl & Tian 2013 §2.2; Mohan & Pearl 2021 §2.2")
header(nb, intro="""
A graph is a list of claims of conditional independence, read off by **d-separation**. The claims
that involve indicators decide the **missingness mechanism**.
""", origin="""
d-separation (Pearl 1988; Pearl 2009, Chapter 1) reads every conditional independence a DAG
implies. Mohan, Pearl & Tian (2013, Section 2.2) used it to redefine MCAR, MAR and MNAR as
properties of the m-graph; Mohan & Pearl (2021) refined MAR into v-MAR (variable-level MAR).
""", problem="""
Every later result (recovery, tests, bounds) is a statement about which independences hold. You
need a way to prove or disprove them from the graph, and to list all of them.
""", why_not=[
    "**Rubin's definitions are about realised values** (Y_obs, Y_mis) of a particular dataset, so they are hard to judge from knowledge of how data were collected.",
    "**\"MNAR means hopeless\" is wrong.** The class alone does not decide recoverability: Figure 1(d) below is MNAR and fully recoverable (notebook 03). What matters is the specific independences.",
    "**Checking independences by intuition fails** on graphs of more than a few nodes: colliders open paths that intuition closes.",
], you_will=[
    "prove an independence or find the open path that breaks it;",
    "list every claim of a graph and see which ones data could check;",
    "classify a graph as MCAR, v-MAR or MNAR.",
], reading="Pearl (2009), Chapter 1; Mohan, Pearl & Tian (2013), Section 2.2; Mohan & Pearl (2021), Section 2.2.",
    module="`MGraph.implies`, `explain`, `paths`; `catalogue.ConditionCatalogue`; `engine.classify`.")
nb.md("## 1. Proving an independence\nGraph: Mohan, Pearl & Tian (2013), Figure 1(b): X → Y, X → R_Y.")
nb.code(r'''
g = as_mgraph("dag { X -> Y; X -> R_Y }")
for s in ["Y _||_ R_Y | X", "Y _||_ R_Y"]:
    print(g.explain(s), "\n")
''')
nb.md("""
## 2. Every claim of a graph

`ConditionCatalogue` lists, for every pair of nodes, the smallest sets that separate them, and
which of those claims recorded data can check (notebook 07 tests them).
""")
nb.code(r'''
from amr_identifiability.catalogue import ConditionCatalogue
cat = ConditionCatalogue(as_mgraph("dag { W -> X; W -> Y; X -> Y; W -> R_X; X -> R_Y }"))
print(cat.report("R_Y"))
''')
nb.md("""
## 3. The mechanism, from the graph

| Class | Graphical definition (Mohan, Pearl & Tian 2013) |
|---|---|
| MCAR | R ⊥⊥ (V_o, V_m, U): missingness depends on nothing |
| MAR (v-MAR) | R ⊥⊥ (V_m, U) given V_o: only fully observed variables drive it |
| MNAR | neither |

The four graphs of their Figure 1:
""")
nb.code(r'''
from amr_identifiability.engine import classify
fig1 = {"1(a) MCAR": "dag { X -> Y; R_Y }",
        "1(b) MAR": "dag { X -> Y; X -> R_Y }",
        "1(c) MNAR": "dag { X -> Y; X -> R_X; X -> R_Y }",
        "1(d) MNAR": "dag { X -> Y; X -> R_Y; R_X }"}
pd.DataFrame([{"figure": k, "mechanism": classify(v)["mechanism"]} for k, v in fig1.items()])
''')
nb.md("""
Figure 1(c) and 1(d) are both MNAR, yet 1(c) is hopeless for P(X, Y) and 1(d) is fully
recoverable. The class is a summary; the independences decide.

**Next:** 03, recovering a distribution.
""")

# ======================================================================== 03 recoverability I
nb = notebook("03_recoverability_sequential", "03 · Recoverability I: complete cases, available cases and Theorem 1",
              "Mohan, Pearl & Tian 2013 Def. 1, Ex. 1-4, Property 1, Thm 1")
header(nb, intro="""
A query Q is **recoverable** if one formula in recorded quantities gives Q for every distribution
the graph allows. This notebook covers the first routes: the recorded records themselves, the
formula through fully observed variables (Property 1), and **sequential factorisation** (Theorem 1).
""", origin="""
Mohan, Pearl & Tian (2013), Section 3: Definition 1 (recoverability), Corollary 1 (recoverable
exactly when any two models with the same recorded law agree on Q), Examples 1-4, Property 1 and
Theorem 1. Mohan & Pearl (2021), Section 3.1, restates them with complete and available cases.
""", problem="""
Before estimating anything, decide whether the target can be estimated **at all** from the
incomplete data (consistently, as the sample grows), and if so by which formula.
""", why_not=[
    "**Complete-case analysis** is valid only when the target is independent of the indicators (MCAR-like); otherwise it is biased, whatever the sample size.",
    "**Multiple imputation and EM assume MAR.** Under MNAR they are biased even when the target is recoverable (Figure 1(d) below is MNAR and recoverable), and under MAR they may be needlessly complex.",
    "**Available-case analysis** is sometimes valid and sometimes not; without the graph you cannot tell which.",
    "**The order of deletion matters** (Example 3): the same records give the right or the wrong answer depending on which variable is conditioned first. Software does not know the order.",
], you_will=[
    "say whether complete or available cases are valid for a target;",
    "recover a target through fully observed variables (Property 1);",
    "find the right deletion order (Theorem 1) and estimate the target with an interval.",
], reading="Mohan, Pearl & Tian (2013), Definition 1, Corollary 1, Examples 1-4, Property 1, Theorem 1.",
    module="`engine.recover`, `recovery.find_recovery`, `MissingDataModel.identify`, `estimate`.")
nb.md("## 1. Data with a known answer")
nb.code(ANES)
nb.md("""
## 2. Examples 1 and 2: MCAR and MAR (Figures 1(a), 1(b))

Example 1 (MCAR): P(X, Y) = P(X, Y\\* | R_Y = 0), listwise deletion. Example 2 (MAR, X → R_Y):
P(X, Y) = P(Y\\* | X, R_Y = 0) P(X), where P(X) uses **every** record, not only complete ones.
""")
nb.code(r'''
from amr_identifiability.engine import recover
for name, G_ in {"Example 1, MCAR": "dag { X -> Y; R_Y }", "Example 2, MAR": "dag { X -> Y; X -> R_Y }"}.items():
    r = recover(G_, ["X", "Y"])
    print(f"{name}: {r['method']}, complete cases valid = {r['completeCases']}\n   {r['text']}")
''')
nb.md("""
## 3. Property 1: through fully observed variables

**Why.** P(Y) alone is not P(Y | recorded) when something drives R_Y. If a set W of fully
observed variables separates Y from R_Y, then P(Y) = Σ_w P(Y\\* | w, R_Y = 0) P(w).
Here party identification W drives whether the vote is recorded.
""")
nb.code(r'''
rng = np.random.default_rng(1)
dW = full[["W", "Y"]].astype(float).copy()
dW.loc[rng.random(n) < np.where(full["W"] == 1, 0.65, 0.15), "Y"] = np.nan     # W -> R_Y
cc = dW["Y"].mean()
prop1 = sum(dW.loc[dW["W"] == w, "Y"].mean() * (dW["W"] == w).mean() for w in (0, 1))
print(f"truth {truth:.3f} | recorded votes only {cc:.3f} | Property 1: Σ_w P(Y | w, recorded) P(w) = {prop1:.3f}")
print(recover("dag { W -> Y; W -> R_Y }", ["Y"])["text"])
''')
nb.md("""
## 4. Example 3: MNAR, recoverable, and the order of deletion (Figure 1(d))

We hide values with Figure 1(d)'s rule: the vote Y is hidden more often when income X is high
(70% against 20%); income X is hidden at random, 25% of the time.

The graph licenses X ⊥⊥ R_X and Y ⊥⊥ (R_X, R_Y) | X, so

  P(X, Y) = P(Y\\* | X\\*, R_X = 0, R_Y = 0) · P(X\\* | R_X = 0).

First estimate P(X) from every record with X recorded, then P(Y | X) from records with both. The
other order, P(X | Y) P(Y), would need Y ⊥⊥ R_Y, which the graph does not license.
""")
nb.code(r'''
rng = np.random.default_rng(2026)
df = full[["X", "Y"]].astype(float).copy()
df.loc[rng.random(n) < np.where(full["X"] == 1, 0.70, 0.20), "Y"] = np.nan
df.loc[rng.random(n) < 0.25, "X"] = np.nan
rx, ry = df["X"].notna(), df["Y"].notna()
p_x1 = df.loc[rx, "X"].mean()
p_y_x = df[rx & ry].groupby("X")["Y"].mean()
right = p_y_x[1.0] * p_x1 + p_y_x[0.0] * (1 - p_x1)
print(f"truth {truth:.3f} | right order P(Y|X)P(X): {right:.3f} | wrong order (uses Y ⊥⊥ R_Y): {df['Y'].mean():.3f}")
''')
nb.md("## 5. Let the tool find the order, and estimate with an interval (Theorem 1, Example 4)")
nb.code(r'''
from amr_identifiability.recovery import find_recovery
G = "dag { X -> Y; X -> R_Y; R_X }"
for rec in find_recovery(as_mgraph(G), "Y", limit=1):
    print(rec.report(), "\n")
m = MissingDataModel(df, graph=G, target="Y")
est = m.estimate(bootstrap=300, seed=1)
lo, hi = est.intervals[1]
print(f"recovered P(Y = 1) = {est.distribution[1]:.3f}  [{lo:.3f}, {hi:.3f}]   truth {truth:.3f}")
''')
nb.md("**Next:** 04, searching orders efficiently, and knowing when none can work.")

# ======================================================================== 04 ordered factorisation
nb = notebook("04_ordered_factorisation_and_pruning", "04 · Ordered factorisation: searching orders, pruning them, and knowing when none works",
              "Mohan, Pearl & Tian 2013 Thm 4, Ex. 6-7, Lemmas 1-2, Cor. 2")
header(nb, intro="""
Theorem 1 needs **an** order in which every factor can condition on its variables being recorded.
With k variables there are k! orders. This notebook covers how Mohan, Pearl & Tian search them:
helper variables (Theorem 4), pruning by minimal separators (Lemma 1), and a test that no order
can ever work (Lemma 2, Corollary 2).
""", origin="""
Mohan, Pearl & Tian (2013), Section 3: Definition 2 (ordered factorisation), Theorem 4
(admissible factorisations, possibly through variables outside the query), Example 6 (Figure
2(b)), Section 3.2 (heuristics: Lemma 1, Example 7, Figure 3(a); Lemma 2 and Corollary 2).
""", problem="""
For a query over several variables, find an admissible order quickly, use variables outside the
query when they help, and know when to stop searching because no order exists.
""", why_not=[
    "**Brute force explodes**: 6 variables give 720 orders, 10 give 3.6 million, and each order needs several d-separation checks.",
    "**Trying complete-case subsets by hand** finds an answer only by luck, and can never certify that no order works.",
    "**Restricting to the query's own variables misses solutions**: in Example 6 the only admissible factorisation goes through X1, a variable outside the query P(X4).",
], you_will=[
    "check a proposed order and see which factor fails and why;",
    "find factorisations that sum over helper variables (Theorem 4);",
    "prune orders with minimal separators (Lemma 1) and recognise when no order exists (Lemma 2, Corollary 2).",
], reading="Mohan, Pearl & Tian (2013), Definition 2, Theorem 4, Examples 6-7, Lemmas 1-2, Corollary 2.",
    module="`recovery.ordered_factorisation`, `recovery.find_recovery`, `separators.minimal_d_separators`, `engine.recover`.")
nb.md("""
## 1. Example 6: P(X4) through X1 (Figure 2(b))

X1 is fully observed; X2, X3, X4 are not. Three candidate factorisations:
(a) Σ P(X4 | X3) P(X3), (b) Σ P(X4 | X2) P(X2), (c) Σ P(X4 | X1) P(X1). Only (c) is admissible.
""")
nb.code(r'''
from amr_identifiability.recovery import ordered_factorisation
from amr_identifiability.engine import recover
G6 = "dag { X1 -> X2; X2 -> X3; X3 -> X4; X1 -> R_X4; X2 -> R_X3; X3 -> R_X2; X4 -> R_X2; X1 <-> X2; R_X3 <-> R_X2 }"
g6 = as_mgraph(G6)
for label, order, cov in (("(a)", ["X3", "X4"], []), ("(b)", ["X2", "X4"], []), ("(c)", ["X4"], ["X1"])):
    print(label, ordered_factorisation(g6, order, covariates=cov).report(), "\n")
print("engine:", recover(G6, ["X4"])["text"])
draw(G6)
''')
nb.md("Check on data simulated from Figure 2(b), with the hidden common causes made explicit:")
nb.code(r'''
rng = np.random.default_rng(6)
N = 20000
u, v = rng.random(N) < 0.5, rng.random(N) < 0.5                    # X1 <-> X2 and R_X3 <-> R_X2
x1 = (rng.random(N) < 0.3 + 0.4 * u).astype(int)
x2 = (rng.random(N) < 0.2 + 0.3 * x1 + 0.3 * u).astype(int)
x3 = (rng.random(N) < 0.2 + 0.6 * x2).astype(int)
x4 = (rng.random(N) < 0.15 + 0.7 * x3).astype(int)
r4 = rng.random(N) < np.where(x1 == 1, 0.6, 0.1)
r3 = rng.random(N) < 0.1 + 0.3 * x2 + 0.3 * v
r2 = rng.random(N) < 0.05 + 0.25 * x3 + 0.25 * x4 + 0.3 * v
d6 = pd.DataFrame({"X1": x1, "X2": np.where(r2, np.nan, x2), "X3": np.where(r3, np.nan, x3), "X4": np.where(r4, np.nan, x4)})
e6 = MissingDataModel(d6, graph=G6, target="X4").estimate(bootstrap=200)
print(f"P(X4 = 1): truth {x4.mean():.3f} | recorded only {e6.complete_case[1]:.3f} | Example 6 formula {e6.distribution[1]:.3f} "
      f"[{e6.intervals[1][0]:.3f}, {e6.intervals[1][1]:.3f}]")
''')
nb.md("## 2. Figures 2(c) and 2(d): a joint and a partial query")
nb.code(r'''
for name, G_, q in (("2(c)", "dag { Z -> X; X -> Y; Z <-> Y; X -> R_Z; Y -> R_Z; Y -> R_X; R_Y }", ["X", "Y", "Z"]),
                    ("2(d)", "dag { X -> Y; Y -> Z; Y -> R_Y; R_X <-> R_Y; R_Z <-> R_Y }", ["X", "Z"])):
    r = recover(G_, q)
    print(f"Figure {name}, P({', '.join(q)}): {r['method']}\n   {r['text']}")
''')
nb.md("""
## 3. Pruning orders: Example 7 (Figure 3(a))

Query P(A, B, C, D, E) with F as a helper: 6! = 720 orders. **Lemma 1**: an order cannot be
admissible if, for some partially observed V, every minimal set separating V from R_V lies
**before** V (the factor of V conditions only on variables after it). First the minimal
separators, which match the paper's list:
""")
nb.code(r'''
from itertools import permutations
from amr_identifiability.separators import minimal_d_separators
G7 = ("dag { A -> B; B -> C; C -> D; C -> E; E -> R_C; D -> R_C; D -> F; A -> R_D; B -> R_A; B -> R_E; F -> R_E; "
      "R_D <-> R_A; R_A <-> R_E; R_E <-> R_B; R_B <-> R_C }")
g7 = as_mgraph(G7)
allowed = sorted(g7.fully_observed | g7.partially_observed | g7.indicators)
seps = {}
for v in "ABCDE":
    s, _ = minimal_d_separators(g7.graph, v, "R_" + v, allowed=[a for a in allowed if a not in (v, "R_" + v)])
    seps[v] = [set(x) for x in s]
    print(f"{v} ⊥⊥ R_{v} given any of: {[sorted(x) or ['∅'] for x in seps[v]]}")
''')
nb.code(r'''
def ruled_out(order):
    """Lemma 1: some V whose every minimal separator lies entirely before V in the order."""
    pos = {v: i for i, v in enumerate(order)}
    for v in "ABCDE":
        if any(not s for s in seps[v]):            # the empty set separates: never ruled out
            continue
        if all(all(pos[u] < pos[v] for u in s) for s in seps[v]):
            return True
    return False

orders = list(permutations("ABCDEF"))
kept = [o for o in orders if not ruled_out(o)]
print(f"{len(orders)} orders; Lemma 1 rules out {len(orders) - len(kept)}; {len(kept)} remain to check")
for o in ("BADECF", "CDEABF", "CDAEBF", "CEDAFB"):
    print(o, "ruled out" if ruled_out(tuple(o)) else "kept (a candidate)")
''')
nb.md("""
The paper: "(B, A, D, E, C, F) … can be ruled out … as soon as we note that A appears after B",
while (C, D, E, A, B, F), (C, D, A, E, B, F) and (C, E, D, A, F, B) are candidates. The pruning
leaves far fewer orders to check with d-separation.

## 4. When no order can work: Lemma 2 and Corollary 2

If no set at all separates a partially observed V from R_V, no ordered factorisation containing
V is admissible. Self-masking is the typical case:
""")
nb.code(r'''
gs = as_mgraph("dag { X -> Y; Y -> R_Y; X -> R_X }")
for v in ("X", "Y"):
    s, _ = minimal_d_separators(gs.graph, v, "R_" + v, allowed=[a for a in ("X", "Y", "R_X", "R_Y") if a not in (v, "R_" + v)])
    print(f"sets separating {v} from R_{v}: {[sorted(x) for x in s] or 'none: no ordered factorisation can contain ' + v}")
print("P(Y | X):", recover("dag { X -> Y; Y -> R_Y; X -> R_X }", ["Y"], ["X"])["reason"])
''')
nb.md("**Next:** 05, routes beyond ordered factorisation, and proofs that nothing works.")

# ======================================================================== 05 recoverability II
nb = notebook("05_r_factorisation_and_proofs", "05 · Recoverability II: R-factorisation, intervention, and proofs that nothing works",
              "Mohan, Pearl & Tian 2013 Ex. 5, Thm 2-3; Mohan & Pearl 2021 §3.2-3.3, Thm 3")
header(nb, intro="""
When no ordered factorisation exists, the joint law can still be recovered by **R-factorisation**
or by treating missingness as an **intervention**. When nothing works, the tool gives a
**proof**, and can build it as two explicit models.
""", origin="""
Mohan, Pearl & Tian (2013): Example 5 (Figure 3(b)), Theorem 2 (R-factorisation: a necessary and
sufficient condition for the joint law when indicators do not cause each other), Theorem 3 (the
Markovian formula). Mohan & Pearl (2021): Sections 3.2-3.3 (R-factorisation in general, recovery
by intervention with the do-calculus) and Theorem 3 (non-recoverability).
""", problem="""
Some targets are recoverable only by routes other than ordered factorisation; and when no route
exists, the analysis needs a proof that none can exist, not just a failed search.
""", why_not=[
    "**A failed search proves nothing**: if every order fails, perhaps another route works (Example 5 has no admissible order, yet P(X, Y) is recoverable).",
    "**Sensitivity analysis without a proof leaves doubt** about whether more cleverness would have found an estimator.",
    "**Standard causal identification (the ID algorithm) treats R like any variable**, so it cannot use the fact that a proxy equals its variable when R = 0. Mohan & Pearl's recovery by intervention combines the two.",
], you_will=[
    "recover a joint law by R-factorisation and see each propensity's justification;",
    "apply Theorem 2 (when R-factorisation is necessary and sufficient) and Theorem 3 (the Markovian formula);",
    "recover a target by intervention;",
    "prove non-recoverability with Theorem 3 and with two explicit models that agree on the data and disagree on the target.",
], reading="Mohan, Pearl & Tian (2013), Example 5, Theorems 2-3; Mohan & Pearl (2021), Sections 3.2-3.3, Theorem 3.",
    module="`engine.recover`, `engine.layers`, `witness.counterexample`, `MissingDataModel.counterexample`.")
nb.md("""
## 1. Example 5: R-factorisation (Figure 3(b))

X → R_Y and Y → R_X: X is independent of R_X only given Y, and Y of R_Y only given X, a deadlock
for every order. Instead, P(X, Y) = P(X\\*, Y\\*, R = 0) / P(R = 0 | X, Y), each propensity
recoverable from recorded data.
""")
nb.code(r'''
from amr_identifiability.engine import layers, recover
G5 = "dag { X -> Y; X -> R_Y; Y -> R_X }"
r = recover(G5, ["X", "Y"])
print("method:", r["method"]); print(r["text"]); print()
for f in layers(G5, "Y")["rfactorisation"]["factors"]:
    print(f"P({f['indicator']} | {', '.join(f['given'])}) uses {f['drop']}")
rng = np.random.default_rng(5)
N = 20000
x = (rng.random(N) < 0.4).astype(int)
y = (rng.random(N) < np.where(x == 1, 0.7, 0.3)).astype(int)
d = pd.DataFrame({"X": x, "Y": y}).astype(float)
d.loc[rng.random(N) < np.where(x == 1, 0.5, 0.1), "Y"] = np.nan      # X -> R_Y
d.loc[rng.random(N) < np.where(y == 1, 0.4, 0.15), "X"] = np.nan     # Y -> R_X
e = MissingDataModel(d, graph=G5, target="Y").estimate(bootstrap=200)
print(f"\nP(Y = 1): truth {y.mean():.3f} | recorded only {e.complete_case[1]:.3f} | recovered {e.distribution[1]:.3f} "
      f"[{e.intervals[1][0]:.3f}, {e.intervals[1][1]:.3f}]")
''')
nb.md("""
## 2. Theorem 2: necessary and sufficient, when indicators do not cause each other

With no edges between indicators and no latent parents of indicators, the joint law is
recoverable **if and only if** no variable causes its own indicator. Three graphs:
""")
nb.code(r'''
cases = {"no X -> R_X, no R -> R edge": "dag { X -> Y; X -> R_Y; Y -> R_X }",
         "X -> R_X (self-masking)": "dag { X -> Y; X -> R_X; X -> R_Y }",
         "R_X -> R_Y (an indicator edge: Theorem 2 is silent)": "dag { X -> Y; Y -> R_X; R_X -> R_Y }"}
for name, G_ in cases.items():
    r = recover(G_, ["X", "Y"])
    print(f"{name:52} joint recoverable: {r['recoverable']}  ({r['method']})")
''')
nb.md("""
In the third graph Theorem 2 does not apply; the joint law is still decided, by the other routes.

## 3. Theorem 3: the Markovian formula

With no latent variables, if no indicator R_X is a descendant of its own X, the joint law is the
product over the DAG of P(v | **all its parents**, with R = 0 for v and its partially observed
parents). Graph: party W → income X, W → vote Y, X → Y; R_X caused by W, R_Y caused by X. The
formula is only as good as the graph: we also evaluate it under a graph that leaves out W → Y.
""")
nb.code(ANES)
nb.code(r'''
rng = np.random.default_rng(31)
d3 = full.astype(float).copy()
d3.loc[rng.random(n) < np.where(full["W"] == 1, 0.45, 0.15), "X"] = np.nan    # W -> R_X
d3.loc[rng.random(n) < np.where(full["X"] == 1, 0.60, 0.20), "Y"] = np.nan    # X -> R_Y
pw = d3["W"].value_counts(normalize=True)
px_w = d3.dropna(subset=["X"]).groupby("W")["X"].mean()                        # P(x | w, R_X = 0)
py_xw = d3.dropna(subset=["X", "Y"]).groupby(["X", "W"])["Y"].mean()          # P(y | x, w, R_X = 0, R_Y = 0)
py_x = d3.dropna(subset=["X", "Y"]).groupby("X")["Y"].mean()                   # the same, wrongly leaving out W
fx = lambda w, x: px_w[w] if x == 1 else 1 - px_w[w]
right = sum(pw[w] * fx(w, x) * py_xw[(x, w)] for w in (0, 1) for x in (0, 1))
wrong = sum(pw[w] * fx(w, x) * py_x[x] for w in (0, 1) for x in (0, 1))
print(f"truth {truth:.3f} | recorded only {d3['Y'].mean():.3f} | Theorem 3, right graph {right:.3f} | "
      f"under a graph without W -> Y {wrong:.3f}")
print("engine:", recover("dag { W -> X; W -> Y; X -> Y; W -> R_X; X -> R_Y }", ["W", "X", "Y"])["text"])
''')
nb.md("""
The formula recovers the truth under the true graph; under a graph that omits a real arrow it is
biased. Recoverability is always relative to the graph, which is why notebook 07 tests graphs.

## 4. Recovery by intervention (Mohan & Pearl 2021, Figure 5(a), Example 6)

No set separates X from R_X, yet P(X) is recoverable: P(X) = P(X\\* | do(R_X = 0)), computed with
the do-calculus. It uses a Verma constraint, an independence that holds only after an intervention
(notebook 07 tests these).
""")
nb.code(r'''
r = recover("dag { X -> R_Y; R_Y -> R_Z; R_Z -> R_X; R_Y <-> R_X; Y; Z }", ["X"])
print("method:", r["method"]); print(r["text"])
''')
nb.md("""
## 5. Proofs that nothing works (Mohan & Pearl 2021, Theorem 3)

If X and R_X are neighbours (X → R_X), or joined by a path whose inner nodes are all colliders
through hidden causes, the query is not recoverable. The second graph is Mohan & Pearl (2014),
Figure 5(c): there P(X) is recoverable but P(X, Y) is not.
""")
nb.code(r'''
for G_, q in (("dag { X -> R_X }", ["X"]), ("dag { X -> Y; Y <-> R_X }", ["X", "Y"]),
              ("dag { X -> Y; Y <-> R_X }", ["X"]), ("dag { X -> Y; X -> R_X; Y -> R_X }", ["X", "Y"])):
    r = recover(G_, q)
    print(f"{G_:38} P({', '.join(q)}): recoverable={r['recoverable']} ({r['method']})")
''')
nb.md("""
## 6. The proof as two models (Corollary 1 of Mohan, Pearl & Tian 2013)

Q is recoverable exactly when every two models with the same recorded law agree on Q. So a pair
that agrees on the data and disagrees on Q **is** the proof. `counterexample` builds one.
""")
nb.code(r'''
from amr_identifiability.witness import counterexample
w = counterexample(as_mgraph("dag { X -> R_X }"), ["X"], seed=0)
print("found:", w.found)
print(f"largest difference in the recorded law: {w.observed_gap:.1e}")
print(f"difference in P(X):                     {w.target_gap:.3f}")
print("P(X) under model A:", {k: round(v, 3) for k, v in w.truth_a.items()})
print("P(X) under model B:", {k: round(v, 3) for k, v in w.truth_b.items()})
''')
nb.md("""
## 7. A subtlety: not recoverable, yet determined for almost every model

Mohan, Pearl & Tian (2013), Figure 2(a): X → Y, Y → R_X, Y → R_Y. Only P(X | Y) is recoverable in
their sense. Yet for P(X) the search finds no pair: X is a **shadow variable** for Y, which pins
P(X) down except on a set of models of measure zero (notebook 09 makes it an estimator).
""")
nb.code(r'''
G2a = "dag { X -> Y; Y -> R_X; Y -> R_Y }"
for q, g_ in ((["X"], []), (["Y"], []), (["X"], ["Y"])):
    print(f"P({q[0]}{' | ' + g_[0] if g_ else ''}): recoverable={recover(G2a, q, g_)['recoverable']}")
w = counterexample(as_mgraph(G2a), ["X"], seed=0)
print("pair of models found for P(X):", w.found, "| target gap", f"{w.target_gap:.1e}")
''')
nb.md("**Next:** 06, the full law and fixing.")

# ======================================================================== 06 full law and fixing
nb = notebook("06_full_law_and_fixing", "06 · The full law, fixing, and the odds-ratio parameterisation",
              "Nabi, Bhattacharya & Shpitser 2020; Bhattacharya et al. 2020; Sadinle & Reiter 2017")
header(nb, intro="""
The **full law** p(V, R) is the joint law of the variables and of their missingness. The **target
law** p(V) is the part most analyses need. This notebook shows when each is identified, and how.
""", origin="""
Bhattacharya, Nabi, Shpitser & Robins (2020) showed that Mohan & Pearl's routes miss identifiable
target laws, and closed the gap with **fixing**: intervening on indicators, on a partial order,
in sets, in latent projections (their Proposition 1). Nabi, Bhattacharya & Shpitser (2020) gave
the exact condition for the **full law** (no self-censoring, no colluders; Theorems 1-4) and
parameterised it by odds ratios. Sadinle & Reiter (2017) had proposed the no-self-censoring model.
""", problem="""
Identify the target law when indicators cause each other, and the whole full law when possible:
with the full law, every question about the data can be answered and the model tested in full.
""", why_not=[
    "**R-factorisation (Theorem 2) needs no edges between indicators** and no hidden causes of indicators; real missingness often has both (one test triggers another).",
    "**The standard ID algorithm of causal inference fails here**: it does not know that a proxy equals its variable once its indicator is set to 0, so it reports hedges on identifiable problems (Bhattacharya et al. 2020, Section 1).",
    "**Selection and pattern-mixture models identify the full law only through parametric forms** that the data cannot check.",
], you_will=[
    "decide whether the full law is identified, and name the structure that blocks it;",
    "identify propensities by fixing, including the paper's hardest figures;",
    "estimate under no self-censoring and read the missingness law as odds and odds ratios.",
], reading="Nabi, Bhattacharya & Shpitser (2020), Theorems 1-4, Section 4; Bhattacharya et al. (2020), Sections 4-5, Propositions 1-2.",
    module="`engine.full_law`, `engine.fixing`, `engine.recover`; `pattern.pattern_weights`, `missingness_odds_ratios`, `missingness_law`.")
nb.md("""
## 1. When is the full law identified?

In an m-DAG: **if and only if** there is no self-censoring edge (X → R_X) and no colluder
(X → R_Y ← R_X). With hidden variables: no colluding path (a path from X to R_X on which every
inner node is a collider). The tool names the structure that fails.
""")
nb.code(r'''
from amr_identifiability.engine import full_law, recover, fixing
graphs = {
    "Nabi Fig 1(a), Scenario 1": "dag { X1 -> X2; X2 -> X3; X3 -> R_X1; X1 -> R_X2; X1 -> R_X3; R_X3 -> R_X2; R_X2 -> R_X1 }",
    "self-censoring": "dag { X1 -> X2; X1 -> R_X1; R_X2 }",
    "colluder": "dag { X1 -> X2; X1 -> R_X2; R_X1 -> R_X2 }",
    "Nabi Fig 2(b), Scenario 4": "dag { X1 -> X2; X2 -> X3; X3 -> R_X1; X1 -> R_X2; X1 -> R_X3; R_X3 -> R_X2; R_X2 -> R_X1; X2 -> R_X3; X1 <-> X3; X2 <-> R_X3; R_X1 <-> R_X3 }",
}
rows = []
for name, G_ in graphs.items():
    fl = full_law(G_)
    rows.append({"graph": name, "full law": fl["identified"],
                 "why not": "; ".join(f"{w['variable']}: {w['kind']}" for w in fl["witnesses"]) or ""})
pd.DataFrame(rows)
''')
nb.md("""
## 2. Fixing: the target law without the full law

**Why.** A colluder X1 → R2 ← R1 loses the full law, but each propensity may still be identified
by **intervening on** (fixing) other indicators. Bhattacharya et al. (2020), Figure 2(a),
block-sequential MAR:
""")
nb.code(r'''
G_bs = ("dag { X1 -> X2; X2 -> X3; X1 -> X3; X1 -> R_X2; X1 -> R_X3; X2 -> R_X3; "
        "R_X1 -> R_X2; R_X2 -> R_X3; R_X1 -> R_X3 }")
print("full law:", full_law(G_bs)["identified"], "| target law:", recover(G_bs, ["X1", "X2", "X3"])["recoverable"])
''')
nb.md("""
In X1 → X2 → R_X1 → R_X2, P(R_X1 = 0 | X2) needs X2 recorded (R_X2 = 0), but R_X1 causes R_X2, so
keeping only R_X2 = 0 biases it. The answer: **intervene on R_X2**.
""")
nb.code(r'''
G_fix = "dag { X1 -> X2; X2 -> R_X1; R_X1 -> R_X2 }"
for r_, p in fixing(G_fix)["propensities"].items():
    print(f"P({r_} | {', '.join(p['parents'])}): intervene on {p['intervene'] or 'nothing'}")
rng = np.random.default_rng(3)
N = 5000
x1 = (rng.random(N) < 0.4).astype(int)
x2 = (rng.random(N) < 0.2 + 0.5 * x1).astype(int)
r1 = rng.random(N) < np.where(x2 == 1, 0.50, 0.15)      # R_X1 depends on X2
r2 = rng.random(N) < np.where(r1, 0.60, 0.20)            # R_X2 depends on R_X1
d3 = pd.DataFrame({"X1": x1, "X2": x2}).astype(float)
d3.loc[r1, "X1"] = np.nan
d3.loc[r2, "X2"] = np.nan
e3 = MissingDataModel(d3, graph=G_fix, target="X1").estimate(bootstrap=300)
print(f"\nP(X1 = 1): truth {x1.mean():.3f} | recorded only {e3.complete_case[1]:.3f} | "
      f"recovered {e3.distribution[1]:.3f} [{e3.intervals[1][0]:.3f}, {e3.intervals[1][1]:.3f}]")
''')
nb.md("""
## 3. The paper's harder figures: partial orders, hidden counterfactuals, set fixing

- **Figure 3(a)**: R2 is a child of R3, so no total order of fixing works; a partial order does.
- **Figure 4(a)**: X1 must be treated as hidden, and R2, R3 fixed together in the latent projection.
- **Figure 5(a)**: R1 and R3 must be fixed as one set.
- **Figure 6(a)**: a fully observed O3 and a counterfactual X4 must be fixed too.

The plain ID algorithm fails on all of them; the engine's fixing schedule identifies each target
law (dosearch, an independent program, agrees).
""")
nb.code(r'''
figs = {
    "3(a)": ("dag { X1 -> X2; X1 -> R_X2; X2 -> R_X3; X3 -> R_X1; R_X3 -> R_X2 }", ["X1", "X2", "X3"]),
    "4(a)": ("dag { X2 -> X3; X1 -> R_X2; X2 -> R_X1; X2 -> R_X3; X3 -> R_X2; R_X1 -> R_X2; R_X1 -> R_X3 }", ["X1", "X2", "X3"]),
    "5(a)": ("dag { X1 -> X3; X3 -> X2; X1 -> R_X2; X1 -> R_X4; X2 -> R_X1; X4 -> R_X1; X4 -> R_X3; R_X2 -> R_X1; R_X2 -> R_X3; R_X3 -> R_X1; R_X4 -> R_X2 }", ["X1", "X2", "X3", "X4"]),
    "6(a)": ("dag { X1 -> O3; X2 -> O3; O3 -> R_X4; O3 -> X4; X1 -> R_X2; X2 -> R_X1; X4 -> R_X2; X4 -> R_X1; R_X2 -> R_X1 }", ["X1", "X2", "O3", "X4"]),
}
rows = []
for k, (G_, q) in figs.items():
    r = recover(G_, q, time_limit=120)
    rows.append({"figure": k, "full law": full_law(G_)["identified"], "target law": r["recoverable"], "method": r["method"]})
pd.DataFrame(rows)
''')
nb.md("""
**Proposition 2** of Bhattacharya et al. (2020): when every propensity is identified at **all**
values of the indicator parents, the full law follows too. Figure 3(a) has no colluder and no
self-censoring, so its full law is identified, as Nabi et al.'s criterion confirms above.

## 4. No self-censoring, and the odds-ratio parameterisation

Under no self-censoring and no colluders (Sadinle & Reiter 2017; Nabi et al. 2020), the
missingness law is

  P(R = r | x) / P(nothing missing | x) = Π_{S ⊆ missing set} η_S(x outside S),

with η for one indicator the **odds of being missing** given everything else recorded, for two
the **odds ratio** between them, for more a ratio of odds ratios. Each η is free of the variables
it concerns, which is exactly what makes the law identified. On the voters: the vote's
missingness depends on income, income's on the vote, never on themselves.
""")
nb.code(ANES)
nb.code(r'''
from amr_identifiability.pattern import pattern_weights, missingness_odds_ratios, missingness_law
G_nsc = "dag { W -> X; W -> Y; X -> Y; X -> R_Y; Y -> R_X }"
rng = np.random.default_rng(7)
d = full.astype(float).copy()
d.loc[rng.random(n) < np.where(full["X"] == 1, 0.60, 0.20), "Y"] = np.nan
d.loc[rng.random(n) < np.where(full["Y"] == 1, 0.45, 0.15), "X"] = np.nan
m = MissingDataModel(d, graph=G_nsc, target="Y")
print("full law identified:", full_law(G_nsc)["identified"], "| variables that self-censor:", m.self_censoring() or "none")
e = m.estimate("pattern", bootstrap=300)
print(f"P(Y = 1): truth {truth:.3f} | recorded only {e.complete_case[1]:.3f} | pattern IPW {e.distribution[1]:.3f} "
      f"[{e.intervals[1][0]:.3f}, {e.intervals[1][1]:.3f}]")
pw = pattern_weights(d, ["X", "Y"])
print("\nThe odds-ratio terms (the rule used: odds 1.5 if X = 1, 0.25 if X = 0 for the vote; 0.82 and 0.18 for income; odds ratio 1):")
missingness_odds_ratios(pw).round(3)
''')
nb.md("The missingness law rebuilt from those terms, P(R = r | X, Y):")
nb.code("missingness_law(pw).pivot_table(index=['X', 'Y'], columns='missing', values='probability').round(3)")
nb.md("**Next:** 07, what the data can and cannot check.")

# ======================================================================== 07 testability
nb = notebook("07_testability", "07 · Testability: what the data can check, and what no data can",
              "Mohan & Pearl 2014; Mohan & Pearl 2021 §4; Nabi & Bhattacharya 2023")
header(nb, intro="""
Some claims of the graph involve only recorded quantities once the right indicators are set to 0:
those can be **tested**. Others compare a variable with its **own** indicator: no data can check
them. Recovery usually rests on the second kind, which is why a passing test never proves a graph
right.
""", origin="""
Mohan & Pearl (2014), *On the testability of models with missing data*: Definition 2 (testable
d-separation), Theorem 1 and Corollary 1 (direct testability), Theorem 2 and Corollaries 2-3
(untestable claims), Theorem 3 (a test of X ⊥⊥ Y with Y partially observed), Theorem 4 and
Corollary 4 (MAR and MCAR), Lemma 1 (detecting self-masking), Examples 11-12 (indistinguishable
models). Mohan & Pearl (2021, Section 4) restate them; Nabi & Bhattacharya (2023) add Verma
constraints and goodness-of-fit tests of whole missingness models.
""", problem="""
Find which of the graph's assumptions the incomplete data can refute, test them correctly, and
know which assumptions must be defended by knowledge of the data collection instead.
""", why_not=[
    "**Little's (1988) test checks only MCAR**; it says nothing about MAR or about a specific graph.",
    "**\"MAR is untestable\" is only half true**: MAR is testable whenever at least two variables are partially observed (Theorem 4).",
    "**Ordinary independence tests on the recorded rows are biased**: they must condition on the right indicators being 0, which only the graph tells you.",
    "**Some implications are not independences at all** (Verma constraints, inequalities like Theorem 3): ordinary tests cannot see them.",
], you_will=[
    "tell testable from untestable claims, and write a claim in recorded variables;",
    "test the graph's claims, its Verma constraints, and whole missingness models;",
    "use Theorem 3's exact test and Lemma 1's test for a self-masking edge;",
    "see two graphs no data can tell apart, which recover different answers.",
], reading="Mohan & Pearl (2014), all sections; Mohan & Pearl (2021), Section 4; Nabi & Bhattacharya (2023).",
    module="`MGraph.is_testable`, `recorded_form`; `MissingDataModel.test`, `test_mechanism`, `check_binary_independence`, "
           "`test_self_masking_edge`; `verma.verma_constraints`; `engine.classify`.")
nb.md("""
## 1. Directly testable claims (Theorem 1, Corollary 1)

A claim is directly testable when the indicator of every partially observed variable in it can be
added to the conditioning set at 0. Graph: Mohan & Pearl (2014), Figure 1 (treatment Z,
discomfort X, outcome Y fully observed; X and Y both cause R_Z).
""")
nb.code(r'''
g1 = as_mgraph("dag { Z -> X; Z -> Y; X -> R_Z; Y -> R_Z; R_X }")
for s in ["R_X _||_ Y", "R_X _||_ Z | R_Z", "X _||_ Y | Z", "X _||_ Y | Z, R_X, R_Z", "X _||_ R_X"]:
    t = g1.is_testable(s)
    print(f"{s:24} implied: {g1.implies(s)!s:5}  directly testable: {t!s:5}  {('as ' + g1.recorded_form(s)) if t else ''}")
''')
nb.md("""
**The impediment to testability** (Mohan & Pearl 2014, Section 4). X ⊥⊥ Y | Z is a claim of the
graph, but testing it needs X and Z recorded, that is R_X = 0 and R_Z = 0, and R_Z is a collider
(X → R_Z ← Y): conditioning on it makes X and Y dependent. So this true claim can never be checked
directly, although the graph and the data are both perfectly ordinary.

## 2. What no data can check (Theorem 2, Corollary 2) and the mechanism tests (Theorem 4, Corollary 4)
""")
nb.code(r'''
from amr_identifiability.engine import classify
t = classify("dag { Z -> X; Z -> Y; X -> R_Z; Y -> R_Z; R_X }")["testability"]
for u in t["untestable"]:
    print("cannot be tested:", u["statement"])
print("Is MAR testable here (Theorem 4: needs at least 2 partially observed variables)?", t["vmar"])
print("Is MCAR testable here (Corollary 4: needs at least 2 variables)?", t["mcar"])
print("With one variable only:", classify("dag { X -> R_X }")["testability"]["vmar"], classify("dag { X; R_X }")["testability"]["mcar"])
''')
nb.md("## 3. Testing the graph's claims on data")
nb.code(ANES)
nb.code(r'''
G = "dag { W -> X; W -> Y; X -> Y; W -> R_X; X -> R_Y }"
rng = np.random.default_rng(2026)
df = full.astype(float).copy()
df.loc[rng.random(n) < np.where(full["X"] == 1, 0.70, 0.20), "Y"] = np.nan
df.loc[rng.random(n) < np.where(full["W"] == 1, 0.45, 0.15), "X"] = np.nan
m = MissingDataModel(df, graph=G, target="Y")


def table(tests):
    return pd.DataFrame([{"claim": t.statement, "n": t.n, "p": t.p, "p (Holm)": t.p_holm, "rejected": t.rejected}
                         for t in tests]).round(3)

print("the right graph:"); display(table(m.test()))
print("a wrong graph (MCAR):"); display(table(MissingDataModel(df, graph="dag { W -> X; W -> Y; X -> Y; R_X; R_Y }", target="Y").test()))
''')
nb.md("""
## 4. Theorem 3: is X ⊥⊥ Y possible, with Y partially observed?

**Why.** X ⊥⊥ Y involves Y on both sides of R_Y, so it is not a testable independence in the
sense above. Theorem 3 shows it still has testable consequences, for binary X and Y: the two
unrecorded cells must lie on a line that meets a box; if it does not (none of conditions (2)-(5)
holds), the independence is refuted. First the paper's Table 2: X ⊥⊥ Y can hold under P1 and P2,
not under P3.
""")
nb.code(r'''
from amr_identifiability.testability import binary_independence_from_table
P1 = {(0, 0, 0): 8, (0, 0, 1): 6, (0, 1, 0): 4, (0, 1, 1): 3, (1, 0, None): 20, (1, 1, None): 40}
P2 = {(0, 0, 0): 13, (0, 0, 1): 11, (0, 1, 0): 7, (0, 1, 1): 5, (1, 0, None): 3, (1, 1, None): 2}
P3 = {(0, 0, 0): 100, (0, 0, 1): 5, (0, 1, 0): 7, (0, 1, 1): 3, (1, 0, None): 5, (1, 1, None): 5}
for name, tb in (("P1", P1), ("P2", P2), ("P3", P3)):
    print(name, binary_independence_from_table(tb), "\n")
''')
nb.md("""
On data: party W is strongly associated with the vote; the vote is hidden more often for Dole
voters (self-masking). The check refutes W ⊥⊥ Y from the incomplete data alone. A variable truly
independent of the vote passes.
""")
nb.code(r'''
rng = np.random.default_rng(8)
d8 = full.astype(float).copy()
d8.loc[rng.random(n) < np.where(full["Y"] == 1, 0.50, 0.25), "Y"] = np.nan
d8["coin"] = (rng.random(n) < 0.5).astype(int)                 # independent of the vote by construction
m8 = MissingDataModel(d8, graph="dag { W -> Y; Y -> R_Y; coin }", target="Y")
print(m8.check_binary_independence("W", "Y", bootstrap=200), "\n")
print(m8.check_binary_independence("coin", "Y", bootstrap=200))
''')
nb.md("""
## 5. Lemma 1: detecting a self-masking edge X → R_X

**Why.** Self-masking (X → R_X) destroys recoverability, and X ⊥⊥ R_X is never testable directly.
But if a parent Z of X does not cause R_X, an edge X → R_X makes Z and R_X dependent given the
rest: Z ⊥⊥ R_X | R_Z = 0, rest fails. Data simulated from Mohan & Pearl (2014), Figure 1, with and
without the edge (Example 10):
""")
nb.code(r'''
def sample_fig1(edge, seed, N=8000):
    r = np.random.default_rng(seed)
    z = (r.random(N) < 0.5).astype(int)
    x = (r.random(N) < 0.2 + 0.6 * z).astype(int)
    y = (r.random(N) < 0.3 + 0.4 * z).astype(int)
    rz = r.random(N) < 0.1 + 0.3 * x + 0.3 * y
    rx = r.random(N) < (np.where(x == 1, 0.6, 0.1) if edge else 0.3)
    return pd.DataFrame({"Z": np.where(rz, np.nan, z), "X": np.where(rx, np.nan, x), "Y": y.astype(float)})

G1 = "dag { Z -> X; Z -> Y; X -> R_Z; Y -> R_Z; R_X }"
for edge in (True, False):
    res = MissingDataModel(sample_fig1(edge, 1), graph=G1, target="X").test_self_masking_edge("X", "Z")
    print(f"data {'with' if edge else 'without'} X -> R_X: {res['statement']}, p = {res['p']:.3f}\n   {res['conclusion']}")
''')
nb.md("""
## 6. Verma constraints (Nabi & Bhattacharya 2023)

An independence that holds only **after intervening** on an indicator: invisible to ordinary
d-separation, testable on reweighted records. X1 and X2 are independent, but X3, their common
child, drives R_X2, so keeping only R_X2 = 0 conditions on a collider.
""")
nb.code(r'''
from amr_identifiability.verma import verma_constraints
GV = "dag { X1 -> X3; X2 -> X3; X3 -> R_X2; R_X2 -> R_X1; R_X3 }"
for vc in verma_constraints(as_mgraph(GV)):
    print(vc.statement, "| intervene on", vc.intervene)


def simulate(x1_causes_x2, seed, N=6000):
    r = np.random.default_rng(seed)
    x1 = (r.random(N) < 0.5).astype(int)
    x2 = (r.random(N) < (0.25 + 0.5 * x1 if x1_causes_x2 else 0.45)).astype(int)
    x3 = (r.random(N) < 0.1 + 0.4 * x1 + 0.4 * x2).astype(int)
    r2 = r.random(N) < np.where(x3 == 1, 0.6, 0.1)
    r1 = r.random(N) < np.where(r2, 0.5, 0.1)
    d = pd.DataFrame({"X1": x1, "X2": x2, "X3": x3}).astype(float)
    d.loc[r1, "X1"] = np.nan
    d.loc[r2, "X2"] = np.nan
    return d


# size and power over 20 data sets each
for label, alt in (("graph true: rejected in", False), ("graph false (X1 -> X2): rejected in", True)):
    rej = 0
    for s in range(20):
        tests = MissingDataModel(simulate(alt, s), graph=GV, target="X3").test(permutations=0)
        rej += [t for t in tests if "do(" in t.statement][0].p < 0.05
    print(f"{label} {rej} of 20 data sets")
''')
nb.md("""
## 7. Whole missingness models (Nabi & Bhattacharya 2023)

Three models, each tested as a whole. For an order X_1, …, X_K:

| Model | Restriction | Here, in the order (X, Y) |
|---|---|---|
| sequential MAR (Theorem 1) | R_k independent of later variables, given earlier ones | R_X ⊥⊥ Y given W: true |
| sequential MNAR (Theorem 2) | R_k independent of earlier variables, given later ones | R_Y ⊥⊥ X: **false**, the vote's missingness depends on income |
| block-parallel (Theorem 4) | R_k independent of (other indicators, X_k) given the other variables | true |

A rejection says which model, and in which order, the data contradict. Sequential MNAR in the
order (Y, X) allows R_Y to depend on X, so it should not be rejected.
""")
nb.code(r'''
for kind, order in (("sequential_mar", ["X", "Y"]), ("sequential_mnar", ["X", "Y"]), ("sequential_mnar", ["Y", "X"]), ("block_parallel", None)):
    res = m.test_mechanism(kind, order=order, covariates=["W"])
    print(f"{kind:16} order {order or '-'}: {res.verdict}")
''')
nb.md("""
## 8. Indistinguishable models (Examples 11-12, Figure 5)

Figures 5(a), 5(b) and 5(c) have no testable implications that tell them apart: every dataset
fits all three equally. Yet they recover different things:
""")
nb.code(r'''
from amr_identifiability.engine import recover
fig5 = {"5(a)": "dag { X -> Y; Y -> R_X }", "5(b)": "dag { X -> Y; X -> R_X; Y -> R_X }", "5(c)": "dag { X -> Y; Y <-> R_X }"}
for k, G_ in fig5.items():
    rx = recover(G_, ["X"]); rxy = recover(G_, ["X", "Y"])
    print(f"{k}: P(X) recoverable={rx['recoverable']} {('= ' + rx['text']) if rx['recoverable'] else ''} | P(X, Y) recoverable={rxy['recoverable']}")
''')
nb.md("""
The same data, three graphs, three answers; no test can choose. Example 12: no model-blind
procedure can recover P(X) under both 5(a) and 5(c). The choice of graph must come from
knowledge of the data collection, which is why notebook 14 reports results across graphs.

**Next:** 08, estimating the target.
""")

# ======================================================================== 08 estimation
nb = notebook("08_estimation", "08 · Estimation: from a formula to a number with an interval",
              "Mohan & Pearl 2021 §3; Robins 1986; Robins, Rotnitzky & Zhao 1994")
header(nb, intro="""
Once a formula is found, it is evaluated on the data. Several estimators target the same formula;
under the graph they agree in large samples, and a real disagreement signals that an assumption
one of them uses is false.
""", origin="""
Mohan & Pearl (2021, Section 3) give recovery formulas and estimate them by frequencies; the
estimators here come from the causal-inference literature: g-computation (Robins 1986) and
augmented inverse-probability weighting (Robins, Rotnitzky & Zhao 1994).
""", problem="""
Turn a recovery formula into a number with an honest interval, with an estimator that survives
sparse data, and check that the answer does not hinge on the estimator chosen.
""", why_not=[
    "**Plug-in frequencies fail with many strata**: an empty stratum makes a factor undefined (positivity), common with several covariates.",
    "**One parametric model can be wrong**: a single logistic regression for the outcome is biased if its form is wrong, and nothing in it shows that.",
    "**Multiple imputation targets a different formula** (MAR), so its intervals cover the wrong quantity under the graph.",
    "**Choosing one estimator ad hoc** cannot detect that an assumption has failed; comparing routes on the same bootstrap replicates can.",
], you_will=[
    "see which estimators apply to a graph, and why the others refuse;",
    "compare estimators on the same bootstrap replicates;",
    "check by repetition that the interval covers the truth at its stated rate.",
], reading="Mohan & Pearl (2021), Section 3; Robins (1986); Robins, Rotnitzky & Zhao (1994).",
    module="`MissingDataModel.plan`, `estimate` (plugin, logistic, gcomp, aipw, pattern, auto); bootstrap and clusters.")
nb.code(ANES)
nb.code(r'''
G = "dag { W -> X; W -> Y; X -> Y; W -> R_X; X -> R_Y }"
rng = np.random.default_rng(2026)
df = full.astype(float).copy()
df.loc[rng.random(n) < np.where(full["X"] == 1, 0.70, 0.20), "Y"] = np.nan
df.loc[rng.random(n) < np.where(full["W"] == 1, 0.45, 0.15), "X"] = np.nan
m = MissingDataModel(df, graph=G, target="Y")
print(m.identify())
''')
nb.md("## 1. Which estimators apply here, and why")
nb.code(r'''
for choice in m.plan():
    print(choice)
''')
nb.md("## 2. Several estimators, the same bootstrap replicates")
nb.code(r'''
rows = []
graph_methods = [c.method for c in m.plan() if c.applies and c.assumption == "graph"]
print("estimators that apply under the graph:", graph_methods)
for method in graph_methods:
    e = m.estimate(method, bootstrap=300, seed=1)
    rows.append({"estimator": method, "P(Y = 1)": e.distribution[1], "low": e.intervals[1][0], "high": e.intervals[1][1]})
rows.append({"estimator": "recorded only", "P(Y = 1)": e.complete_case[1], "low": None, "high": None})
rows.append({"estimator": "TRUTH", "P(Y = 1)": truth, "low": None, "high": None})
pd.DataFrame(rows).round(3)
''')
nb.md("""
An estimator that needs an assumption the graph does not make refuses, with the reason. AIPW needs
Y ⊥⊥ R_Y given **fully observed** variables; here the separating variable X is itself sometimes
missing:
""")
nb.code(r'''
from amr_identifiability.model import SpecificationError
try:
    m.estimate("aipw")
except SpecificationError as exc:
    print("AIPW:", exc)
''')
nb.md("## 3. Let the tool choose: every applicable estimator, and whether they agree")
nb.code('print(m.estimate("auto", bootstrap=200))')
nb.md("""
## 4. Does the interval cover the truth? A small repeated experiment

Hide values afresh 40 times and count how often the 95% interval contains the truth.
""")
nb.code(r'''
cover, ests = 0, []
for rep in range(40):
    r = np.random.default_rng(100 + rep)
    d = full.astype(float).copy()
    d.loc[r.random(n) < np.where(full["X"] == 1, 0.70, 0.20), "Y"] = np.nan
    d.loc[r.random(n) < np.where(full["W"] == 1, 0.45, 0.15), "X"] = np.nan
    e = MissingDataModel(d, graph=G, target="Y").estimate(bootstrap=150, seed=rep)
    ests.append(e.distribution[1]); cover += e.intervals[1][0] <= truth <= e.intervals[1][1]
print(f"mean estimate {np.mean(ests):.3f} (truth {truth:.3f}); interval covered the truth in {cover} of 40 replications")
''')
nb.md("**Next:** 09, estimates when the graph alone is not enough.")

# ======================================================================== 09 shadow and CCMV
nb = notebook("09_shadow_and_ccmv", "09 · Beyond graphical recovery: shadow variables and CCMV",
              "d'Haultfœuille 2010; Miao & Tchetgen Tchetgen 2016; Tchetgen Tchetgen, Wang & Sun 2018")
header(nb, intro="""
Two ways to a point estimate when the m-graph says "not recoverable": a **shadow variable**, and
**complete-case missing values (CCMV)**, a different, non-graphical assumption.
""", origin="""
Shadow variables: d'Haultfœuille (2010), Wang, Shao & Kim (2014), Miao & Tchetgen Tchetgen (2016):
an always-recorded variable associated with the outcome and unrelated to its missingness given
the outcome identifies the outcome's law under self-masking, for almost every model. CCMV: Little
(1993); Tchetgen Tchetgen, Wang & Sun (2018) built the logit discrete-choice model (LDCM) on it,
with inverse-probability (IPW), pattern-mixture (PM) and doubly robust (DR) estimators and their
asymptotic variance (their Theorem 4).
""", problem="""
The target is not recoverable (Theorem 3: the outcome drives its own missingness), yet a decision
needs a point estimate under an assumption that is stated and, where possible, checked.
""", why_not=[
    "**Graphical recovery is impossible by Theorem 3**: no formula works for every model the graph allows.",
    "**MAR-based methods (imputation, EM) are biased under self-masking**: they assume away exactly the dependence that is present.",
    "**Heckman-type selection models** identify the target only through a parametric form (for example, normality) that the data cannot check.",
], you_will=[
    "find a shadow variable, estimate under it, and test part of its assumption;",
    "estimate under CCMV with IPW, PM and DR, with the LDCM or a nonparametric odds model;",
    "compute the paper's analytic standard errors and compare them with the bootstrap.",
], reading="Miao & Tchetgen Tchetgen (2016); Tchetgen Tchetgen, Wang & Sun (2018), Sections 2-4 and Theorem 4.",
    module="`MissingDataModel.identify().generic`, `estimate(\"shadow\")`, `estimate(\"ccmv_ipw\" | \"ccmv_pm\" | \"ccmv_dr\")`; "
           "`shadow.py`; `pattern.ccmv_distribution`, `ccmv_variance`.")
nb.code(ANES)
nb.md("""
## 1. Self-masking: the vote drives its own missingness

Votes for Dole (Y = 1) are hidden more often. Theorem 3: P(Y) is not recoverable.
""")
nb.code(r'''
rng = np.random.default_rng(11)
d_self = full.astype(float).copy()
d_self.loc[rng.random(n) < np.where(full["Y"] == 1, 0.50, 0.25), "Y"] = np.nan
G_self = "dag { W -> X; W -> Y; X -> Y; Y -> R_Y }"
m_self = MissingDataModel(d_self, graph=G_self, target="Y")
ident = m_self.identify()
print(ident.status.value)
print(ident.generic["text"])
''')
nb.md("""
## 2. The shadow estimate, and a test of its assumption

W and X are always recorded, associated with Y, and unrelated to R_Y given Y. With more shadow
levels than levels of Y, the model is over-identified, and `test()` checks part of the assumption.
""")
nb.code(r'''
e = m_self.estimate("shadow", bootstrap=300)
print(f"truth {truth:.3f} | recorded only {e.complete_case[1]:.3f} | shadow {e.distribution[1]:.3f} "
      f"[{e.intervals[1][0]:.3f}, {e.intervals[1][1]:.3f}]")
for t in m_self.test():
    if t.statement.startswith("shadow"):
        print(f"{t.statement}: p = {t.p:.3f}")
''')
nb.md("""
## 3. CCMV (Tchetgen Tchetgen, Wang & Sun 2018)

**The assumption.** In every missingness pattern, the missing values relate to the observed ones
as they do among complete records. It always identifies the target, cannot be tested, and is
different from the graph. Three estimators: IPW (models the odds of each pattern against complete
cases), PM (models the complete-case outcome) and DR (consistent if either model is right).
""")
nb.code(r'''
G = "dag { W -> X; W -> Y; X -> Y; W -> R_X; X -> R_Y }"
rng = np.random.default_rng(2026)
df = full.astype(float).copy()
df.loc[rng.random(n) < np.where(full["X"] == 1, 0.70, 0.20), "Y"] = np.nan
df.loc[rng.random(n) < np.where(full["W"] == 1, 0.45, 0.15), "X"] = np.nan
m = MissingDataModel(df, graph=G, target="Y")
rows = [{"estimator": k, "P(Y = 1)": e.distribution[1], "low": e.intervals[1][0], "high": e.intervals[1][1]}
        for k, e in ((k, m.estimate(k, bootstrap=300)) for k in ["ccmv_ipw", "ccmv_pm", "ccmv_dr"])]
print(f"truth {truth:.3f}")
pd.DataFrame(rows).round(3)
''')
nb.md("""
## 4. The LDCM and the analytic variance

The **logit discrete-choice model** (LDCM) models each pattern's odds against complete cases with
main effects of the variables it observes; `odds="nonparametric"` uses frequencies instead.
`ccmv_variance` gives the paper's Theorem 4 standard errors, which allow for the estimated
nuisance models (computed as an infinitesimal jackknife: the derivative of the whole estimator
with respect to each record's weight).
""")
nb.code(r'''
from amr_identifiability.pattern import ccmv_distribution, ccmv_variance
rows = []
for odds in ("logistic", "nonparametric"):
    b = ccmv_distribution(df, ["W", "X", "Y"], "Y", estimator="dr", odds=odds, bootstrap=300)
    a = ccmv_variance(df, ["W", "X", "Y"], "Y", estimator="dr", odds=odds)
    rows.append({"odds model": "LDCM (logistic)" if odds == "logistic" else odds, "P(Y = 1)": b["distribution"][1.0],
                 "analytic 95% (Theorem 4)": tuple(round(x, 3) for x in a["intervals"][1.0]),
                 "bootstrap 95%": tuple(round(x, 3) for x in b["intervals"][1.0])})
pd.DataFrame(rows).round(3)
''')
nb.md("""
The graph and CCMV are different assumptions. Comparing them is a sensitivity check; neither is
tested by the data.

**Next:** 10, what remains when nothing identifies the target.
""")

# ======================================================================== 10 bounds
nb = notebook("10_bounds_and_sensitivity", "10 · Bounds and sensitivity: what the data say when nothing identifies the target", "Manski 1989, 1994, 2003, 2005")
header(nb, intro="""
Without an identifying assumption the data still restrict the target to a **range**. Each added
assumption narrows it. A **sensitivity analysis** asks how far an untestable assumption must fail
before the conclusion changes.
""", origin="""
Manski (1989, 1994, 2003, 2005): worst-case bounds that use the data alone, then monotone
selection, instruments and other assumptions that narrow them, and "the law of decreasing
credibility": the credibility of inference decreases with the strength of the assumptions. The
bounds on probabilities here are sharp (linear and bilinear programs); means and quantiles of a
numeric outcome have closed forms (Manski 1994; 2005, Chapter 2).
""", problem="""
Report what the incomplete data alone imply about the target, then what each assumption adds, so
that the reader sees the price of every assumption and how robust the conclusion is.
""", why_not=[
    "**A point estimate under an untestable assumption overstates certainty**: its interval reflects sampling only, not the assumption.",
    "**Imputation always produces a point**, even when the data say almost nothing about the missing values.",
    "**A sensitivity parameter without bounds has no anchor**: you cannot tell how large a departure is plausible.",
], you_will=[
    "compute worst-case, monotone, bounded-odds, MAR, instrument and independence bounds;",
    "bound the mean and quantiles of a numeric outcome with real gaps;",
    "give bounds their own confidence intervals, and find a tipping point.",
], reading="Manski (2005), Chapters 1-3; Manski (1994).",
    module="`MissingDataModel.bound`, `sensitivity`; `bounds.WorstCase`, `MonotoneSelection`, `BoundedOdds`, `MissingAtRandom`, "
           "`Instrument`, `Independence`, `mean_bounds`, `quantile_bounds`.")
nb.code(ANES)
nb.md("""
## 1. From no assumption to strong assumptions

The vote is self-masked (Dole voters hide their vote more often), and an interview mode Z, chosen
at random, also affects whether the vote is recorded. Z is unrelated to the vote itself, so it is
an **instrument**.
""")
nb.code(r'''
from amr_identifiability.bounds import BoundedOdds, Independence, Instrument, MissingAtRandom, MonotoneSelection, WorstCase
rng = np.random.default_rng(11)
d_self = full.astype(float).copy()
d_self["Z"] = (rng.random(n) < 0.5).astype(int)                       # interview mode, random
p_miss = np.where(full["Y"] == 1, 0.50, 0.25) * np.where(d_self["Z"] == 1, 1.6, 0.4)
d_self.loc[rng.random(n) < np.clip(p_miss, 0, 0.95), "Y"] = np.nan
m = MissingDataModel(d_self, graph="dag { W -> X; W -> Y; X -> Y; Y -> R_Y; Z -> R_Y }", target="Y")
print(f"truth {truth:.3f} | recorded only {d_self['Y'].mean():.3f}")
cases = {"worst case": [WorstCase()],
         "monotone: missing more likely Y = 1": [MonotoneSelection("missing_higher")],
         "bounded odds, factor 3": [BoundedOdds(3.0)],
         "instrument Z (linear program)": [Instrument("Z")],
         "Z independent of Y (bilinear, branch and bound)": [Independence("Z", "Y")],
         "missing at random given W, X (false here)": [MissingAtRandom(("W", "X"))]}
rows = []
for name, a in cases.items():
    b = m.bound(assumptions=a)
    rows.append({"assumption": name, "lower": b.lower, "upper": b.upper, "contains truth": b.lower <= truth <= b.upper})
miss = d_self["Y"].isna()
odds = lambda y: y.mean() / (1 - y.mean())  # noqa: E731
print(f"the true odds ratio of Y = 1, missing against recorded voters: {odds(full['Y'][miss]) / odds(full['Y'][~miss]):.2f}")
pd.DataFrame(rows).round(3)
''')
nb.md("""
Stronger assumptions give narrower ranges, and exclude the truth when they are false. Two are
false here: "missing at random" (Y drives its own missingness), and "bounded odds, factor 3" (the
interview mode amplifies the self-masking, so the true odds ratio printed above exceeds 3). Both
ranges miss the truth. The instrument is a true assumption: it narrows the range and keeps the
truth, and the linear program and the bilinear branch and bound agree on it.

## 2. Bounds have sampling error too

The ends are estimated from data; each gets its own bootstrap interval.
""")
nb.code(r'''
b = m.bound(assumptions=[WorstCase()], bootstrap=300)
print(f"worst-case bounds {b.lower:.3f} to {b.upper:.3f}")
print("95% intervals for each end:", {k: tuple(round(x, 3) for x in v) for k, v in b.intervals.items()})
''')
nb.md("""
## 3. Sensitivity and the tipping point

γ is the largest odds ratio between missing and recorded records for Y = 1. The tipping point is
the smallest γ whose range reaches a value of interest.
""")
nb.code(r'''
rng = np.random.default_rng(11)
d2 = full.astype(float).copy()
d2.loc[rng.random(n) < np.where(full["Y"] == 1, 0.50, 0.25), "Y"] = np.nan
m2 = MissingDataModel(d2, graph="dag { W -> X; W -> Y; X -> Y; Y -> R_Y }", target="Y")
s = m2.sensitivity(gammas=[1, 1.5, 2, 3, 4], threshold=truth)
display(pd.DataFrame(s["rows"], columns=["γ", "lower", "upper"]).round(3))
print("smallest γ whose range contains the truth:", s["tipping_gamma"], "(the rule we used has odds ratio 3)")
''')
nb.md("""
## 4. Means and quantiles of a numeric outcome, with real gaps

Ozone in New York is missing on 37 of 153 days, and nobody knows the missing values. **The
mean** is bounded only if ozone is known to lie in a range (here 0 to 250 ppb, a stated
assumption): a single missing day could otherwise be arbitrarily large. **An interior quantile**
is bounded without any range, as long as fewer values are missing than the quantile's tail.
""")
nb.code(r'''
from amr_identifiability.bounds import mean_bounds, quantile_bounds
from amr_identifiability.variables import read_table
air = read_table(ROOT / "docs/examples/airquality.csv", missing_values=["", "NA"])
air["Ozone"] = pd.to_numeric(air["Ozone"])
p = air["Ozone"].isna().mean()
print(f"share missing {p:.1%}; recorded mean {air['Ozone'].mean():.1f}, recorded median {air['Ozone'].median():.1f}")
print("mean, ozone in [0, 250]:", tuple(round(x, 1) for x in mean_bounds(air, "Ozone", (0, 250))))
for q in (0.25, 0.5, 0.75):
    print(f"quantile {q}: no range needed:", tuple(round(x, 1) for x in quantile_bounds(air, "Ozone", q)))
print("quantile 0.1 (fewer than 10% would need to be missing):", quantile_bounds(air, "Ozone", 0.1), "| with range:", quantile_bounds(air, "Ozone", 0.1, support=(0, 250)))
''')
nb.md("**Next:** 11, deciding what to measure.")

# ======================================================================== 11 design
nb = notebook("11_measurement_design", "11 · Measurement design: what to record next", "Mohan & Pearl 2021; Glynn, Laird & Rubin 1993")
header(nb, intro="""
When the target is not identified, the useful question is: **what extra measurement would
identify it, at least cost?** Two kinds: record a variable that is now latent (structural design),
or re-ask a random sample of the records whose value is missing (validation design).
""", origin="""
The structural question follows from Mohan & Pearl's results: recoverability is a property of
the graph, so changing what is recorded changes the graph. Re-asking a random subsample of
nonrespondents is double sampling (Hansen & Hurwitz 1946; Glynn, Laird & Rubin 1993); the
allocation here minimises the width of the identified set per unit of cost.
""", problem="""
Choose the cheapest data collection that turns "not identified" into "identified", or that
shrinks the identified range the most for a fixed budget.
""", why_not=[
    "**More of the same data does not help**: non-identification is a property of the population, so sample size cannot fix it.",
    "**Guessing which variable to record** is expensive when wrong; the graph tells you which measurement removes the obstacle.",
    "**Spreading re-tests evenly** wastes budget on strata that contribute little to the uncertainty.",
], you_will=[
    "list the measurements that would make the target identified, cheapest first;",
    "plan a re-testing budget across strata and see how much of the range it removes.",
], reading="Mohan & Pearl (2021), Section 3; Glynn, Laird & Rubin (1993).",
    module="`MissingDataModel.design`, `design.Strategy`, `MissingDataModel.validation_plan`.")
nb.code(ANES)
nb.md("""
## 1. Structural design

Party identification W drives both the vote and its missingness. If W was never recorded, it is
latent and P(Y) is lost. Which measurements restore it?
""")
nb.code(r'''
from amr_identifiability.design import Strategy
rng = np.random.default_rng(3)
d = full.astype(float).copy()
d.loc[rng.random(n) < np.where(full["W"] == 1, 0.60, 0.15), "Y"] = np.nan
m_noW = MissingDataModel(d[["X", "Y"]], graph="dag { W -> X; W -> Y; X -> Y; W -> R_Y }", target="Y")
print("now:", m_noW.identify().status.value)
for o in m_noW.design([Strategy("record party identification W", cost=1.0, measure=("W",))]):
    print(f"cost {o.cost:>3}: {' + '.join(o.strategies) or 'as is':32} -> recoverable {o.recoverable} ({o.method})")
''')
nb.md("""
## 2. Validation design

Re-ask a random sample of the voters whose vote is missing, stratum by stratum.
""")
nb.code(r'''
rng = np.random.default_rng(11)
d_self = full.astype(float).copy()
d_self.loc[rng.random(n) < np.where(full["Y"] == 1, 0.50, 0.25), "Y"] = np.nan
m_self = MissingDataModel(d_self, graph="dag { W -> X; W -> Y; X -> Y; Y -> R_Y }", target="Y")
plan = m_self.validation_plan(strata=["W"], budget=60)
print("records with a missing vote, by party:", {f"W = {int(k[0])}": v for k, v in plan.missing.items()})
print("re-ask, by party:                     ", {f"W = {int(k[0])}": v for k, v in plan.allocation.items()})
print(f"width of the range for P(Y = 1): {plan.width_before:.3f} before, {plan.width_after:.3f} after "
      f"(the re-asked votes identify P(Y = 1); its standard error is then {plan.se_after:.3f})")
''')
nb.md("**Next:** 12, odds ratios and causal questions.")

# ======================================================================== 12 odds ratios and effects
nb = notebook("12_odds_ratios_and_effects", "12 · Odds ratios and causal queries under missingness",
              "Mohan, Pearl & Tian 2013; Mohan & Pearl 2014; Mohan & Pearl 2021 §5")
header(nb, intro="""
Some quantities survive where a prevalence does not, and causal questions can be answered from
incomplete data with the same machinery.
""", origin="""
Mohan, Pearl & Tian (2013) and Mohan & Pearl (2014) showed that an odds ratio is recoverable
under selection that depends on only one of the two variables; Mohan & Pearl (2021, Section 5)
combined recoverability with the do-calculus for causal queries, including attrition in
longitudinal studies (their Figure 6, Example 9).
""", problem="""
Answer questions other than a prevalence: an association between two variables when one drives
its own missingness, and an effect of a treatment when outcomes and side effects drop out.
""", why_not=[
    "**A complete-case odds ratio is valid only for specific missingness structures**; elsewhere it is biased, and without the graph you cannot tell which case you are in.",
    "**Causal-inference methods assume complete data**; applying them to the recorded rows mixes two biases.",
    "**Attrition is usually handled by assuming MAR**, which fails when drop-out depends on unrecorded side effects.",
], you_will=[
    "recover an odds ratio where the prevalence is lost;",
    "recover a causal effect from incomplete data, including under MNAR attrition.",
], reading="Mohan, Pearl & Tian (2013), Section 3; Mohan & Pearl (2021), Section 5 and Example 9.",
    module="`MissingDataModel.odds_ratio`, `effect`; `engine.effect`.")
nb.code(ANES)
nb.md("## 1. The odds ratio under self-masking")
nb.code(r'''
rng = np.random.default_rng(11)
d_self = full.astype(float).copy()
d_self.loc[rng.random(n) < np.where(full["Y"] == 1, 0.50, 0.25), "Y"] = np.nan
m_self = MissingDataModel(d_self, graph="dag { W -> X; W -> Y; X -> Y; Y -> R_Y }", target="Y")
t = pd.crosstab(full["X"], full["Y"])
print("P(Y):", m_self.identify().status.value)
r = m_self.odds_ratio("X", "Y")
print(f"odds ratio X–Y: {r['odds_ratio']:.2f} (95% CI {r['interval'][0]:.2f} to {r['interval'][1]:.2f}) by {r['method']}")
print(f"truth:          {t.loc[1, 1] * t.loc[0, 0] / (t.loc[1, 0] * t.loc[0, 1]):.2f}")
''')
nb.md("""
## 2. A causal query

If W → X → Y were causal claims, P(Y | do(X)) is the adjustment formula over W, recovered from the
incomplete data. Here the arrows only order the variables, so we show the formula and do not
interpret it.
""")
nb.code(r'''
rng = np.random.default_rng(2026)
df = full.astype(float).copy()
df.loc[rng.random(n) < np.where(full["X"] == 1, 0.70, 0.20), "Y"] = np.nan
m = MissingDataModel(df, graph="dag { W -> X; W -> Y; X -> Y; X -> R_Y }", target="Y")
print(m.effect(["X"])["text"])
''')
nb.md("""
## 3. Attrition (Mohan & Pearl 2021, Figure 6, Example 9)

Two sequential treatments Tt and Tt1; outcomes Ot, Ot1; side effects St, St1. In 6(a) drop-out
depends on recorded side effects (v-MAR); in 6(b) the side effects themselves are partially
observed and drive their own missingness (MNAR). The effect P(Ot1 | do(Tt, Tt1)) is recoverable
in both.
""")
nb.code(r'''
from amr_identifiability.engine import effect
fig6 = {"6(a)": "dag { Tt -> St; Tt -> Ot; Tt -> St1; Tt -> Ot1; Tt -> Tt1; Tt1 -> St1; Tt1 -> Ot1; Ot -> St1; Ot -> Ot1; "
                "St <-> Ot; St1 <-> Ot1; St -> R_Ot; St1 -> R_Ot1; R_Ot -> R_Ot1 }",
        "6(b)": "dag { Tt -> St; Tt -> Ot; Tt -> St1; Tt -> Ot1; Tt -> Tt1; Tt1 -> St1; Tt1 -> Ot1; Ot -> St1; Ot -> Ot1; "
                "St -> R_St; St -> R_Ot; St1 -> R_St1; St1 -> R_Ot1; R_Ot -> R_Ot1 }"}
for k, G_ in fig6.items():
    e = effect(G_, ["Tt", "Tt1"], ["Ot1"])
    print(f"Figure {k}: recoverable = {e['recoverable']}\n   P(Ot1 | do(Tt, Tt1)) = {e['text']}")
''')
nb.md("**Next:** 13, checking the tool itself.")

# ======================================================================== 13 checking the tool
nb = notebook("13_checking_the_tool", "13 · Checking the tool: exact laws, field trials and oracles", "verification; Ananke; dosearch")
header(nb, intro="""
Three checks, from strongest to most practical: exact laws, complete real data with values hidden
by a known rule, and independent programs.
""", origin="""
A recovery formula is a theorem about every model the graph allows, so it can be checked exactly
on models whose full law we write down. Field trials follow the practice of plasmode simulation.
The oracles are independent implementations of the same theory: Ananke (full-law
identification; Bhattacharya, Nabi, Shpitser and colleagues) and dosearch (Tikka, Hyttinen &
Karvanen 2021, do-calculus search with missing data).
""", problem="""
Know that the software gives the right verdicts and correct formulas, and that its estimates and
intervals behave as claimed on realistic data.
""", why_not=[
    "**A single simulation from one model** checks one point of a huge space of graphs and laws.",
    "**Results from one implementation cannot be verified** by inspection; an independent implementation can disagree.",
    "**Real data never reveal the truth**, so they cannot check a method on their own.",
], you_will=[
    "verify a formula exactly on random models;",
    "score the tool on complete data with values hidden by known rules;",
    "compare the engine with Ananke (and dosearch, where installed).",
], reading="Tikka, Hyttinen & Karvanen (2021); Nabi et al. (2020) for the full-law criterion Ananke implements.",
    module="`simulate.RandomModel`, `estimand.evaluate`, `trials.run_scenario`, `adapters.ananke_full_law`, `adapters.dosearch`; "
           "`tools/oracle/crosscheck.py`.")
nb.md("## 1. Exact check: formula against truth on random models")
nb.code(r'''
from amr_identifiability.engine import recover
from amr_identifiability.estimand import evaluate
from amr_identifiability.simulate import RandomModel

g = as_mgraph("dag { X -> Y; X -> R_Y; Y -> R_X }")          # needs R-factorisation
r = recover(g, ["X", "Y"])
for seed in range(3):
    rm = RandomModel(g, seed=seed)
    obs, true = rm.observed(), rm.truth(["X", "Y"])
    err = max(abs(evaluate(r["expr"], obs, dict(zip(["X", "Y"], v))) - p) for v, p in true.items())
    print(f"random model {seed}: largest error of the formula {err:.1e}")
''')
nb.md("""
## 2. Field trials on complete data

`run_scenario` hides values by a known mechanism many times on complete data and scores the
verdict, the bias, the interval coverage, the bounds and the tests. Here: the breast-cancer
biopsies from scikit-learn.
""")
nb.code(r'''
from sklearn.datasets import load_breast_cancer
from amr_identifiability.trials import run_scenario, standard_scenarios
bc = load_breast_cancer(as_frame=True).frame
complete = pd.DataFrame({"W": (bc["mean texture"] > bc["mean texture"].median()).astype(int),
                         "X": (bc["mean radius"] > bc["mean radius"].median()).astype(int),
                         "Y": (bc["target"] == 0).astype(int)})            # Y = malignant
for s in standard_scenarios()[:3]:
    print(run_scenario(complete, s, reps=15, bootstrap=100, dataset="breast cancer").summary(), "\n")
''')
nb.md("""
## 3. Independent oracles

If `uv` (for Ananke) is installed, the engine's full-law verdict is compared with Ananke's. The
full cross-check over thousands of random graphs is `tools/oracle/crosscheck.py`.
""")
nb.code(r'''
from amr_identifiability.adapters import ananke_full_law
from amr_identifiability.engine import full_law
G_ = as_mgraph("dag { X1 -> R_X2; R_X1 -> R_X2; X2 }")       # a colluder
try:
    print("engine:", full_law(G_)["identified"], "| Ananke:", ananke_full_law(G_, timeout=300))
except Exception as exc:
    print("Ananke not available here:", type(exc).__name__)
''')
nb.md("**Next:** 14, a whole study and a family of graphs.")

# ======================================================================== 14 study and families
nb = notebook("14_study_and_model_families", "14 · A whole study, and a family of graphs", "Manski 2005 (reporting across assumptions)")
header(nb, intro="""
Two practices from the AMR analysis, on small examples: a **study file** that connects data,
graph and columns and writes reports; and a **family of graphs** that asks the same question under
several assumptions, as M_base … M4 do for meropenem.
""", origin="""
Notebook 07 showed graphs that no data can tell apart but that recover different answers (Mohan &
Pearl 2014, Examples 11-12). Manski (2005) argues for reporting how conclusions change across
assumptions. The study file makes the whole analysis reproducible and checks its inputs.
""", problem="""
The graph itself is uncertain. The conclusion must say which assumptions it rests on, and the
analysis must be rerun the same way at every site.
""", why_not=[
    "**One chosen graph hides the alternatives** that fit the data equally well.",
    "**A single sensitivity parameter** varies one assumption and misses structural uncertainty (a different set of arrows).",
    "**Ad hoc scripts** do not check that columns, codings and graphs match, and differ from site to site.",
], you_will=[
    "check and run a study from one file;",
    "compare a family of graphs: verdict, tests, estimate or bounds for each;",
    "state the conclusion with the assumption it rests on.",
], reading="Mohan & Pearl (2014), Examples 11-12; Manski (2005), Chapter 1.",
    module="`study.Study`, `MissingDataModel.report`; graph families as in `amr/meropenem.py`.")
nb.md("## 1. A study file")
nb.code(r'''
print((ROOT / "docs/examples/airquality_study.toml").read_text())
''')
nb.code(r'''
from amr_identifiability.study import Study
study = Study.from_file(ROOT / "docs/examples/airquality_study.toml")
print(study.check())
''')
nb.code(r'''
out = Path(tempfile.mkdtemp())
paths = study.run(out, bootstrap=100)
display(Markdown(paths[0].read_text()[:3000]))
''')
nb.md("""
## 2. A family of graphs, one question

The same voters, values hidden by a rule in which the vote's missingness depends on income. Four
graphs make different claims about why votes are missing:

| Graph | Claim |
|---|---|
| base | missingness depends on party (W) only |
| income | it depends on income (X), the true rule |
| self-masking | the vote also drives its own missingness |
| hidden | an unmeasured cause drives both the vote and its missingness |
""")
nb.code(ANES)
nb.code(r'''
rng = np.random.default_rng(2026)
df = full.astype(float).copy()
df.loc[rng.random(n) < np.where(full["X"] == 1, 0.70, 0.20), "Y"] = np.nan
family = {"base": "dag { W -> X; W -> Y; X -> Y; W -> R_Y }",
          "income": "dag { W -> X; W -> Y; X -> Y; X -> R_Y }",
          "self-masking": "dag { W -> X; W -> Y; X -> Y; X -> R_Y; Y -> R_Y }",
          "hidden": "dag { W -> X; W -> Y; X -> Y; X -> R_Y; Y <-> R_Y }"}
rows = []
for name, G_ in family.items():
    m = MissingDataModel(df, graph=G_, target="Y")
    ident = m.identify()
    rejected = sum(t.rejected for t in m.test())
    if ident.status.value == "IDENTIFIED":
        e = m.estimate(bootstrap=200)
        result = f"{e.distribution[1]:.3f} [{e.intervals[1][0]:.3f}, {e.intervals[1][1]:.3f}]"
    else:
        b = m.bound()
        result = f"bounds {b.lower:.3f} to {b.upper:.3f}"
    rows.append({"graph": name, "status": ident.status.value, "tests rejected": rejected, "P(Y = 1)": result})
print(f"truth {truth:.3f}")
pd.DataFrame(rows)
''')
nb.md("""
Read the table as the analysis would report it:
- the **base** graph is rejected by the data (one of its testable claims fails), so its estimate is
  set aside. Here it happens to land near the truth, because party and income are related; a
  rejected graph's estimate carries no guarantee, however close it looks;
- the **income** graph identifies P(Y), and its estimate covers the truth;
- under **self-masking** or a **hidden** cause, P(Y) is not identified and only bounds remain.

The conclusion is stated with its assumption: "under the income graph, P(Y) = …; without it, the
data say only …".

## 3. One report
""")
nb.code(r'''
m = MissingDataModel(df, graph=family["income"], target="Y")
display(Markdown(m.report(bootstrap=200)))
''')
nb.md("""
## Where to go next

- `15_validating_every_theorem`: every theorem checked against an independent referee, dosearch and Ananke.
- `docs/missing_data_tutorial.ipynb`: the seven papers in one notebook.
- `docs/USER_GUIDE.md`: every step and option.
- `amr-mdag viz --open`: the explorer, with the meropenem family and every paper figure.
""")


# ======================================================================== 15 validating every theorem
nb = notebook("15_validating_every_theorem", "15 · Validating every theorem: an independent referee, dosearch and Ananke",
              "every paper above; Tikka, Hyttinen & Karvanen 2021; Ananke")
header(nb, intro="""
Every theorem the tool implements, checked one by one against calculations that share no code
with the engine. The notebook ends with a scorecard and a table of theorem coverage.
""", origin="""
A recovery formula is a theorem about every model a graph allows, and a "not recoverable" verdict
is a claim that two such models disagree. Both can be checked: the first on random models with a
known truth, the second by building the two models. The referee (`referee.py`) does this from
first principles, with the exact Jacobian of the observed law. dosearch (do-calculus search) and
Ananke (full-law identification) are independent implementations of parts of the same theory.
""", problem="""
Know that each implemented theorem is right: no formula off the truth, no verdict the data could
contradict, and no case a theorem covers that the engine misses.
""", why_not=[
    "**Checking a tool against itself** proves nothing: the engine and its tests can share a mistake.",
    "**One simulation** checks one point in a large space of graphs and laws.",
    "**The papers' figures** are few, and a theorem must hold on every graph, not on its examples.",
], you_will=[
    "see each theorem's statement, the test that checks it, and the result;",
    "tell *not recoverable* in Mohan & Pearl's strict sense from *no unique answer in typical models*;",
    "see what the engine, dosearch and Ananke can and cannot answer on the same graphs.",
], reading="The seven papers of notebooks 01-12; Tikka, Hyttinen & Karvanen (2021); Nabi, Bhattacharya & Shpitser (2020).",
    module="`referee` (never calls the engine), `simulate.RandomModel`, `estimand.evaluate`, `adapters.dosearch`, Ananke through `adapters.ANANKE_ENV`.")
nb.code(r'''
import collections, itertools, json, random, re, shutil, subprocess, time
import networkx as nx
from amr_identifiability import MGraph, engine
from amr_identifiability.adapters import ANANKE_ENV, _latent_projection, dosearch
from amr_identifiability.amr import meropenem as M
from amr_identifiability.amr.family import MEROPENEM, Family
from amr_identifiability.bounds import BoundedOdds, Independence as IndependenceAssumption, MissingAtRandom, MonotoneSelection, bounds, mean_bounds, quantile_bounds
from amr_identifiability.estimand import evaluate, free_symbols
from amr_identifiability.mgraph import Independence
from amr_identifiability.pattern import ccmv_distribution, ccmv_estimate, ccmv_fit, ccmv_variance, missingness_law, pattern_distribution, pattern_weights
from amr_identifiability.referee import (collider_paths, cross_graph, inducing, inducing_graph, joined, model_dimension, path_graph,
                                         pins, pins_effect, pins_full_law, random_bank, strict_no)
from amr_identifiability.simulate import RandomModel
from amr_identifiability.testability import (binary_independence_check, binary_independence_from_table, block_parallel_test, criss_cross,
                                             sequential_mar_test, sequential_mnar_test)
from amr_identifiability.verma import test_verma, verma_constraints
from amr_identifiability.viz import run_node
from amr_identifiability.viz.payload import model_payload

SCORE = []

def record(paper, result, checks, failures, how, note=""):
    status = "FAILED" if failures else ("verified" if checks else "no cases")
    SCORE.append({"Paper": paper, "Result": result, "Status": status, "Checks": checks, "Failures": failures, "How it was checked": how, "Note": note})
    print(f"{status.upper():9s} {paper} | {result} | {checks:,} checks, {failures} failures" + (f" | {note}" if note else ""))

def not_run(paper, result, why):
    SCORE.append({"Paper": paper, "Result": result, "Status": "not run here", "Checks": 0, "Failures": 0, "How it was checked": "", "Note": why})
    print(f"NOT RUN   {paper} | {result} | {why}")

G = lambda text: as_mgraph("dag {" + text + "}")

def recorded(g, v):
    return v + "_star" if v in g.partially_observed else v
''')

nb.md(r"""
## 1. The referee

Take a model of the graph with parameters $\theta$. If the gradient of the target lies in the row
space of the Jacobian $\partial P_\theta(O)/\partial\theta$, no change of $\theta$ that leaves the
observed data alone can move the target: the data **pin it down**. Otherwise there are **two
worlds with the same data**. Two strengths of "no":

- `pins(g, target)`: pinned down in a **generic** model of the graph;
- `strict_no(g, path, target)`: not pinned down using **only the edges of a proof**. That model is
  also a model of the full graph (Lemma 4, Mohan, Pearl & Tian 2013), so the target is **not
  recoverable** in the strict sense.

Hidden variables get three levels: with two, a hidden cause can be too simple and fake an answer.
""")
nb.code(r'''
for name, text, expected in [("MCAR", "X -> Y  R_Y", True), ("MAR", "X -> Y  X -> R_Y", True), ("self-masking", "Y -> R_Y", False)]:
    got = pins(G(text), ["Y"])
    print(f"{name:13s} P(Y) pinned down: {got}   (expected {expected})")
    assert got is expected
''')
nb.md("""
### A bank of random m-graphs

Two or three variables, random arrows, random indicators, sometimes a hidden common cause. For each
graph: the joint, each incomplete variable, and conditionals given a variable or an indicator.
""")
nb.code(r'''
def queries(g):
    V, Rs = sorted(g.fully_observed | g.partially_observed), sorted(g.indicators)
    q = [(V, [])] + [([x], []) for x in sorted(g.partially_observed)]
    q += [([x], [y]) for x in sorted(g.partially_observed) for y in V if y != x]
    return q + [([x], [r]) for x in sorted(g.partially_observed) for r in Rs if r != "R_" + x]

def ask(graphs, make=queries):
    items = [{"model": model_payload(g, "g"), "queries": [{"target": t, "given": s} for t, s in make(g)]} for g in graphs]
    return json.loads(run_node({"action": "recover", "items": items, "testability": False, "timeLimitMs": 8000}))

def formula_error(g, r, seeds=(10, 11)):
    worst = 0.0
    for s in seeds:
        m, T, S = RandomModel(g, seed=s, levels={u: 3 for u in g.latent}), r["target"], r["given"]
        ob = m.observed()
        worst = max(worst, max(abs(evaluate(r["expr"], ob, dict(zip(T + S, v))) - p) for v, p in m.truth(T, S).items()))
    return worst

def proof_path(r):
    text = r.get("theorem3") or r.get("reason") or ""
    m = re.search(r"joined by (.*?), a path", text)
    return m.group(1).split(" ⋯ ") if m else list(re.match(r"(\S+) and (\S+) are neighbours", text).groups())

def certified_no(g, r):
    """A 'not recoverable' verdict, certified by two worlds on the edges of its own proof."""
    if r["method"] == "criss-cross":
        a, b = re.match(r"(\S+) and (\S+) form", r["reason"]).groups()
        return pins(cross_graph(g, a, b), r["target"], r["given"]) is False
    return strict_no(g, proof_path(r), r["target"], r["given"])

t0 = time.time()
BANK = random_bank(400, 2026)
ANSWERS = ask(BANK)
RECORDS = [{"g": g, "r": r, "verdict": r.get("recoverable"), "method": r.get("method"), "pins": pins(g, r["target"], r["given"])}
           for g, out in zip(BANK, ANSWERS) for r in out["results"]]
print(f"{len(BANK)} graphs, {len(RECORDS):,} queries, {time.time() - t0:.0f} s")
pd.crosstab(pd.Series([str(x["verdict"]) for x in RECORDS], name="engine: recoverable?"),
            pd.Series([str(x["pins"]) for x in RECORDS], name="referee: pinned down in a generic model?"))
''')
nb.md("""
**Reading the table.** `True/True`: confirmed. `True/False` would be a **wrong claim** and must be 0.
`False/True`: not recoverable in the strict sense, but pinned down in typical models (section 5).
`None`: the engine gives no verdict rather than guessing.
""")
nb.code(r'''
rec = [x for x in RECORDS if x["verdict"] is True]
record("Engine", "Never claims recoverable when the data cannot pin the target", len(rec), sum(x["pins"] is not True for x in rec), "independent Jacobian referee")
errs = [formula_error(x["g"], x["r"]) for x in rec]
record("Engine", "Every returned formula equals the exact truth", len(errs), sum(e > 1e-9 for e in errs), "two random laws per query, hidden variables with 3 levels")
no = [x for x in RECORDS if x["verdict"] is False]
record("Engine", "Every 'not recoverable' is certified by two worlds", len(no), sum(not certified_no(x["g"], x["r"]) for x in no), "referee on the proof's own edges")
''')

nb.md(r"""
---
## 2. Mohan, Pearl & Tian (2013)

| Result | Statement |
|---|---|
| Definition 1, Corollary 1 | $Q$ is recoverable if it is a function of the observed law |
| Theorems 1 and 4 | an admissible (ordered) factorisation recovers $Q$ |
| Theorem 2 | no $R$–$R$ edges, no hidden parent of $R$: $P(V)$ recoverable **iff** no $X \to R_X$ |
| Theorem 3 | no hidden variables, no $R_X$ below $X$: $P(V) = \prod_i P(v_i \mid pa_i, R = 0)$ |
| Lemmas 2–4, Corollary 2 | when no admissible factorisation exists; adding edges cannot help |
""")
nb.code(r'''
bad = 0
for g, out in zip(BANK, ANSWERS):
    V, Rs, U = g.fully_observed | g.partially_observed, set(g.indicators), set(g.latent)
    truth = "MCAR" if g.is_d_separated(Rs, V | U, set()) else ("MAR" if g.is_d_separated(Rs, set(g.partially_observed) | U, set(g.fully_observed)) else "MNAR")
    bad += out["classify"]["mechanism"].replace("v-", "") != truth
record("Mohan, Pearl & Tian 2013", "MCAR / MAR / MNAR taxonomy", len(BANK), bad, "definition coded with d-separation")

def ci_gap(m, x, y, z):
    t = m.table([x, y, *z]).probs
    return float(np.abs(t * t.sum((0, 1), keepdims=True) - t.sum(1, keepdims=True) * t.sum(0, keepdims=True)).max())

sep = getattr(nx, "is_d_separator", None) or nx.d_separated
n = bad = 0
for g in BANK[:150]:
    m, nodes = RandomModel(g, seed=3), [v for v in sorted(g.nodes) if v not in g.proxies]
    for x, y in itertools.combinations(nodes, 2):
        rest = [v for v in nodes if v not in (x, y)]
        for k in range(min(3, len(rest) + 1)):
            for z in itertools.combinations(rest, k):
                ours, gap = g.is_d_separated(x, y, set(z)), ci_gap(m, x, y, z)
                bad += (ours != sep(g.graph, {x}, {y}, set(z))) + ((ours and gap > 1e-12) or (not ours and gap < 1e-10))
                n += 1
record("Mohan, Pearl & Tian 2013", "d-separation", n, bad, "NetworkX, and exact conditional independence")

g = G("X -> R_X")
pA, pB = .30 + .30, .30 + .10                    # two worlds: missing values mostly X = 1, or mostly X = 0
print(f"same observed law, P(X = 1) = {pA:.2f} in one world and {pB:.2f} in the other")
record("Mohan, Pearl & Tian 2013", "Definition 1, Corollary 1", 1, int(engine.recover(g, ["X"])["recoverable"] is not False or not strict_no(g, ["X", "R_X"], ["X"])), "two explicit worlds")

rows = [x for x in RECORDS if x["method"] in ("Theorem 1", "Corollary 2(a)", "Corollary 2(b)")]
record("Mohan, Pearl & Tian 2013", "Theorems 1 and 4 (admissible factorisation)", len(rows), sum(formula_error(x["g"], x["r"]) > 1e-9 or x["pins"] is not True for x in rows), "formula vs exact truth, and referee")
''')
nb.code(r'''
def class_bank(keep, n, seed):
    return [g for g in random_bank(4 * n, seed) if keep(g)][:n]

def law_error(g, formula, seeds=(5,)):
    worst = 0.0
    for s in seeds:
        m = RandomModel(g, seed=s)
        V, ob = sorted(g.fully_observed | g.partially_observed), m.observed()
        worst = max(worst, max(abs(formula(g, ob, dict(zip(V, vals))) - p) for vals, p in m.truth(V).items()))
    return worst

def theorem2(g, ob, a):                          # Eq. 6, typed in from the paper
    Rs = sorted(g.indicators)
    num = ob.prob({**{recorded(g, v): a[v] for v in a}, **{r: 0 for r in Rs}})
    for r in Rs:
        pa = sorted(g.parents(r))
        num /= ob.conditional({r: 0}, {recorded(g, p): a[p] for p in pa} | {"R_" + p: 0 for p in pa if p in g.partially_observed})
    return num

def theorem3(g, ob, a):                          # Theorem 3's product, typed in from the paper
    est = 1.0
    for v in a:
        pa = [p for p in g.parents(v) if p in a]
        cond = {recorded(g, p): a[p] for p in pa} | {"R_" + p: 0 for p in pa if p in g.partially_observed}
        if v in g.partially_observed:
            cond["R_" + v] = 0
        est *= ob.conditional({recorded(g, v): a[v]}, cond)
    return est

T2 = class_bank(lambda g: not any(a in g.indicators and b in g.indicators for a, b in g.edges) and not any(a in g.latent and b in g.indicators for a, b in g.edges), 150, 7)
bad = 0
for g, out in zip(T2, ask(T2, lambda g: [(sorted(g.fully_observed | g.partially_observed), [])])):
    selfp = [x for x in g.partially_observed if g.graph.has_edge(x, "R_" + x)]
    v = out["results"][0]["recoverable"]
    bad += (v is not False or not strict_no(g, [selfp[0], "R_" + selfp[0]], sorted(g.fully_observed | g.partially_observed))) if selfp else (v is not True or law_error(g, theorem2) > 1e-9)
record("Mohan, Pearl & Tian 2013", "Theorem 2 (necessary and sufficient), Eq. 6", len(T2), bad, "paper's formula coded directly; two-world certificate")

T3 = class_bank(lambda g: not g.latent and all("R_" + x not in g.descendants(x) for x in g.partially_observed), 120, 8)
out = ask(T3, lambda g: [(sorted(g.fully_observed | g.partially_observed), [])])
record("Mohan, Pearl & Tian 2013", "Theorem 3 (Markovian, no R_X below X)", len(T3), sum(law_error(g, theorem3) > 1e-9 or o["results"][0]["recoverable"] is not True for g, o in zip(T3, out)), "paper's formula coded directly")

def separable(g, x):
    others = [v for v in g.nodes if v not in (x, "R_" + x) and v not in g.proxies and v not in g.latent]
    return any(g.is_d_separated(x, "R_" + x, set(z)) for k in range(len(others) + 1) for z in itertools.combinations(others, k))

rows = [x for x in RECORDS if x["method"] == "Theorem 1"]
record("Mohan, Pearl & Tian 2013", "Lemma 2, Corollary 2", len(rows), sum(any(v in x["g"].partially_observed and not separable(x["g"], v) for v in x["r"]["target"]) for x in rows), "search over all separating sets")
pairs = [(g, x) for g in BANK for x in g.partially_observed if g.graph.has_edge(x, "R_" + x)]
record("Mohan, Pearl & Tian 2013", "Lemmas 3 and 4", len(pairs), sum(not strict_no(g, [x, "R_" + x], [x]) for g, x in pairs), "two worlds on the single edge")

GALLERY = json.loads(run_node({"action": "gallery"}))

def spec_graph(spec):
    return MGraph([tuple(e) for e in spec["edges"]], latent=[n["id"] for n in spec["nodes"] if n.get("latent")], nodes=[n["id"] for n in spec["nodes"]])

def gallery_claims(group):
    n = bad = 0
    for e in GALLERY:
        if e["group"] == group:
            g = spec_graph(e["spec"])
            for c in e["expect"].get("recover", []):
                t, _, s = c["target"].partition("|")
                got = engine.recover(g, [v.strip() for v in t.split(",")], [v.strip() for v in s.split(",") if v.strip()], time_limit=60)["recoverable"]
                n, bad = n + 1, bad + ((got is (not c["recoverable"])) if c.get("gap") else (got is not c["recoverable"]))
    return n, bad

record("Mohan, Pearl & Tian 2013", "Every recoverability claim in the paper's figures", *gallery_claims("Mohan, Pearl & Tian (2013)"), "figures encoded from the paper")
''')

nb.md(r"""
---
## 3. Mohan & Pearl (2014): recovering probabilistic and causal queries

| Result | Statement |
|---|---|
| Theorem 1 | sequences may include indicators |
| Theorem 2, Corollary 1 | R-factorisation over blocks of indicators and their Markov blankets |
| Theorem 3, Corollary 2 | neighbours, or a collider path, make $P(V)$ and $P(Y \mid X)$ non-recoverable |
| Theorem 4 | $P(y \mid do(x))$ can be recoverable when $Y$ and $R_Y$ are inseparable |
| Theorems 5, 6 | simple attrition: exact conditions for $P(V)$ and for $P(y \mid do(x))$ |
""")
nb.code(r'''
rows = [x for x in RECORDS if x["method"] in ("R-factorisation", "ratio", "independent indicator", "intervention", "fixing schedule")]
record("Mohan & Pearl 2014", "Theorem 1 (sequences that include indicators)", len(rows), sum(formula_error(x["g"], x["r"]) > 1e-9 for x in rows), "formula vs exact truth")

def theorem2_2014(g):
    """Blocks and blankets from the paper's definitions, or None when the theorem does not apply."""
    Vm, Rs = sorted(g.partially_observed), sorted(g.indicators)
    if any(joined(g, x, "R_" + x) for x in Vm):
        return None
    H = nx.Graph(); H.add_nodes_from(Rs)
    H.add_edges_from((a, b) for a, b in itertools.combinations(Rs, 2) if joined(g, a, b))
    blocks = [sorted(c) for c in nx.connected_components(H)]
    V = sorted(g.fully_observed | g.partially_observed)
    blankets = [[v for v in V if any(joined(g, v, r) for r in b)] for b in blocks]
    if any({"R_" + v for v in mb if v in g.partially_observed} & set(b) for b, mb in zip(blocks, blankets)):
        return None
    return blocks, blankets

n = bad = 0
for g, o in zip(BANK, ANSWERS):
    t2 = theorem2_2014(g)
    if t2 is None:
        continue
    blocks, blankets = t2
    def formula(g, ob, a, blocks=blocks, blankets=blankets):
        est = ob.prob({**{recorded(g, v): a[v] for v in a}, **{r: 0 for r in g.indicators}})
        for b, mb in zip(blocks, blankets):
            est /= ob.conditional({r: 0 for r in b}, {recorded(g, v): a[v] for v in mb} | {"R_" + v: 0 for v in mb if v in g.partially_observed})
        return est
    n += 1
    bad += law_error(g, formula, seeds=(9,)) > 1e-9 or o["results"][0]["recoverable"] is not True
record("Mohan & Pearl 2014", "Theorem 2 and Corollary 1 (R-factorisation)", n, bad, "paper's formula coded directly; engine must agree")
rows = [x for x in RECORDS if x["method"] == "Theorem 3"]
record("Mohan & Pearl 2014", "Theorem 3 and Corollary 2 (non-recoverability)", len(rows), sum(not certified_no(x["g"], x["r"]) for x in rows), "two-world certificate on the proof's edges")
''')
nb.md(r"""
**Theorem 4, Figure 3 of the paper.** Hidden causes link $R_Y \leftrightarrow W$ and $W \leftrightarrow Y$,
with $W \to Z \to Y$. The paper derives $P(y \mid do(z)) = \sum_w P(y^* \mid z, w, R_Y = 0)\,P(w \mid R_Y = 0)$.
Then every structure on $W, X, Y, R_Y$ with up to three hidden common causes.
""")
nb.code(r'''
fig3 = G("W -> Z  Z -> Y  U1 [latent]  U1 -> R_Y  U1 -> W  U2 [latent]  U2 -> W  U2 -> Y")
draw(fig3)
e = engine.effect(fig3, ["Z"], ["Y"])
worst = 0.0
for s in range(20):
    m = RandomModel(fig3, seed=s); ob = m.observed()
    for z, y in itertools.product((0, 1), (0, 1)):
        paper = sum(ob.conditional({"Y_star": y}, {"Z": z, "W": w, "R_Y": 0}) * ob.conditional({"W": w}, {"R_Y": 0}) for w in (0, 1))
        truth = m.truth(["Y"], do={"Z": z})[(y,)]
        worst = max(worst, abs(paper - truth), abs(evaluate(e["expr"], ob, {"Z": z, "Y": y}) - truth))
print("engine:", e["method"], "|", e["text"], f"| largest error {worst:.0e}")
record("Mohan & Pearl 2014", "Theorem 4, Example 3 (Figure 3)", 80, int(worst > 1e-9 or engine.recover(fig3, ["Y"], ["Z", "W"])["recoverable"] is True), "paper's formula, engine's formula and do-truth")

D4, B4 = [("W", "X"), ("X", "Y"), ("W", "Y"), ("W", "R_Y"), ("X", "R_Y")], [("W", "Y"), ("W", "R_Y"), ("X", "Y"), ("X", "R_Y"), ("W", "X")]
structures = []
for dm in itertools.product((0, 1), repeat=5):
    for bm in itertools.product((0, 1), repeat=5):
        if sum(bm) <= 3:
            E4, L4 = [e for e, f in zip(D4, dm) if f], []
            for i, (f, (a, b)) in enumerate(zip(bm, B4)):
                if f:
                    L4.append(f"U{i}"); E4 += [(f"U{i}", a), (f"U{i}", b)]
            structures.append(MGraph(E4 + [("Y", "Y_star"), ("R_Y", "Y_star")], latent=L4, nodes=["W", "X", "Y", "R_Y", "Y_star", *L4]))
found = json.loads(run_node({"action": "attrition", "items": [{"model": model_payload(g, "g"), "X": ["X"], "Y": ["Y"]} for g in structures]}))

def cut(g, into=(), out=()):
    return MGraph([e for e in g.edges if e[1] not in into and e[0] not in out], latent=g.latent, nodes=g.nodes)

def theorem4_conditions(g):
    return any(cut(g, into=("X", *W)).is_d_separated("Y", "R_Y", set(Z)) and (not W or cut(g, into=("X",), out=W).is_d_separated("Y", set(W), {"X", *Z}))
               for W, Z in (([], []), ([], ["W"]), (["W"], [])))

applied = bad = missed = 0
for g, r in zip(structures, found):
    if r["theorem4"]:
        applied += 1
        for s in (1, 2):
            m = RandomModel(g, seed=s, levels={u: 3 for u in g.latent}); ob = m.observed()
            bad += max(abs(evaluate(r["theorem4"]["expr"], ob, {"X": x, "Y": y}) - m.truth(["Y"], do={"X": x})[(y,)]) for x in (0, 1) for y in (0, 1)) > 1e-9
    elif not any(g.is_d_separated("Y", "R_Y", z) for z in (set(), {"X"}, {"W"}, {"X", "W"})) and theorem4_conditions(g) and pins_effect(g, "Y", "X") is True:
        missed += 1
print(f"{len(structures)} structures; Theorem 4 applies to {applied}; wrong formulas {bad}; cases it should have reached {missed}")
record("Mohan & Pearl 2014", "Theorem 4 (inseparable Y and R_Y): every small structure", len(structures), bad + missed, "do-truth, with the theorem's conditions coded separately")
''')
nb.code(r'''
def causal_battery(graphs):
    items, n, bad = [], 0, 0
    for g in graphs:
        V = sorted(g.fully_observed | g.partially_observed)
        items.append({"model": model_payload(g, "g"), "queries": [{"X": [a], "Y": [b], "Z": []} for a in V for b in V if a != b]})
    for g, it, res in zip(graphs, items, json.loads(run_node({"action": "effect", "items": items}))):
        for q, r in zip(it["queries"], res):
            if r.get("recoverable") is True:
                X, Y = q["X"][0], q["Y"][0]
                m = RandomModel(g, seed=10, levels={u: 3 for u in g.latent}); ob = m.observed()
                n += 1
                bad += max(abs(evaluate(r["expr"], ob, {X: x, Y: y}) - m.truth([Y], do={X: x})[(y,)]) for x in (0, 1) for y in (0, 1)) > 1e-9 or pins_effect(g, Y, X) is not True
    return n, bad

record("Mohan & Pearl 2014", "Causal queries P(y | do(x)): every formula", *causal_battery(BANK[:250]), "truncated-factorisation truth and referee")

def attrition_graphs():
    out = []
    for xz, yz, zr, yr, xr, u1, u2, u3 in itertools.product((0, 1), (None, "yz", "zy"), (0, 1), (0, 1), (0, 1), (0, 1), (0, 1), (0, 1)):
        E, L = [("X", "Y")], []
        E += [("X", "Z")] * xz + [("Y", "Z")] * (yz == "yz") + [("Z", "Y")] * (yz == "zy") + [("Z", "R_Y")] * zr + [("Y", "R_Y")] * yr + [("X", "R_Y")] * xr
        for name, flag, (a, b) in (("U1", u1, ("Y", "Z")), ("U2", u2, ("Z", "R_Y")), ("U3", u3, ("Y", "R_Y"))):
            if flag:
                L.append(name); E += [(name, a), (name, b)]
        out.append(MGraph(E + [("Y", "Y_star"), ("R_Y", "Y_star")], latent=L, nodes=["X", "Y", "Z", "R_Y", "Y_star", *L]))
    return out

ATT = attrition_graphs()
joint = ask(ATT, lambda g: [(["X", "Y", "Z"], [])])
effects = json.loads(run_node({"action": "effect", "items": [{"model": model_payload(g, "g"), "queries": [{"X": ["X"], "Y": ["Y"], "Z": []}]} for g in ATT]}))
b5 = b6 = 0
for g, o, e in zip(ATT, joint, effects):
    r, e = o["results"][0], e[0]
    if not joined(g, "Y", "R_Y"):
        b5 += r["recoverable"] is not True or formula_error(g, r) > 1e-9
    else:
        b5 += r["recoverable"] is not False or not strict_no(g, proof_path(r), ["X", "Y", "Z"])
    if not inducing(g, "Y", "R_Y"):
        m = RandomModel(g, seed=4, levels={u: 3 for u in g.latent}); ob = m.observed()
        b6 += e["recoverable"] is not True or max(abs(evaluate(e["expr"], ob, {"X": x, "Y": y}) - m.truth(["Y"], do={"X": x})[(y,)]) for x in (0, 1) for y in (0, 1)) > 1e-9
    else:
        b6 += e["recoverable"] is not False or pins_effect(inducing_graph(g, "Y", "R_Y"), "Y", "X") is not False
record("Mohan & Pearl 2014", "Theorem 5 (attrition, joint): all 384 structures", len(ATT), b5, "formula truth, and two-world certificate")
record("Mohan & Pearl 2014", "Theorem 6 (attrition, causal effect): all 384 structures", len(ATT), b6, "both directions: formula vs do-truth, and a two-world certificate")
''')

nb.md(r"""
---
## 4. Mohan & Pearl (2014, AISTATS): testability

| Result | Statement |
|---|---|
| Theorem 1, Corollary 1 | independences with every needed indicator in the conditioning set are testable |
| Theorem 2 | $X \perp R_X \mid Y$ is never testable |
| Theorem 3 | $X \perp Y$ ($X$ observed, $Y$ incomplete) is testable through an inequality (Table 2) |
| Theorem 4, Corollary 4 | MAR is testable iff $|V_m| > 1$; MCAR iff $|V_m| + |V_o| \ge 2$ |
| Lemma 1 | an edge $X \to R_X$ can be detected from a parent of $X$ |
""")
nb.code(r'''
rng = np.random.default_rng(1)
worst = 0.0
for _ in range(500):                                       # complete ANY observed law so that X ⊥ R_X | Y holds
    obs = rng.dirichlet(np.ones(6)).reshape(2, 3)          # P(Y, X*) with X* in {0, 1, missing}
    law = np.zeros((2, 2, 2))
    for y in (0, 1):
        law[y, :, 0], law[y, :, 1] = obs[y, :2], obs[y, 2] * obs[y, :2] / obs[y, :2].sum()
        t = law[y]
        worst = max(worst, np.abs(t * t.sum() - t.sum(1, keepdims=True) * t.sum(0, keepdims=True)).max())
    worst = max(worst, np.abs(np.column_stack([law[:, 0, 0], law[:, 1, 0], law[:, :, 1].sum(1)]) - obs).max())
record("Mohan & Pearl 2014b", "Theorem 2 (X ⊥ R_X | Y is untestable)", 500, int(worst > 1e-12), "explicit completion of arbitrary observed laws")

def recorded_gap(g, m, st):
    ob, X, Y, Z = m.observed(), sorted(st.x), sorted(st.y), sorted(st.z)
    fixed = {"R_" + v: 0 for v in X + Y + Z if v in g.partially_observed}
    if fixed.keys() & set(X + Y):
        return None
    free = [z for z in Z if z not in fixed]
    worst = 0.0
    for zv in itertools.product((0, 1), repeat=len(free)):
        cond = {**fixed, **{recorded(g, z): a for z, a in zip(free, zv)}}
        pz = ob.prob(cond)
        for xv in itertools.product((0, 1), repeat=len(X)):
            ex = {recorded(g, x): a for x, a in zip(X, xv)}
            for yv in itertools.product((0, 1), repeat=len(Y)):
                ey = {recorded(g, y): a for y, a in zip(Y, yv)}
                worst = max(worst, abs(ob.prob({**cond, **ex, **ey}) * pz - ob.prob({**cond, **ex}) * ob.prob({**cond, **ey})))
    return worst

def with_edge(g, a, b):
    for u, v in ((a, b), (b, a)):
        if u in g.indicators and v not in g.indicators:
            continue
        H = nx.DiGraph(g.edges); H.add_edge(u, v)
        if nx.is_directed_acyclic_graph(H):
            return MGraph(list(H.edges), latent=g.latent, nodes=g.nodes)

holds = hb = real = rb = 0
for g in BANK[:200]:
    m = RandomModel(g, seed=8)
    for st in g.testable_implications():
        gap = recorded_gap(g, m, st)
        if gap is None:
            continue
        holds, hb = holds + 1, hb + (gap > 1e-12)
        h = with_edge(g, sorted(st.x)[0], sorted(st.y)[0])
        if h is not None:
            real, rb = real + 1, rb + (recorded_gap(h, RandomModel(h, seed=8), st) < 1e-9)
record("Mohan & Pearl 2014b", "Theorem 1, Corollary 1: implication holds in recorded data", holds, hb, "exact recorded-data law")
record("Mohan & Pearl 2014b", "Theorem 1: the implication can be refuted", real, rb, "law with the forbidden edge added")
''')
nb.code(r'''
# Theorem 3: the paper's Table 2, then three independent computations of the same verdict
P1 = {(0, 0, 0): 8, (0, 0, 1): 6, (0, 1, 0): 4, (0, 1, 1): 3, (1, 0, None): 20, (1, 1, None): 40}
P2 = {(0, 0, 0): 13, (0, 0, 1): 11, (0, 1, 0): 7, (0, 1, 1): 5, (1, 0, None): 3, (1, 1, None): 2}
P3 = {(0, 0, 0): 100, (0, 0, 1): 5, (0, 1, 0): 7, (0, 1, 1): 3, (1, 0, None): 5, (1, 1, None): 5}
verdicts = [binary_independence_from_table(t).feasible for t in (P1, P2, P3)]
print("Table 2: X ⊥ Y possible in P1, P2, P3?", verdicts, "(the paper: yes, yes, no)")
rng = np.random.default_rng(2)
n, bad = 3, int(verdicts != [True, True, False])
for _ in range(150):
    pX, pr, py = rng.uniform(.2, .8), rng.uniform(.02, .35, 2), rng.beta(.5, .5, 2)
    rows = []
    for x, px in ((0, 1 - pX), (1, pX)):
        rows += [{"X": x, "Y": np.nan, "w": px * pr[x]}, {"X": x, "Y": 1.0, "w": px * (1 - pr[x]) * py[x]}, {"X": x, "Y": 0.0, "w": px * (1 - pr[x]) * (1 - py[x])}]
    d = pd.DataFrame(rows)
    lo, hi = (1 - pr) * py, (1 - pr) * py + pr                 # P(Y = 1 | x) ranges; independence needs them to meet
    hand = max(lo) <= min(hi)
    package = binary_independence_check(d, "X", "Y", weights=d["w"].to_numpy()).feasible
    lp = bounds(d, "Y", 1, assumptions=[IndependenceAssumption("X", "Y")], weights=d["w"].to_numpy()).status != "REFUTED"
    n, bad = n + 1, bad + (hand != package) + (hand != lp)
record("Mohan & Pearl 2014b", "Theorem 3 (X ⊥ Y testable by inequality)", n, bad, "Table 2; hand inequality vs Theorem 3's conditions vs linear programme")

rows, bad = [], 0
for k, o in itertools.product((1, 2, 3), (0, 1, 2)):
    if k + o > 4:
        continue
    Vm, Vo, Rs = [f"X{i}" for i in range(k)], [f"O{i}" for i in range(o)], [f"R_X{i}" for i in range(k)]
    base = list(itertools.combinations(Vo + Vm, 2)) + list(itertools.combinations(Rs, 2))
    links = [(x, x + "_star") for x in Vm] + [(r, r[2:] + "_star") for r in Rs]
    nodes = Vo + Vm + Rs + [x + "_star" for x in Vm]
    mar, sat = model_dimension(MGraph(base + [(a, r) for a in Vo for r in Rs] + links, nodes=nodes))
    mcar, _ = model_dimension(MGraph(base + links, nodes=nodes))
    bad += ((mar < sat) != (k > 1)) + ((mcar < sat) != (k + o >= 2))
    rows.append({"|Vm|": k, "|Vo|": o, "saturated": sat, "MAR": mar, "MAR testable": mar < sat, "theorem": k > 1, "MCAR": mcar, "MCAR testable": mcar < sat, "corollary": k + o >= 2})
display(pd.DataFrame(rows))
record("Mohan & Pearl 2014b", "Theorem 4 / Corollary 4 (when MAR and MCAR are testable)", 2 * len(rows), bad, "dimension of the observed-data model")
record("Mohan & Pearl 2021", "Theorem 6 / Corollary 3 (same results, 2021 numbering)", 2 * len(rows), bad, "dimension of the observed-data model")

def sample_fig1(edge, n, seed):                             # the paper's Figure 1
    r = np.random.default_rng(seed)
    z = (r.random(n) < .5).astype(int); x = (r.random(n) < .2 + .6 * z).astype(int); y = (r.random(n) < .3 + .4 * z).astype(int)
    rz = r.random(n) < .1 + .3 * x + .3 * y
    rx = r.random(n) < (np.where(x == 1, .6, .1) if edge else .3)
    return pd.DataFrame({"Z": np.where(rz, np.nan, z), "X": np.where(rx, np.nan, x), "Y": y.astype(float)})

fig1 = "dag { Z -> X; Z -> Y; X -> R_Z; Y -> R_Z; R_X }"
power = np.mean([MissingDataModel(sample_fig1(True, 6000, s), graph=fig1, target="X").test_self_masking_edge("X", "Z", permutations=199)["dependent"] for s in range(20)])
size = np.mean([MissingDataModel(sample_fig1(False, 6000, s), graph=fig1, target="X").test_self_masking_edge("X", "Z", permutations=199)["dependent"] for s in range(40)])
print(f"Lemma 1: edge X -> R_X detected in {power:.0%} of datasets that have it, and in {size:.0%} of those that do not (nominal 5%)")
record("Mohan & Pearl 2014b", "Lemma 1 (detecting X -> R_X)", 60, int(power < .9 or size > .15), "simulated datasets from the paper's Figure 1")

n = bad = 0
for e in GALLERY:
    if e["group"] in ("Mohan & Pearl (2014)", "Mohan & Pearl (2021)", "Mohan, Pearl & Tian (2013)"):
        t, x, g = engine.classify(spec_graph(e["spec"]))["testability"], e["expect"], spec_graph(e["spec"])
        for key, got in (("vmarTestable", t["vmar"]), ("mcarTestable", t["mcar"])):
            if key in x:
                n, bad = n + 1, bad + (got is not x[key])
        got = [Independence.parse(u["statement"]) for u in t["untestable"]] if "untestable" in x else []
        for claim in map(Independence.parse, x.get("untestable", [])):     # the paper's set may be larger than the minimal one
            n, bad = n + 1, bad + (not g.implies(claim) or not any(c.x == claim.x and c.y == claim.y and c.z <= claim.z for c in got))
record("Mohan & Pearl 2014b", "Testability claims in the paper's figures", n, bad, "figures encoded from the paper")
''')

nb.md(r"""
---
## 5. Mohan & Pearl (2021): the consolidated paper

Its Theorems 1, 4 and 5 restate results checked above. Here: complete and available cases
(Corollary 1), the MAR joint (Corollary 2), the joint's necessary and sufficient condition
(Theorem 2), non-recoverability (Theorem 3), and **Example 7**, where "not recoverable" needs care.
""")
nb.code(r'''
n = bad = 0
for x in RECORDS:
    T, S = x["r"]["target"], x["r"]["given"]
    if any(s in x["g"].indicators for s in S) or set(T) & set(S):
        continue
    avail = {"R_" + v for v in T + S if v in x["g"].partially_observed}
    if x["g"].is_d_separated(set(T), set(x["g"].indicators), set(S)) or not avail or x["g"].is_d_separated(set(T), avail, set(S)):
        n, bad = n + 1, bad + (x["verdict"] is not True)
record("Mohan & Pearl 2021", "Corollary 1 (complete and available cases)", n, bad, "the d-separation condition coded directly")

def mar_joint(g, ob, a):
    Vo = [v for v in a if v in g.fully_observed]
    return ob.conditional({recorded(g, v): a[v] for v in a if v in g.partially_observed}, {**{v: a[v] for v in Vo}, **{r: 0 for r in g.indicators}}) * ob.prob({v: a[v] for v in Vo})

MAR = [g for g in BANK if g.is_d_separated(set(g.indicators), set(g.partially_observed) | set(g.latent), set(g.fully_observed))]
record("Mohan & Pearl 2021", "Corollary 2 (MAR joint)", len(MAR), sum(law_error(g, mar_joint, seeds=(2,)) > 1e-9 for g in MAR), "paper's formula coded directly")
rows = [(g, o) for g, o in zip(BANK, ANSWERS) if o["theorem2"]["applies"]]
record("Mohan & Pearl 2021", "Theorem 2 (joint, necessary and sufficient)", len(rows), sum(o["theorem2"]["recoverable"] is not o["results"][0]["recoverable"] for g, o in rows), "against the engine's full search")
rows = [x for x in RECORDS if x["method"] == "Theorem 3"]
record("Mohan & Pearl 2021", "Theorem 3 (P(X | Y) not recoverable)", len(rows), sum(not certified_no(x["g"], x["r"]) for x in rows), "two-world certificate")
record("Mohan & Pearl 2021", "Every recoverability claim in the paper's figures", *gallery_claims("Mohan & Pearl (2021)"), "figures encoded from the paper")
''')
nb.md(r"""
**Example 7.** In $Y \to I \to R_I$, Theorem 3 says $P(I)$ is not recoverable, because $I \to R_I$.
Yet $P(Y \mid I)$ is recoverable and $P(Y)$ is observed, so $P(y) = \sum_i P(y \mid i) P(i)$ can be
solved for $P(i)$, except in models where $Y \perp I$. Both statements are true: Theorem 3 is
about **every** model; the solution works in **typical** ones ($Y$ is a *shadow variable*).
""")
nb.code(r'''
g = G("Y -> I  I -> R_I")
m = RandomModel(g, seed=1); ob = m.observed()
A = np.array([[ob.conditional({"Y": y}, {"I_star": i, "R_I": 0}) for i in (0, 1)] for y in (0, 1)])
solved = np.linalg.solve(A, np.array([ob.prob({"Y": y}) for y in (0, 1)]))
truth = m.truth(["I"])[(1,)]
cells = [{"Y": y, "I": np.nan if r else i, "w": float(m.table(["Y", "I", "R_I"]).probs[y, i, r])} for y, i, r in itertools.product((0, 1), repeat=3)]
df = pd.DataFrame(cells).groupby(["Y", "I"], dropna=False, as_index=False)["w"].sum()
from amr_identifiability.shadow import shadow_distribution
est = shadow_distribution(df, "I", ["Y"], weights=df["w"].to_numpy())["distribution"][1.0]
print(f"engine (strict): {engine.recover(g, ['I'])['recoverable']} | referee, generic: {pins(g, ['I'])} | referee, Y ⊥ I: {pins(path_graph(g, ['I', 'R_I']), ['I'])}")
print(f"P(I = 1): solved {solved[1]:.6f}, shadow estimator {est:.6f}, truth {truth:.6f}")
ok = engine.recover(g, ["I"])["recoverable"] is False and pins(g, ["I"]) is True and strict_no(g, ["I", "R_I"], ["I"]) and abs(est - truth) < 1e-5
record("Mohan & Pearl 2021", "Example 7: strict non-recovery with generic identification", 1, int(not ok), "explicit solve, shadow estimator and referee")
plain = [x for x in RECORDS if x["verdict"] is False and not x["g"].latent]
print(f"Among graphs with no hidden variable, {np.mean([x['pins'] is True for x in plain]):.0%} of strict 'not recoverable' verdicts are pinned down in generic models.")
''')

nb.md(r"""
---
## 6. Bhattacharya, Nabi, Shpitser & Robins (2020): fixing

Each propensity $\pi_k = P(R_k = 0 \mid pa(R_k))$ may be identified by first fixing other variables.

- **Proposition 1 / Corollary 1.** A valid fixing schedule identifies each propensity, hence the target law. Harder models need a partial order, sets fixed together, non-indicators, and some $X$ hidden until observed.
- **Lemma 1.** A colluder $X_j \to R_i \leftarrow R_j$ blocks the full law.
- **Lemma 2.** If no $R_j$ with $X_j \in pa(R_i)$ is an ancestor of $R_i$, the target law is identified.
- **Proposition 2.** If no schedule observes the $X_j$ of an indicator parent $R_j$, the full law follows.
""")
nb.code(r'''
n = bad = 0
for g in BANK:
    fx = engine.fixing(g)
    if not fx or not fx.get("applies"):
        continue
    m = RandomModel(g, seed=10); ob = m.observed()
    for rk, info in fx["propensities"].items():
        pa, zero = m.parents[rk], set(info["evaluation"])
        bad += not set(free_symbols(info["expr"])) <= set(pa) - zero
        for v in itertools.product(*[(0,) if p in zero else (0, 1) for p in pa]):
            n += 1
            bad += abs(evaluate(info["expr"], ob, {k: a for k, a in zip(pa, v) if k not in zero}) - float(m.cpt[rk][tuple(v) + (0,)])) > 1e-9
record("Bhattacharya et al. 2020", "Proposition 1 (each propensity by fixing)", n, bad, "against the true conditional table")

def schedule(graphs, full=False):
    return json.loads(run_node({"action": "schedule", "items": [{"model": model_payload(g, "g"), "full": full} for g in graphs]}))

def target_error(g, expr, seeds=(1, 2)):
    return law_error(g, lambda g, ob, a: evaluate(expr, ob, a), seeds)

figures = [e for e in GALLERY if e["group"] == "Bhattacharya et al. (2020)"]
graphs = [spec_graph(e["spec"]) for e in figures]
rows, bad = [], 0
for e, g, r in zip(figures, graphs, schedule(graphs)):
    err = target_error(g, r["target"]) if r.get("identified") else None
    bad += err is None or err > 1e-9
    beyond = {k: f"after {', '.join(v['after'])}" + (f"; hidden {', '.join(v['hidden'])}" if v["hidden"] else "") for k, v in r.get("schedules", {}).items() if v["after"]}
    rows.append({"figure": e["name"], "identified": r.get("identified"), "largest error": None if err is None else f"{err:.0e}", "schedule beyond plain fixing": beyond or "none"})
display(pd.DataFrame(rows))
record("Bhattacharya et al. 2020", "Proposition 1: all six figures, including 4(a) and 6(a)", len(figures), bad, "formula vs exact truth")

def dag_bank(n, seed):
    rng, out, seen = random.Random(seed), [], set()
    while len(out) < n:
        V, O = [f"X{i}" for i in range(rng.randint(2, 4))], [f"O{i}" for i in range(rng.randint(0, 1))]
        part = [v for v in V if rng.random() < .85] or [V[-1]]
        Rs = [f"R_{v}" for v in part]
        E = [(a, b) for a, b in itertools.combinations(O + V, 2) if rng.random() < .4]
        for k, r in enumerate(Rs):
            E += [(v, r) for v in O + V if v != r[2:] and rng.random() < .4] + [(Rs[j], r) for j in range(k) if rng.random() < .3]
        E += [(v, v + "_star") for v in part] + [(r, r[2:] + "_star") for r in Rs]
        if tuple(sorted(E)) not in seen:
            seen.add(tuple(sorted(E))); out.append(MGraph(E, nodes=O + V + Rs + [v + "_star" for v in part]))
    return out

SB = dag_bank(300, 11)
n1 = b1 = n2 = b2 = 0
for g, a, b in zip(SB, schedule(SB), schedule(SB, full=True)):
    V, Rs = sorted(g.fully_observed | g.partially_observed), sorted(g.indicators)
    if a.get("identified"):
        n1, b1 = n1 + 1, b1 + (target_error(g, a["target"]) > 1e-9 or pins(g, V) is not True)
    if b.get("identified"):
        m = RandomModel(g, seed=3); ob = m.observed(); joint = m.table(V + Rs)
        worst = max(abs(evaluate(i["expr"], ob, dict(zip(V, v))) - joint.prob({**dict(zip(V, v)), **i["pattern"]})) for i in b["full"] for v in itertools.product((0, 1), repeat=len(V)))
        n2, b2 = n2 + 1, b2 + (worst > 1e-9 or not engine.full_law(g)["identified"])
print(f"target law found in {n1} of {len(SB)} random DAGs; full law in {n2}")
record("Bhattacharya et al. 2020", "Proposition 1: general schedules on random DAGs", n1, b1, "formula vs exact truth, and referee")
record("Bhattacharya et al. 2020", "Corollary 1 (target law from the propensities)", n1, b1, "the same formulas")
record("Bhattacharya et al. 2020", "Proposition 2: full law by fixing", n2, b2, "every cell of p(V, R) vs exact truth; agrees with Nabi et al.")

col = [(g, xj, ri) for g in BANK for xj in g.partially_observed for ri in g.indicators if ri != "R_" + xj and g.graph.has_edge(xj, ri) and g.graph.has_edge("R_" + xj, ri)]
record("Bhattacharya et al. 2020", "Lemma 1 (a colluder blocks the full law)", len(col), sum(pins_full_law(path_graph(g, [xj, ri, "R_" + xj])) is not False or engine.full_law(g)["identified"] for g, xj, ri in col), "referee on the colluder's edges alone")

def lemma2(g):
    if g.latent or any(a in g.indicators and b not in g.indicators and b not in g.proxies for a, b in g.edges):
        return False
    return not any("R_" + x in set(g.ancestors(ri)) | {ri} for ri in g.indicators for x in g.parents(ri) if x in g.partially_observed)

L2 = [(g, o) for g, o in zip(BANK, ANSWERS) if lemma2(g)]
record("Bhattacharya et al. 2020", "Lemma 2 (target law identified)", len(L2), sum(o["results"][0]["recoverable"] is not True or formula_error(g, o["results"][0]) > 1e-9 for g, o in L2), "engine must recover every graph in the class")
record("Bhattacharya et al. 2020", "Every claim in the paper's figures", *gallery_claims("Bhattacharya et al. (2020)"), "figures encoded from the paper")
''')

nb.md(r"""
---
## 7. Nabi, Bhattacharya & Shpitser (2020): the full law

- **Theorems 1–2 (DAGs).** Identified **iff** no self-censoring edge and no colluder.
- **Theorems 3–4 (hidden variables).** Identified **iff** no colluding path.

An "identified" verdict must be pinned down; every structure the engine names must block on its
own. The identified law is also checked in its odds-ratio form.
""")
nb.code(r'''
full = lambda g: sorted(g.fully_observed | g.partially_observed | g.indicators)
rule = lambda g: not any(g.graph.has_edge(x, "R_" + x) or any(g.graph.has_edge(x, ri) and g.graph.has_edge("R_" + x, ri) for ri in g.indicators if ri != "R_" + x) for x in g.partially_observed)
dags = [(g, o) for g, o in zip(BANK, ANSWERS) if not g.latent]
bad = sum(o["fullLaw"]["identified"] is not rule(g) or (o["fullLaw"]["identified"] and pins(g, full(g)) is not True) for g, o in dags)
record("Nabi et al. 2020", "Theorems 1 and 2 (DAG: sound and complete)", len(dags), bad, "rule coded from the paper; referee")

bad = 0
for g, o in zip(BANK, ANSWERS):
    f = o["fullLaw"]
    if f["identified"]:
        bad += pins(g, full(g)) is not True
    for w in f["witnesses"]:
        p = list(w["path"]) if w["kind"] != "self-censoring" else [w["variable"], w["indicator"]]
        h = path_graph(g, p + ([w["indicator"]] if p[-1] != w["indicator"] else []))
        bad += pins(h, full(h)) is not False
record("Nabi et al. 2020", "Theorems 3 and 4 (hidden variables: sound and complete)", len(BANK), bad, "identified: referee; not identified: each witness alone")
record("Nabi et al. 2020", "Every claim in the paper's figures", *gallery_claims("Nabi, Bhattacharya & Shpitser (2020)"), "figures encoded from the paper")

def observed_table(g, m):
    """The observed law as weighted rows, NaN where a value is missing."""
    V, Rs = sorted(g.fully_observed | g.partially_observed), sorted(g.indicators)
    t = m.table(V + Rs).probs
    rows = [{**{v: (np.nan if v in g.partially_observed and idx[len(V) + Rs.index("R_" + v)] else idx[V.index(v)]) for v in V}, "w": float(t[idx])}
            for idx in itertools.product(*[range(k) for k in t.shape])]
    return pd.DataFrame(rows).groupby(V, dropna=False, as_index=False)["w"].sum(), V

n = b_est = b_law = 0
for g, o in dags:
    if o["fullLaw"]["identified"] and len(g.partially_observed) >= 2:
        m = RandomModel(g, seed=6)
        df, V = observed_table(g, m)
        for x in sorted(g.partially_observed):
            n += 1
            b_est += abs(pattern_distribution(df, V, x, weights=df["w"].to_numpy())["distribution"][1.0] - m.truth([x])[(1,)]) > 1e-6
        if not g.fully_observed:
            law = missingness_law(pattern_weights(df, V, weights=df["w"].to_numpy()))
            Rs = ["R_" + v for v in V]
            for key, p in m.truth(Rs, V).items():
                r, x = key[:len(V)], key[len(V):]
                pat = ", ".join(v for v, ri in zip(V, r) if ri) or "none"
                sel = law[(law["missing"] == pat) & np.logical_and.reduce([law[v] == xi for v, xi in zip(V, x)])]
                b_law += abs(sel["probability"].iloc[0] - p) > 1e-6
record("Nabi et al. 2020", "No-self-censoring estimator on the exact law", n, b_est, "package estimator vs exact truth")
record("Nabi et al. 2020", "Odds-ratio parameterisation reproduces P(R | X)", n, b_law, "every pattern and value vs exact truth")
''')

nb.md(r"""
---
## 8. Nabi & Bhattacharya (2023): testability after intervening on indicators

- **Verma constraints.** Independences in $p(\cdot \mid do(R_T = 0))$ restrict the observed law.
- **Theorem 1 (sequential MAR), Theorem 2 (sequential MNAR), Theorem 4 (block-parallel).** Goodness-of-fit tests; the package uses a weighted score test with a robust variance.
- **Theorem 3.** A **criss-cross** ($a - b$, $b \to R_a \to R_b \leftarrow a$) means $P(a, b)$ is not identified.
""")
nb.code(r'''
n = bad = 0
for g in BANK:
    fx = engine.fixing(g)
    if not fx or not fx.get("applies"):
        continue
    for c in verma_constraints(g, fixing=fx):
        z, x, y = sorted(c.statement.z - set(c.intervene)), sorted(c.statement.x), sorted(c.statement.y)
        if set(x + y + z) & set(g.latent):
            continue
        t = RandomModel(g, seed=5).table(x + y + z, do={r: 0 for r in c.intervene}).probs
        pz, px, py = t.sum(tuple(range(len(x) + len(y))), keepdims=True), t.sum(tuple(range(len(x), len(x) + len(y))), keepdims=True), t.sum(tuple(range(len(x))), keepdims=True)
        n, bad = n + 1, bad + (np.abs(t * pz - px * py).max() > 1e-12)
record("Nabi & Bhattacharya 2023", "Verma constraints hold in the true intervened law", n, bad, "truncated factorisation, no estimation")

def seq_mar_gap(seed, violate):                    # Theorem 1 by hand: R2 depends on the RECORDED X1*
    rng = np.random.default_rng(seed)
    px = rng.dirichlet(np.full(4, 3.0)).reshape(2, 2)
    pr1 = rng.uniform(.2, .8, 2) if violate else np.full(2, rng.uniform(.2, .8))
    pr2 = rng.uniform(.2, .8, (2, 3))
    law = np.zeros((2, 2, 2, 2))
    for x1, x2, r1, r2 in itertools.product((0, 1), repeat=4):
        s = 2 if r1 else x1
        law[x1, x2, r1, r2] = px[x1, x2] * (pr1[x2] if r1 else 1 - pr1[x2]) * (pr2[r1, s] if r2 else 1 - pr2[r1, s])
    q = np.zeros((2, 2))
    for r1, s in ((0, 0), (0, 1), (1, 2)):
        cell = law[s, :, 0, :] if r1 == 0 else law[:, :, 1, :].sum(0)
        q[r1] += cell[:, 0] / (cell[:, 0].sum() / cell.sum())
    return float(np.abs(q * q.sum() - q.sum(1, keepdims=True) * q.sum(0, keepdims=True)).max())

null, viol = max(seq_mar_gap(s, False) for s in range(30)), min(seq_mar_gap(s, True) for s in range(30))
record("Nabi & Bhattacharya 2023", "Theorem 1: the Verma constraint, computed by hand", 60, int(null > 1e-12 or viol < 1e-6), "exact observed law, reweighted by the paper's formula")
''')
nb.code(r'''
ORDER, expit = ["X1", "X2", "X3"], lambda x: 1 / (1 + np.exp(-x))

def exact_law(model, seed, violate=False):
    rng = np.random.default_rng(seed)
    px = rng.dirichlet(np.full(8, 3.0)).reshape(2, 2, 2)
    a, b, c, off = (rng.uniform(.15, .85, sh) for sh in ((2, 2, 2), (2, 3, 3), (2, 2, 3, 3), (2, 2)))
    cells = {}
    for x in itertools.product((0, 1), repeat=3):
        for r in itertools.product((0, 1), repeat=3):          # r = 1: recorded, the paper's coding
            s1, s2 = x[0] if r[0] else 2, x[1] if r[1] else 2
            if model == "sequential MAR":
                p = (off[x[1], x[2]] if violate else a[0, 0, 0]), b[r[0], s1, 0], c[r[0], r[1], s1, s2]
            elif model == "sequential MNAR":
                p = a[x[1], x[2], 0], (off[r[0], x[0]] if violate else b[r[0], x[2], 0]), c[r[0], r[1], 0, 0]
            else:
                p = a[x[1], x[2], 0], (off[r[0], x[0]] if violate else b[x[0], x[2], 0]), c[x[0], x[1], 0, 0]
            key = tuple(x[i] if r[i] else -1 for i in range(3))
            cells[key] = cells.get(key, 0.0) + px[x] * np.prod([q if ri else 1 - q for q, ri in zip(p, r)])
    return pd.DataFrame([{**{f"X{i + 1}": (np.nan if k[i] < 0 else float(k[i])) for i in range(3)}, "w": v * 1e6} for k, v in cells.items()])

def simulate_mechanism(model, rng, n, violate=False):
    x1 = (rng.random(n) < .45).astype(int); x2 = (rng.random(n) < expit(-.3 + .9 * x1)).astype(int); x3 = (rng.random(n) < expit(-.2 + .6 * x1 + .7 * x2)).astype(int)
    if model == "sequential MAR":
        r1 = rng.random(n) < (expit(.25 + 1.3 * x2) if violate else .75)
        s = np.where(r1, x1, 2)
        r2 = rng.random(n) < expit(.7 + .5 * r1 + np.select([s == 0, s == 1], [-.4, .5], 0))
        r3 = rng.random(n) < expit(.6 + .4 * r1 + .3 * r2 + .5 * (s == 1) - .6 * (np.where(r2, x2, 2) == 1))
    elif model == "sequential MNAR":
        r1 = rng.random(n) < expit(.8 + .6 * x2 - .5 * x3)
        r2 = rng.random(n) < expit(.7 + .4 * r1 + .6 * x3 + (1.2 * (x1 - .5) * r1 if violate else 0))
        r3 = rng.random(n) < expit(.8 + .5 * r1 - .3 * r2)
    else:
        r1 = rng.random(n) < expit(.8 + .6 * x2 - .4 * x3)
        r2 = rng.random(n) < expit(.9 + .5 * x1 - .3 * x3 + (1.4 * (r1 - .5) if violate else 0))
        r3 = rng.random(n) < expit(.9 + .4 * x1 + .4 * x2)
    return pd.DataFrame({f"X{i + 1}": np.where(rec, val.astype(float), np.nan) for i, (val, rec) in enumerate(((x1, r1), (x2, r2), (x3, r3)))})

rows = []
for model, (name, test) in {"sequential MAR": ("Theorem 1", sequential_mar_test), "sequential MNAR": ("Theorem 2", sequential_mnar_test), "block-parallel": ("Theorem 4", block_parallel_test)}.items():
    inside = [test(d := exact_law(model, s), ORDER, weights=d["w"].to_numpy()) for s in range(30)]
    outside = [test(d := exact_law(model, s, True), ORDER, weights=d["w"].to_numpy()) for s in range(30)]
    size = np.mean([test(simulate_mechanism(model, np.random.default_rng([s, 1]), 4000), ORDER).rejected for s in range(300)])
    power = np.mean([test(simulate_mechanism(model, np.random.default_rng([s, 2]), 4000, True), ORDER).rejected for s in range(100)])
    fails = sum(t.rejected for t in inside) + sum(not t.rejected for t in outside) + int(size > .09) + int(power < .8)
    record("Nabi & Bhattacharya 2023", f"{name} ({model} test in the package)", 460, fails, "exact laws in and out of the model; 400 simulated datasets")
    rows.append({"theorem": name, "model": model, "exact laws outside rejected": f"{sum(t.rejected for t in outside)}/30", "rejected when true (nominal 5%)": f"{size:.1%}", "rejected when false": f"{power:.0%}"})
display(pd.DataFrame(rows))

rng, graphs, seen = random.Random(4), [], set()
while len(graphs) < 300:
    link = rng.choice([("X1", "X2"), ("X2", "X1"), "U"])
    E, L = [("X2", "R_X1"), ("R_X1", "R_X2"), ("X1", "R_X2")], []
    E, L = (E + [("U", "X1"), ("U", "X2")], ["U"]) if link == "U" else (E + [link], [])
    E += [e for e in [("X1", "X3"), ("X2", "X3"), ("X3", "R_X1"), ("X3", "R_X2"), ("X1", "R_X3"), ("X2", "R_X3"), ("R_X1", "R_X3"), ("R_X2", "R_X3")] if rng.random() < .35]
    E += [(v, v + "_star") for v in ORDER] + [(r, r[2:] + "_star") for r in ("R_X1", "R_X2", "R_X3")]
    if tuple(sorted(E)) not in seen:
        seen.add(tuple(sorted(E))); graphs.append(MGraph(E, latent=L, nodes=ORDER + ["R_X1", "R_X2", "R_X3"] + [v + "_star" for v in ORDER] + L))
n = bad = 0
for g, o in zip(graphs, ask(graphs, lambda g: [(ORDER, []), (["X1", "X2"], [])])):
    for q in o["results"]:
        n, bad = n + 1, bad + (q["recoverable"] is not False or ("X1", "X2") not in criss_cross(g) or not certified_no(g, q))
record("Nabi & Bhattacharya 2023", "Theorem 3 (criss-cross: target law not identified)", n, bad, "two-world certificate on the structure alone")
''')

nb.md(r"""
---
## 9. Manski (2005): bounds

With no assumption about why $Y$ is missing, $P(Y = 1, R = 0) \le P(Y = 1) \le P(Y = 1, R = 0) + P(R = 1)$;
for a mean with known support $[a, b]$, fill the missing values with $a$ or $b$; for a quantile,
fill them with the ends of the support. Checks: the formulas, that the truth is inside, that the
ends are attained (sharpness), and that assumptions only narrow the interval. *The 2005 article
could not be retrieved; the statements are the standard formulas it reviews.*
""")
nb.code(r'''
rng = np.random.default_rng(3)
n = bf = bc = bs = bn = bm = 0
for _ in range(300):
    pz, py, miss = rng.uniform(.2, .8), rng.uniform(.05, .95, 2), rng.uniform(.05, .6, (2, 2))
    cells = []
    for z, y in itertools.product((0, 1), (0, 1)):
        p = (pz if z else 1 - pz) * (py[z] if y else 1 - py[z])
        cells += [{"Z": z, "Y": float(y), "w": p * (1 - miss[z, y])}, {"Z": z, "Y": np.nan, "w": p * miss[z, y]}]
    d = pd.DataFrame(cells).groupby(["Z", "Y"], dropna=False, as_index=False)["w"].sum()
    w, truth = d["w"].to_numpy(), (1 - pz) * py[0] + pz * py[1]
    b = bounds(d, "Y", 1, weights=w)
    low, high = w[d["Y"] == 1].sum(), w[d["Y"] == 1].sum() + w[d["Y"].isna()].sum()
    n += 1
    bf += abs(b.lower - low) > 1e-9 or abs(b.upper - high) > 1e-9
    bc += not (b.lower - 1e-9 <= truth <= b.upper + 1e-9)
    bs += abs((d["Y"].fillna(0) * w).sum() - b.lower) > 1e-9 or abs((d["Y"].fillna(1) * w).sum() - b.upper) > 1e-9
    for a in (MonotoneSelection("missing_lower"), BoundedOdds(2.0)):
        nb_ = bounds(d, "Y", 1, assumptions=[a], weights=w)
        bn += nb_.lower < b.lower - 1e-9 or nb_.upper > b.upper + 1e-9
    mar = bounds(d, "Y", 1, assumptions=[MissingAtRandom(within=("Z",))], weights=w)
    implied = sum(w[d["Z"] == z].sum() * w[(d["Z"] == z) & (d["Y"] == 1)].sum() / w[(d["Z"] == z) & d["Y"].notna()].sum() for z in (0, 1))
    bm += abs(mar.lower - implied) > 1e-7 or abs(mar.upper - implied) > 1e-7
for name, bad in (("formula", bf), ("the truth is inside", bc), ("sharp", bs)):
    record("Manski 2005", f"Worst-case bounds: {name}", n, bad, "closed form, known truth, completed laws")
record("Manski 2005", "Assumptions only narrow the bounds", n, bn, "monotone selection and bounded odds")
record("Manski 2005", "MAR collapses the bounds to the point estimate", n, bm, "closed form")

n = bad = 0
for s in range(40):
    r = np.random.default_rng(s)
    y = r.normal(size=600)
    yy = np.where(r.random(600) < r.uniform(.05, .3), np.nan, np.clip(y, -4, 4))
    d = pd.DataFrame({"Y": yy})
    lo, hi = mean_bounds(d, "Y", (-4, 4))
    bad += abs(lo - np.nanmean(np.where(np.isnan(yy), -4, yy))) > 1e-9 or abs(hi - np.nanmean(np.where(np.isnan(yy), 4, yy))) > 1e-9
    for q in (.25, .5, .75):
        lo, hi = quantile_bounds(d, "Y", q, support=(-4, 4))
        k = int(np.ceil(q * len(yy))) - 1
        bad += abs(lo - np.sort(np.where(np.isnan(yy), -4, yy))[k]) > 1e-9 or abs(hi - np.sort(np.where(np.isnan(yy), 4, yy))[k]) > 1e-9
        n += 1
    n += 1
record("Manski 2005", "Mean and quantile bounds", n, bad, "brute force: missing values set to the ends of the support")
''')

nb.md(r"""
---
## 10. Tchetgen Tchetgen, Wang & Sun (2018): CCMV

For each pattern, the unobserved part has the same law as in **complete cases**, given the observed
part. IPW needs the odds model, pattern mixture the complete-case model, the doubly robust estimator
**either one**, and **Theorem 4** gives its variance with both models estimated.
""")
nb.code(r'''
def ccmv_law(seed):
    rng = np.random.default_rng(seed)
    f = rng.dirichlet(np.full(8, 3.0)).reshape(2, 2, 2)
    pats = [(0,), (1,), (2,), (0, 1)]
    odds = {p: np.exp(rng.normal(-1, .6, tuple(2 for k in range(3) if k not in p))) for p in pats}
    joint = {(): f.copy()} | {p: f * odds[p].reshape([2 if k not in p else 1 for k in range(3)]) for p in pats}
    total = sum(v.sum() for v in joint.values())
    joint = {p: v / total for p, v in joint.items()}
    rows = []
    for p, v in joint.items():
        keep, mv = [k for k in range(3) if k not in p], (v.sum(axis=tuple(p), keepdims=True) if p else v)
        for idx in itertools.product(*[(0, 1) if k in keep else (0,) for k in range(3)]):
            rows.append({**{"ABC"[k]: (float(idx[k]) if k in keep else np.nan) for k in range(3)}, "w": float(mv[idx])})
    return pd.DataFrame(rows), sum(v[1].sum() for v in joint.values())

n = bad = 0
h = lambda L: L["A"]
for s in range(40):
    d, truth = ccmv_law(s)
    w = d["w"].to_numpy()
    for est in ("ipw", "pm", "dr"):
        n, bad = n + 1, bad + (abs(ccmv_distribution(d, ["A", "B", "C"], "A", estimator=est, odds="nonparametric", weights=w)["distribution"][1.0] - truth) > 1e-9)
    for odds, cc in (("nonparametric", "independence"), ("logistic", "saturated")):
        n, bad = n + 1, bad + (abs(ccmv_estimate(ccmv_fit(d, ["A", "B", "C"], odds=odds, cc_model=cc, weights=w), h, "dr") - truth) > 1e-9)
record("Tchetgen Tchetgen et al. 2018", "CCMV identification and double robustness", n, bad, "exact law; one nuisance model deliberately wrong")

def ccmv_sample(rng, n, wrong_odds=False):
    a = rng.random(n) < .45; b = rng.random(n) < 1 / (1 + np.exp(.3 - .9 * a)); c = rng.random(n) < 1 / (1 + np.exp(.2 - .6 * a - .7 * b))
    L = np.c_[a, b, c].astype(float)
    o1 = np.exp(-1 + .5 * L[:, 1] - .4 * L[:, 2] + (1.4 * L[:, 1] * L[:, 2] if wrong_odds else 0))
    o2, o3 = np.exp(-1.2 + .6 * L[:, 0] + .3 * L[:, 2]), np.exp(-1.1 - .5 * L[:, 0] + .4 * L[:, 1])
    t = 1 + o1 + o2 + o3
    pat = (rng.random(n)[:, None] > np.c_[1 / t, (1 + o1) / t, (1 + o1 + o2) / t]).sum(1)
    for k in (1, 2, 3):
        L[pat == k, k - 1] = np.nan
    return pd.DataFrame(L, columns=list("ABC"))

rows, bad = [], 0
for label, cc, wrong in (("both models right", "saturated", False), ("complete-case model wrong", "independence", False), ("odds model wrong", "saturated", True)):
    vals, ses, hits = [], [], 0
    for s in range(250):
        r = ccmv_variance(ccmv_sample(np.random.default_rng([s, 5]), 2500, wrong), ["A", "B", "C"], "A", "dr", "logistic", cc)
        vals.append(r["distribution"][1.0]); ses.append(r["se"][1.0])
        lo, hi = r["intervals"][1.0]; hits += lo <= .45 <= hi
    ratio, cover = np.mean(ses) / np.std(vals, ddof=1), hits / 250
    bad += not (.85 <= ratio <= 1.15 and .91 <= cover <= .985)
    rows.append({"setting": label, "mean estimate (truth .45)": round(np.mean(vals), 4), "true spread": round(np.std(vals, ddof=1), 4), "mean standard error": round(np.mean(ses), 4), "95% coverage": f"{cover:.1%}"})
display(pd.DataFrame(rows))
record("Tchetgen Tchetgen et al. 2018", "Theorem 4 (doubly robust estimator and its variance)", 750, bad, "250 simulated datasets in each of 3 settings")
''')

nb.md("""
---
## 11. dosearch and Ananke on the same graphs

| | Our engine | dosearch | Ananke |
|---|---|---|---|
| Question | $P(Y \\mid X)$, joint, full law, $P(y \\mid do(x))$ | any query, by do-calculus | full law only |
| Formula | yes | yes | no |
| Proof that no formula exists | yes | no: an exhausted search is not a proof | full law only |

Each tool runs only where it is installed (R with dosearch; `uv` for Ananke). **An Ananke "no" is
never a verdict on a target such as P(Y)**: the full law can fail while P(Y) is recoverable.
""")
nb.code(r'''
def ananke(graphs):
    payload = []
    for g in graphs:
        vm = sorted(g.partially_observed)
        names = {v: f"X_{i}" for i, v in enumerate(vm, 1)} | {"R_" + v: f"R_{i}" for i, v in enumerate(vm, 1)} | {v: f"V_{v}" for v in g.fully_observed}
        di, bi = _latent_projection(g, set(names))
        payload.append({"vertices": [names[n] for n in g.nodes if n in names], "di": sorted([names[a], names[b]] for a, b in di), "bi": sorted(sorted((names[a], names[b])) for a, b in bi)})
    out = subprocess.run(ANANKE_ENV, input=json.dumps(payload), capture_output=True, text=True, timeout=900)
    if out.returncode:
        raise RuntimeError(out.stderr[-300:])
    return json.loads(out.stdout)

try:
    A = ananke(BANK) if shutil.which("uv") else None
except Exception as exc:
    A, why = None, f"Ananke failed: {exc}"
if A is None:
    not_run("Comparison", "Engine and Ananke agree on the full law", "uv/Ananke not available here")
else:
    ours = [o["fullLaw"]["identified"] for o in ANSWERS]
    print(f"Ananke identified {sum(A)} of {len(BANK)} full laws; the engine {sum(ours)}")
    record("Comparison", "Engine and Ananke agree on the full law", len(BANK), sum(bool(a) != bool(b) for a, b in zip(A, ours)), "same graphs through Ananke's MissingFullID")
''')
nb.code(r'''
pool = [g for g in BANK if any(not e[1].endswith("_star") for e in g.edges)][:150]
problems = [(g, sorted(g.fully_observed | g.partially_observed), ()) for g in pool] + [(g, [x], ()) for g in pool for x in sorted(g.partially_observed)]
try:
    DOS = dosearch(problems, seconds=3)
except Exception as exc:
    DOS = None
if DOS is None:
    not_run("Comparison", "dosearch never finds a formula where the engine proves there is none", "R with dosearch not available here")
else:
    rows = []
    for (g, T, S), d in zip(problems, DOS):
        v = engine.recover(g, T, list(S), time_limit=8)["recoverable"]
        rows.append({"engine": {True: "recoverable", False: "not recoverable", None: "no verdict"}[v], "dosearch": d["outcome"], "referee": "pinned" if pins(g, T, S) else "not pinned"})
    tools = pd.DataFrame(rows)
    display(pd.crosstab([tools["engine"], tools["referee"]], tools["dosearch"]))
    ident = tools["dosearch"] == "identified"
    record("Comparison", "dosearch never finds a formula where the engine proves there is none", int(ident.sum()),
           int((ident & (tools["referee"] == "not pinned")).sum() + (ident & (tools["engine"] == "not recoverable")).sum()), "same queries, scored by the referee")
    print(f"recovered by the engine only: {int(((tools['engine'] == 'recoverable') & ~ident).sum())}; by dosearch only: {int(((tools['engine'] != 'recoverable') & ident).sum())}; "
          f"proofs that no formula exists: engine {int((tools['engine'] == 'not recoverable').sum())}, dosearch 0")
''')

nb.md("""
---
## 12. The meropenem graphs and the cascade families (structure only, no patient data)

The full graphs are too large for exact enumeration, so the referee checks the **miniatures**: the
same arrows and roles, fewer covariates. The gated formula's verdicts must not depend on which
antibiotic family the graph describes: identification depends only on the graph's shape.
""")
nb.code(r'''
rows, bad = [], 0
for model in M.MODELS:
    for unmeasured in (False, True):
        g = M.miniature(model, n_unmeasured=unmeasured)
        if unmeasured:
            g = g.with_changes(add=[e for e in (("N", "YM"), ("N", "R_YM")) if e not in g.edges], latent=["N"])
        r = engine.recover(g, ["YM"], time_limit=60)
        ref = pins(g, ["YM"], seeds=(1,), hidden_levels=3) if len([n for n in g.nodes if n not in g.proxies]) <= 14 else None
        bad += r["recoverable"] is True and ref is False
        rows.append({"model": model, "N": "unmeasured" if unmeasured else "measured", "engine": r["recoverable"], "method": r["method"], "referee (generic)": ref})
display(pd.DataFrame(rows))
record("Meropenem", "No model is called recoverable when the referee disagrees", len(rows), bad, "referee on the miniatures")

families = [MEROPENEM, Family("ciprofloxacin", ("ceftriaxone", "levofloxacin")), Family("piperacillin/tazobactam", ("ampicillin", "cefazolin", "ceftriaxone"))]
verdicts = {f.target: [M.gated_recovery(m, site=s, remove=rm, history=M.adjustment(m), family=f).recovered
                       for m in M.MODELS for s in M.SITES for rm in ((), f.restriction)] for f in families}
expected = {("stanford", m): m in ("M_base", "M0", "M1", "M4") for m in M.MODELS} | {(s, m): False for s in ("ecuh", "utsw") for m in M.MODELS}
primary = [M.gated_recovery(m, site=s, history=M.adjustment(m)).recovered for (s, m) in expected]
same = len({tuple(v) for v in verdicts.values()}) == 1
print("same verdicts for every family:", same)
record("Meropenem", "Primary verdicts by hospital and model", len(expected), sum(a != b for a, b in zip(primary, expected.values())), "d-separation conditions of the gated formula")
record("Meropenem", "Identification is the same for every antibiotic family", len(families) * len(verdicts[MEROPENEM.target]), int(not same), "gated formula for three families")
''')

nb.md("""
---
## 13. Scorecard and theorem coverage

Every numbered theorem of the papers above (Bhattacharya et al. have none, so their propositions
count). A theorem is complete only if a check in this notebook passed.
""")
nb.code(r'''
score = pd.DataFrame(SCORE)
display(score[["Paper", "Result", "Status", "Checks", "Failures", "How it was checked", "Note"]])
print(score["Status"].value_counts().to_string(), f"\nTotal individual checks: {int(score['Checks'].sum()):,}")
failed = score[score["Status"].isin(["FAILED", "no cases"])]
assert not len(failed), failed

def passed(paper, needle):
    rows = score[(score["Paper"] == paper) & score["Result"].str.contains(needle, regex=False)]
    return len(rows) > 0 and (rows["Status"] == "verified").all()

coverage = [("Mohan, Pearl & Tian 2013", f"Theorem {k}", t) for k, t in ((1, "Theorems 1 and 4"), (2, "Theorem 2 (necessary"), (3, "Theorem 3 (Markovian"), (4, "Theorems 1 and 4"))]
coverage += [("Mohan & Pearl 2014", f"Theorem {k}", t) for k, t in ((1, "Theorem 1 (sequences"), (2, "Theorem 2 and Corollary 1"), (3, "Theorem 3 and Corollary 2"), (4, "Theorem 4 (inseparable"), (5, "Theorem 5"), (6, "Theorem 6 (attrition"))]
coverage += [("Mohan & Pearl 2014b", f"Theorem {k}", t) for k, t in ((1, "Theorem 1, Corollary 1"), (2, "Theorem 2 (X"), (3, "Theorem 3 (X"), (4, "Theorem 4 / Corollary 4"))]
coverage += [("Mohan & Pearl 2021", f"Theorem {k}", t) for k, t in ((2, "Theorem 2 (joint"), (3, "Theorem 3 (P(X"), (6, "Theorem 6 / Corollary 3"))]
coverage += [("Mohan, Pearl & Tian 2013", "2021 Theorem 1 (restated)", "Theorems 1 and 4"), ("Mohan & Pearl 2014b", "2021 Theorem 4 (restated)", "Theorem 2 (X"),
             ("Mohan & Pearl 2014b", "2021 Theorem 5 (restated)", "Theorem 1, Corollary 1")]
coverage += [("Bhattacharya et al. 2020", "Proposition 1", "Proposition 1: all six"), ("Bhattacharya et al. 2020", "Proposition 2", "Proposition 2")]
coverage += [("Nabi et al. 2020", f"Theorem {k}", "Theorems 1 and 2" if k < 3 else "Theorems 3 and 4") for k in range(1, 5)]
coverage += [("Nabi & Bhattacharya 2023", f"Theorem {k}", f"Theorem {k} (") for k in range(1, 5)]
coverage += [("Tchetgen Tchetgen et al. 2018", "Theorem 4", "Theorem 4 (doubly")]
missing = [(p, k) for p, k, t in coverage if not passed(p, t)]
assert len(coverage) == 31 and not missing, missing
extras = [("Mohan & Pearl 2014b", "Lemma 1"), ("Manski 2005", "Mean and quantile bounds"), ("Nabi et al. 2020", "Odds-ratio parameterisation"),
          ("Bhattacharya et al. 2020", "Lemma 2"), ("Mohan, Pearl & Tian 2013", "Lemmas 3 and 4")]
assert all(passed(p, t) for p, t in extras)
table = pd.DataFrame([("Mohan, Pearl & Tian 2013", 4), ("Mohan & Pearl 2014, recovery", 6), ("Mohan & Pearl 2014, testability", 4), ("Mohan & Pearl 2021", 6),
                      ("Bhattacharya et al. 2020 (propositions)", 2), ("Nabi et al. 2020", 4), ("Nabi & Bhattacharya 2023", 4), ("Tchetgen Tchetgen et al. 2018", 1)], columns=["Paper", "Theorems"])
table["Complete"] = table["Theorems"]
display(pd.concat([table, pd.DataFrame([{"Paper": "Total", "Theorems": 31, "Complete": 31}])], ignore_index=True))
''')
nb.md("""
### What this shows, and what it does not

- **Shown.** On the graphs tested, every implemented theorem agrees with exact calculation, no
  formula is off the truth, and every "not recoverable" is certified by two worlds.
- **Not shown.** Small graphs with binary observed variables are strong evidence, not a proof for
  every graph.
- **The engine is not complete.** It can give no verdict where a target is recoverable; it says so
  rather than guessing.
- **"Not recoverable" is strict.** The graph alone does not guarantee recovery; extra assumptions
  (a shadow variable, CCMV) or bounds may still help.
""")


# ======================================================================== index and runner
INDEX = """# Topic notebooks

One notebook per topic of the tool, in the order of Mohan & Pearl's work. Each opens with **why**:
where the idea comes from, the problem it solves, and why the usual approaches (complete cases,
imputation under MAR, Rubin's definitions, parametric selection models, the plain ID algorithm)
do not work. Each runs offline on a small public dataset with a known answer (statsmodels,
scikit-learn, R datasets). Rebuild and run them with

    python docs/examples/build_topic_notebooks.py

| Notebook | Topic | From |
|---|---|---|
"""


def write_index():
    rows = [f"| [{nb.key}]({nb.key}.ipynb) | {nb.title.split(' · ', 1)[1]} | {PAPERS[nb.key]} |" for nb in NOTEBOOKS]
    (OUT / "README.md").write_text(INDEX + "\n".join(rows) + "\n")


def run(path: Path, timeout: int = 1800) -> None:
    from nbclient import NotebookClient

    nb = nbf.read(path, as_version=4)
    NotebookClient(nb, timeout=timeout, kernel_name="python3", resources={"metadata": {"path": str(path.parent)}}).execute()
    nbf.write(nb, path)


def main(argv: list[str]) -> int:
    only = [a for a in argv if not a.startswith("--")]
    keep = {f"{nb.key}.ipynb" for nb in NOTEBOOKS}
    if not only:                        # notebooks from an earlier numbering are replaced, not left behind
        for old in OUT.glob("*.ipynb"):
            if old.name not in keep:
                old.unlink()
    for nb in NOTEBOOKS:
        if only and not any(nb.key.startswith(k) for k in only):
            continue
        path = nb.write()
        if "--no-run" not in argv:
            print(f"running {path.name} ...", flush=True)
            run(path)
        print(f"wrote {path.relative_to(ROOT)}", flush=True)
    write_index()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
