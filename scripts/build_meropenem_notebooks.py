"""Step-by-step notebooks of the meropenem analysis, built from its results (not from records).

    python scripts/build_meropenem_notebooks.py --results reports/meropenem_analysis \
        --out reports/meropenem_notebooks [--no-run]

The notebooks read only what `amr-mdag meropenem-analysis` and `amr-mdag meropenem-tests` wrote:
the Markdown report and CSV tables, already under disclosure control (counts below 11 withheld,
cells that would reveal them by subtraction rounded). They also rebuild the graphs and check
identification, which uses no data. They hold no record-level data, but they describe patient
data: keep them where the data-use agreements allow (reports/ is git-ignored).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "config/analysis.toml"      # set by --config; the notebooks follow the configuration that made the results
N_LEFT_OUT: list = []                             # hospitals where the configuration leaves nursing history out


def nv(kept: str, left_out: str) -> str:
    """Prose for N kept as unmeasured at ECUH and UTSW, or for N left out there."""
    return left_out if N_LEFT_OUT else kept


class Notebook:
    def __init__(self, key, title):
        self.key, self.title, self.cells = key, title, []

    def md(self, s):
        self.cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))

    def code(self, s):
        self.cells.append(nbf.v4.new_code_cell(s.strip("\n")))


def header(nb, results, *, intro, origin, problem, why_not, you_will):
    bullets = lambda items: "\n".join(f"- {s.strip()}" for s in items)  # noqa: E731
    nb.md(f"# {nb.title}\n\n{intro.strip()}")
    nb.md("## Why this step\n\n"
          f"**Where it comes from.** {origin.strip()}\n\n**The problem it solves.** {problem.strip()}\n\n"
          f"**Why the usual approaches do not work.**\n\n{bullets(why_not)}\n\n**What you will see.**\n\n{bullets(you_will)}\n\n"
          "**Data.** This notebook reads only the analysis results (tables already under disclosure control: "
          "counts below 11 are withheld). It contains no records, but it describes patient data: keep it local.")
    nb.code(f'''
import sys, warnings
from pathlib import Path
ROOT = Path({str(ROOT)!r})
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")
import pandas as pd
from IPython.display import Markdown, display
RESULTS = Path({str(results)!r})
pd.set_option("display.width", 200); pd.set_option("display.max_colwidth", 120)
from amr_identifiability.amr import analysis_config as AC
from amr_identifiability.amr.family import MEROPENEM
CFG = AC.load({str(CONFIG_PATH) if CONFIG_PATH.exists() else "none"!r})
FAMILY = CFG.family(MEROPENEM)                 # the drugs, and the variables left out at each hospital


def section(title, report=RESULTS / "summary.md"):
    """One section of the analysis report, as written (already under disclosure control)."""
    text = report.read_text()
    start = text.index(title)
    nxt = [i for i in (text.find("\\n## ", start + 1), text.find("\\n### ", start + 1)) if i > 0]
    display(Markdown(text[start:min(nxt) if nxt else len(text)]))
''')


def notebooks(results: Path) -> list[Notebook]:
    out = []

    # ------------------------------------------------------------------ 1
    nb = Notebook("M1_testing_periods_and_contract", "Meropenem 1 · The data contract and the two testing periods")
    header(nb, results, intro="""
Before any model, the analysis checks that every episode's eligibility, observation indicator and
value agree, and splits each hospital's years into **routine** testing (nearly every isolate has a
meropenem result) and **selective** testing (most results missing, testing decided case by case).
""", origin="""
The decisions of 22 November 2026 (docs/meropenem_decisions.md, decisions 4 and 9): ineligible,
missing and recorded stay distinct; routine-testing years are the primary analysis.
""", problem="""
Prevalence among **all eligible** episodes needs a clean definition of who is eligible, who has a
result and who does not; and the answer depends on how much is missing, which changes sharply
when a laboratory makes meropenem routine.
""", why_not=[
        "**An antibiogram counts tested isolates only**: in selective years that is 12-22% of eligible episodes, chosen because something prompted the test.",
        "**Treating ineligible or missing as susceptible** (a common coding) biases prevalence downward and hides the missingness.",
        "**Pooling all years** mixes a period where the answer barely depends on assumptions with one where it depends on them almost entirely.",
    ], you_will=["the contract audit per drug;", "each hospital's testing periods and worst-case bounds, which need no assumption."])
    nb.md("## 1. The contract audit\nPer drug, over the three hospitals: ineligible, eligible but missing, recorded, recorded resistant.")
    nb.code('pd.read_csv(RESULTS / "contract_audit.csv", index_col=0)')
    nb.md("""
## 2. Testing periods

Routine testing starts in the first year from which at least 95% of eligible episodes in every
later year have a result. The years come from the data until each laboratory confirms them
(`--routine-start hospital=year`).
""")
    nb.code('section("## Testing periods")')
    nb.md("""
**Reading it.** In routine years the worst-case bounds, which assume nothing about why results are
missing, are already narrow: missing results are too few to move the answer. In selective years
the bounds are wide: the data alone say little, and every conclusion rests on the models.
""")
    out.append(nb)

    # ------------------------------------------------------------------ 2
    nb = Notebook("M2_models_and_identification", "Meropenem 2 · Six models, and where each identifies the prevalence")
    header(nb, results, intro="""
Six m-graphs say why a meropenem result may be missing, from context only (M_base) to an upstream
cascade (M1), with an unmeasured selection factor (M2), self-masking (M3) or a shared laboratory
workflow (M4). For each, at each hospital, the question is whether a formula recovers P(YM = R).
""", origin="""
The drafts in m_DAG/meropenem/drafts/ (amr/meropenem.py builds the same graphs); identification
by the gated formula and its three d-separations (Mohan & Pearl 2021; meropenem.gated_recovery).
""", problem="""
State the assumptions about why results are missing explicitly, and find out which of them allow a
point estimate and which leave only bounds.
""", why_not=[
        "**MAR, assumed silently by imputation**, is M_base with every cause recorded; the other five models are what a laboratory's cascade, selection or workflow can do instead.",
        nv("**One chosen graph** would hide that the hospitals differ: nursing history is unmeasured at ECUH and UTSW.",
           "**One chosen graph** would hide that the hospitals differ: nursing history is recorded at Stanford only, and this "
           "analysis leaves it out at ECUH and UTSW (the reason is in every report)."),
        "**Ordinary causal identification** does not know that a recorded resistant upstream result is what triggers testing; the gate (trigger nodes L) encodes it.",
    ], you_will=["the six models and how the analysis graphs extend the drafts;",
                 "identification per model and hospital, primary and restricted;",
                 "the graph itself, in the explorer's layout."])
    nb.code('''
from amr_identifiability.amr import meropenem as M
rows = []
for m in M.MODELS:
    drawn, analysis = M.build(m, context="as_drawn"), M.build(m)
    rows.append({"model": m, "what it says": M.MODEL_TITLES[m].split(": ", 1)[1], "arrows as drawn": len(drawn.edges),
                 "arrows in the analysis graph": len(analysis.edges), "latent": ", ".join(sorted(analysis.latent))})
pd.DataFrame(rows)
''')
    nb.md("""
The analysis graphs add 55 arrows among the 11 context variables (the data reject their
independence); per hospital they add R_C and C* (comorbidity is partly unknown everywhere) and,
""" + nv("at ECUH and UTSW, make nursing history N latent (its records have no date).",
         "at ECUH and UTSW, leave nursing history N out: it is recorded for under 10% of episodes there (its records have no "
         "date), and at Stanford leaving it out moves no estimate by more than a few percent (M5, amr-mdag nursing-check)."))
    nb.code('''
text = (RESULTS / "summary.md").read_text()
section("## Variables left out") if "## Variables left out" in text else print("no variable is left out at any hospital")
''')
    nb.md("## Is the gated formula verified? (no data used)")
    nb.code('''
from amr_identifiability.amr import meropenem_estimation as E
ident = E.identification_table(revisions=["drafted"], family=FAMILY)   # with the estimator's weighting (history)
ident.pivot_table(index="site", columns="model", values=["primary", "restricted"], aggfunc="first")
''')
    nb.md("""
""" + nv("""**Reading it.** *primary* keeps N → R_YM; *restricted* removes it, an assumption that only the
hospitals can support. Where N is unmeasured, the primary models give bounds only; M2 and M3
(an unmeasured selection factor, self-masking) give bounds everywhere, by construction.""",
"""**Reading it.** With nursing history left out at ECUH and UTSW, M_base, M0, M1 and M4 identify the prevalence at
every hospital; *restricted* (no N → R_YM) differs from *primary* only at Stanford, where N is kept. M2 and M3 (an
unmeasured selection factor, self-masking) give bounds everywhere, by construction.""") + """
""")
    nb.code('''
import os, tempfile
from IPython.display import SVG
from amr_identifiability.viz import Explorer
path = os.path.join(tempfile.mkdtemp(), "m1.svg")
g = M.build("M1", context="as_drawn")
Explorer(g.__class__(g.edges, latent=g.latent, nodes=g.nodes, name=g.name, positions=M.positions())).save(path, caption=False)
display(SVG(path))
''')
    out.append(nb)

    # ------------------------------------------------------------------ 3
    nb = Notebook("M3_testing_the_models", "Meropenem 3 · Testing the six models against the data")
    header(nb, results, intro="""
Every claim of independence the models make that recorded data can check is tested at each
hospital, first for the graphs as drafted, then with the arrows the tests ask for.
""", origin="""
Mohan & Pearl (2014; 2021, Section 4): testable implications of m-graphs; Nabi & Bhattacharya
(2023): Verma constraints. `amr-mdag meropenem-tests` runs them; Holm's correction within a model
and hospital.
""", problem="""
Find which of the models' assumptions the data contradict, and whether fixing them changes the
conclusions.
""", why_not=[
        "**Assuming a graph without testing it** leaves contradictions in place: the drafts' covariate-missingness assumptions, for instance, are rejected at every hospital.",
        "**A passing test does not prove a graph**: what recovery needs most (YM against its own indicator) is untestable.",
        "**Tests on recorded rows without the graph** condition on the wrong indicators and are biased.",
    ], you_will=["claims rejected by kind, model, hospital and revision;", "the rejected claims about the drug results;",
                 "whether identification survives every revision the tests ask for."])
    nb.code('''
tests_file = RESULTS / "graph_tests.csv"
if not tests_file.exists():
    raise SystemExit("run `amr-mdag meropenem-tests run` and `combine` first")
tests = pd.read_csv(tests_file)
pd.read_csv(RESULTS / "tests_summary.csv", index_col=[0, 1, 2])
''')
    nb.md("""
**Kinds of claim.**
- *covariate missingness*: whether sex, ADI, care setting or comorbidity is recorded;
- *drug-result missingness*: whether a drug's result is recorded;
- *drug results*: a drug's recorded value;
- *Verma constraint*: an independence that holds only after intervening on an indicator.

**The revisions.** *as drafted*; *covariates*: context (age, specimen, prior antibiotics, history,
nursing) drives each covariate's gaps, with a shared cause of those gaps; *full*: also covariates
driving each other's gaps, a record-completeness cause of the drug results' availability, and
upstream results driving other upstream drugs' reporting (laboratory rules).
""")
    nb.md("## The rejected claims about the drug results, for M1 and M4")
    nb.code('''
r = tests[tests["rejected"] & tests["model"].isin(["M1", "M4"]) & tests["kind"].isin(["drug-result missingness", "drug results", "Verma constraint"])]
r[["revision", "site", "model", "kind", "claim", "p_holm"]].sort_values(["revision", "site", "model"])
''')
    nb.md("## Does identification survive the revisions?")
    nb.code('''
ident = pd.read_csv(RESULTS / "identification.csv")
print("The gated formula (the estimator in use):")
display(ident.pivot_table(index=["revision", "site"], columns="model", values="primary", aggfunc="first"))
engine_file = RESULTS / "identification_engine.csv"
if engine_file.exists():
    engine = pd.read_csv(engine_file)
    print("The general engine (any formula; 'no verdict' = the search ran out of time):")
    display(engine.pivot_table(index=["revision", "site", "specification"], columns="model", values="engine", aggfunc="first"))
''')
    nb.md("""
**Reading it.** The estimator weights episodes with complete covariates by the probability of
complete covariates given the context **and the upstream history** (which drugs were reported,
and which were resistant; always observed). Its condition p ⊥⊥ R_P | c, v, l holds under the
covariate-missingness arrows and under "the testing pattern drives covariate recording", the
explanations the tests left open. It fails under three other explanations the data cannot tell
apart: a hidden common cause of covariate gaps and testing, care setting hiding its own value, or
covariates driving each other's gaps. The general engine's table says whether the prevalence is
still identified there by another formula; the weighting choice itself moved Stanford's estimates
by under 5% (24 November 2026). The upstream drugs are there to show how meropenem testing reacts
to them: claims about how they affect each other are not part of the question, and leaving that
block unrestricted keeps M1 identified but not M4 (its shared workflow then conflicts).
""")
    out.append(nb)

    # ------------------------------------------------------------------ 4
    nb = Notebook("M4_estimates_and_bounds", "Meropenem 4 · Estimates where a formula is verified, bounds everywhere")
    header(nb, results, intro="""
For each hospital, period and model: a point estimate only under a verified formula, with a
Fay-Feuer interval; otherwise worst-case bounds. Counts below 11 are withheld with their estimates.
""", origin="""
Decision 4 of 22 November 2026; the estimator is inverse-probability weighting of the gated
formula (amr/meropenem_estimation.py), Fay & Feuer (1997) for rare weighted counts, Korn &
Graubard (1998) for the bound endpoints.
""", problem="""
Turn the identification results into numbers, honestly: a point where the assumptions allow it,
a range where they do not, and nothing that would reveal a small count.
""", why_not=[
        "**Wald intervals** cover about 73% at this rarity (simulation); Fay-Feuer covered 99.2-99.7%.",
        "**A model for resistance itself** could not be fitted on a few dozen resistant results; the weighting estimator needs none.",
        "**Extrapolating to episodes with no testing support** would invent results; those episodes widen the whole-population interval instead.",
    ], you_will=["routine and selective years, primary and restricted graphs;", "the pooled summary."])
    for title in ("## Primary analysis: routine-testing years", "### Primary graph",
                  "### Restricted graph", "## Secondary analysis: selective-testing years",
                  "## Pooled across hospitals"):
        nb.code(f'section({title!r})')
    nb.md("""
**Reading it.** In routine years resistance is a fraction of a percent at every hospital, whatever
the model. Point estimates appear only where a formula is verified **and** enough resistant
results support them; elsewhere the bounds are the result.
""")
    out.append(nb)

    # ------------------------------------------------------------------ 5
    nb = Notebook("M5_sensitivity_and_next_steps", "Meropenem 5 · How robust the answer is, and what would change it")
    header(nb, results, intro="""
How far does the prevalence move if missing results differ from recorded ones? And """ + nv(
"what would turn bounds into estimates at ECUH and UTSW?",
"how much does leaving nursing history out at ECUH and UTSW rest on, and what would confirm it?") + """
""", origin="""
Sensitivity by tilting the odds of resistance among missing results (decision 4, item 7; Manski's
law of decreasing credibility); measurement design from identification (notebooks 10-11 of the
topic series).
""", problem="""
Show how much each conclusion depends on the untestable assumption that missing results resemble
recorded ones, and list the information that would remove the dependence.
""", why_not=[
        "**A single estimate** hides how much it rests on an untestable assumption.",
        "**More episodes of the same kind** cannot identify what the design leaves unidentified.",
    ], you_will=["the sensitivity curves by period;", "the questions that decide ECUH and UTSW."])
    for title in ("## Sensitivity to unrecorded results differing from recorded ones", "### Routine testing", "### Selective testing"):
        nb.code(f'section({title!r})')
    nb.md(nv("## What would turn bounds into estimates where nursing history is unmeasured?",
             "## Nursing history: kept as unmeasured, or left out"))
    nb.code('''
from amr_identifiability.amr import meropenem as M
for site in M.N_UNMEASURED_AT:
    for m in ("M_base", "M1", "M4"):
        kept = M.gated_recovery(m, site=site).recovered
        restr = M.gated_recovery(m, site=site, remove=M.RESTRICTION).recovered
        left = M.gated_recovery(m, site=site, family=FAMILY.with_drop([(site, "N", "-")])).recovered
        print(f"{site:5} {m:6} N kept, unmeasured: {kept!s:5}  no N -> R_YM: {restr!s:5}  N left out: {left}")
''')
    nb.md("""
## Measurement design: the cheapest ways to identify it

`amr-mdag measurement-design` tries every combination of up to four measurements and laboratory statements on
each hospital's graph and keeps the cheapest that verify the gated formula (graphs only, no records; costs are
relative placeholders: a statement costs less than a data request).
""")
    nb.code('''
DESIGN = RESULTS / "design" / "design.md"
if DESIGN.exists():
    for title in ("## Strategies", "## Revision: as drafted", "## Revision: + covariate-missingness arrows"):
        section(title, DESIGN)
else:
    print("no design yet: run amr-mdag measurement-design")
''')
    nb.md("""
**Reading it.** At ECUH and UTSW one step suffices for M_base, M0 and M1: a laboratory statement that nursing
history plays no part in meropenem testing (the restricted model), nursing history used where it is recorded with
its gaps modelled (identification, but on few complete records: see the recorded share above), or nursing history
obtained for every episode. M4 needs nursing history, or both statements. M2 and M3 stay unidentified whatever is
done here: an unmeasured selection factor and self-masking are not removed by recording more covariates.
""")
    nb.md("""
## Does nursing history matter where it is recorded?

Stanford records nursing-facility history for every episode, so there its role can be measured: its association
with each drug being reported and with resistance, and how much each estimate moves when it is left out of the
adjustment (`amr-mdag nursing-check`; meropenem and every cascade family).
""")
    nb.code('''
NURSING = ROOT / "reports" / "nursing_history" / "summary.md"
if NURSING.exists():
    for title in ("## Summary", "## How often N is recorded", "## Stress test"):
        if title in NURSING.read_text():
            section(title, NURSING)
else:
    print("no check yet: run amr-mdag nursing-check")
''')
    nb.md("""
**Reading it.** At Stanford nursing history goes with reporting and with resistance for several drugs, but it is
rare (well under 1% of episodes), so leaving it out barely moves any estimate. The stress test gives it the share
seen where it is recorded at ECUH and UTSW: the estimates still move by a few percent at most and stay inside
their intervals. """ + nv("""That supports the restricted estimates at ECUH and UTSW as a secondary result. It does not prove
them, because each laboratory decides its own testing; the bounds remain the primary result there.""",
"""That is the evidence for leaving nursing history out at ECUH and UTSW in this analysis. It supports the
assumption without proving it, because each laboratory decides its own testing; the worst-case bounds, which need
no assumption about nursing history, are reported beside every estimate.""") + """
""")
    nb.md("""
**The questions for each hospital** (docs/meropenem_decisions.md, not yet sent):
1. Was nursing-facility history visible when testing or reporting was decided?
2. Could it trigger meropenem testing, reflex testing or release?
3. When did meropenem join the routine panel? (The data suggest Stanford 2017, ECUH 2020, UTSW 2012.)
4. Before that, what caused meropenem to be tested?
5. Why do nursing records lack a time offset (ECUH, UTSW), and can the dates be recovered?

""" + nv('A "no" to 1-2, or recovered dates (5), would identify the prevalence at ECUH and UTSW.',
         'A "no" to 1-2 would confirm the assumption behind leaving nursing history out at ECUH and UTSW; recovered dates (5) '
         'would let it be kept and adjusted for, as at Stanford.') + """
""")
    out.append(nb)
    return out


def screen_notebook(screen: Path, results: Path) -> Notebook:
    nb = Notebook("C1_cascade_screen", "All antibiotics 1 · Which antibiotics' reporting reacts to which results")
    header(nb, results, intro="""
For every ordered pair of the 42 antibiotics at each hospital: is the downstream drug D reported
more often when the upstream drug U was reported (reporting link), and, among episodes with U's
result known, when U was resistant (result link, the cascade)?
""", origin="""
The meropenem models' cascade gate (Y_U -> R_D through a recorded resistant result), and the
testable claims of the cascade graphs (Mohan & Pearl 2014; 2021, Section 4), applied to every
pair at once (amr/cascade_screen.py; `amr-mdag cascade-screen`).
""", problem="""
Find which antibiotics' reporting depends on which other antibiotics' results, at each hospital,
before choosing the upstream drugs of each downstream drug's models.
""", why_not=[
        "**Hand-picking pairs** (ceftriaxone -> meropenem and a few others) misses cascades nobody expected and cannot show that a suspected one is absent.",
        "**Crude reporting rates by upstream result** confound the cascade with panel changes over the years, specimen and patient mix; here every comparison is within strata of the context.",
        "**One graph with all 41 other drugs upstream** has 4^41 upstream histories, almost all without episodes: no estimate is possible. The screen tests each pair's claim directly.",
    ], you_will=["how many pairs are linked at each hospital;", "the matrix of result links;", "the strongest cascades, and the anchor pairs."])
    nb.code(f'''
SCREEN = Path({str(screen)!r})
screen = pd.read_csv(SCREEN / "screen.csv")
print(f"{{screen['downstream'].nunique()}} antibiotics, {{len(screen)}} pair-and-link rows")
section("## How many pairs show a link", SCREEN / "summary.md")
''')
    nb.md("""
**Reading it.** *Withheld* pairs have a cell below 11, most often because one drug is rarely tested or the
two are always released together. *Linked* includes pairs released together in every stratum (same panel).
""")
    nb.md("## The result links, as a matrix (log odds ratio; blank = withheld or not linked at q < 0.05)")
    nb.code('''
import numpy as np
import matplotlib.pyplot as plt
for site, g in screen[screen["link"] == "result"].groupby("site"):
    g = g.assign(v=np.where((g["q"] < 0.05) & g["odds_ratio"].notna(), np.log(g["odds_ratio"].clip(1e-3, 1e3)), np.nan))
    m = g.pivot(index="downstream", columns="upstream", values="v")
    keep = m.notna().any(axis=1) | m.notna().any(axis=0).reindex(m.index, fill_value=False)
    m = m.loc[keep, m.columns[m.notna().any(axis=0)]]
    if m.empty:
        continue
    fig, ax = plt.subplots(figsize=(0.32 * m.shape[1] + 3, 0.32 * m.shape[0] + 2))
    im = ax.imshow(m.to_numpy(), cmap="RdBu_r", vmin=-5, vmax=5, aspect="auto")
    ax.set_xticks(range(m.shape[1]), m.columns, rotation=90, fontsize=7); ax.set_yticks(range(m.shape[0]), m.index, fontsize=7)
    ax.set_xlabel("upstream U (its result)"); ax.set_ylabel("downstream D (reported?)"); ax.set_title(f"{site}: result links")
    fig.colorbar(im, ax=ax, label="log odds ratio (red: D reported more when U resistant)")
    plt.tight_layout(); plt.show()
''')
    nb.code('section("## The strongest result links", SCREEN / "summary.md")')
    nb.code('section("## Anchor pairs", SCREEN / "summary.md")')
    nb.md("""
**Reading it.** Strong result links are candidate cascades: the downstream drug's reporting reacts to the
upstream result. They differ by hospital (ceftriaxone -> cefepime, for example, is strong at UTSW and absent
at Stanford and ECUH), so an upstream drug enters a drug's models only when it is linked at two hospitals
or more (C2). These are associations in the reporting process; the per-drug models (the next layer) then ask
what they mean for each drug's prevalence.
""")
    return nb


def families_notebook(selection: Path, families: Path, results: Path) -> Notebook:
    nb = Notebook("C2_cascade_families", "All antibiotics 2 · Every downstream drug's models")
    header(nb, results, intro="""
For each downstream drug, the upstream drugs whose resistant results go with it being reported (chosen on
half the patients, confirmed on the other half), then the same six models as for meropenem: prevalence of
resistance, worst-case bounds, identification and the tests of the graphs.
""", origin="""
Layer 1's result links (C1) choose the upstream set; the meropenem model family (M1-M5 notebooks; the
gated formula, Mohan, Pearl & Tian 2013 and Bhattacharya et al. 2020) is built for each set
(amr/family.py, amr/family_selection.py; `amr-mdag cascade-families`, `family-analysis`, `family-combine`).
""", problem="""
Estimate each antibiotic's resistance prevalence when its reporting may depend on other antibiotics'
results, with an upstream set justified by the data and not tested on the data that chose it.
""", why_not=[
        "**Choosing upstream drugs by hand** works for meropenem, whose testing rules are known, but not for 42 drugs; and the hand-chosen set may not be what the laboratories do (see the meropenem comparison below).",
        "**Choosing and testing on the same patients** makes the chosen links look confirmed by construction. Here a fixed hash of each patient's id splits the patients in two: one half chooses, the other half confirms and tests the graphs. A split by year would choose links in one panel era and test them in another.",
        "**All other 41 drugs as upstream** leaves almost every upstream history without episodes. At most four upstream drugs, linked at two hospitals or more, keep the formula estimable.",
    ], you_will=["the families and how they were chosen;", "meropenem: the screen's set against the hand-chosen one;",
                 "prevalence and bounds for every downstream drug;", "identification, and the graph tests on the confirmation half."])
    nb.code(f'''
SELECTION = Path({str(selection)!r}); FAMILIES = Path({str(families)!r})
families = pd.read_csv(SELECTION / "families.csv")
print(f"{{len(families)}} families")
section("## Families", SELECTION / "summary.md")
''')
    nb.md("""
**Reading it.** In brackets, the hospitals where the confirmation half shows the link. *Chosen but not
confirmed* links were seen in the selection half only: they stay out. Drugs with no upstream drug have no
cascade the screen can see; their models would reduce to M_base.
""")
    nb.code('''
text = (SELECTION / "summary.md").read_text()
display(Markdown(text[text.index("## meropenem"):]))
''')
    nb.md("""
**Reading it.** The hand-chosen cefepime and ceftazidime are linked at Stanford only (withheld elsewhere: too few
episodes), so the screen's rule of two hospitals leaves them out. The meropenem analysis (M1-M5) keeps the
hand-chosen set; this family is the data-chosen alternative.
""")
    nb.md("## Prevalence of resistance: all years, model M1, primary graph")
    nb.code('''
import json
import numpy as np
import matplotlib.pyplot as plt

def number(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan          # a withheld value, or a "<a" limit

rows = []
for done in sorted(FAMILIES.glob("*/family.json")):
    r = pd.read_csv(done.parent / "site_results.csv", dtype=str, keep_default_na=False)
    r = r[(r["period"] == "all") & (r["model"] == "M1") & (r["specification"] == "primary")]
    for x in r.itertuples():
        rows.append({"target": json.loads(done.read_text())["target"],
                     "site": x.site, "low": number(x.bound_low), "high": number(x.bound_high), "theta": number(x.theta),
                     "ci_low": number(x.ci_low), "ci_high": number(x.ci_high)})
fig_rows = pd.DataFrame(rows)
colours = {"stanford": "#0072B2", "ecuh": "#E69F00", "utsw": "#009E73"}       # Okabe-Ito: distinct under colour-vision deficiency
targets = sorted(fig_rows["target"].unique())
fig, ax = plt.subplots(figsize=(9, 0.42 * len(targets) + 1.5))
for i, t in enumerate(targets):
    for k, site in enumerate(("stanford", "ecuh", "utsw")):
        r = fig_rows[(fig_rows.target == t) & (fig_rows.site == site)]
        if not len(r):
            continue
        r = r.iloc[0]; y = i + (k - 1) * 0.22
        lo = r.low if np.isfinite(r.low) and r.low > 0 else 1e-3
        ax.plot([100 * lo, 100 * r.high], [y, y], color=colours[site], lw=2, solid_capstyle="round", label=site if i == 0 else None)
        if np.isfinite(r.theta):
            ax.plot(100 * r.theta, y, "o", color=colours[site], ms=5, markeredgecolor="white")
ax.set_xscale("log"); ax.set_yticks(range(len(targets)), targets); ax.invert_yaxis()
ax.set_xlabel("resistant, % of eligible episodes (log scale): bar = worst-case bounds, dot = M1 estimate where identified")
ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3); ax.grid(axis="x", alpha=0.25)
plt.tight_layout(); plt.show()
''')
    nb.md("""
**Reading it.** A bar is what the data say with no assumption about why results are missing; a dot is the M1
estimate, shown only where the gated formula is verified (""" + nv("Stanford, where nursing history is recorded",
    "every hospital, with nursing history left out at ECUH and UTSW") + """). All years
are shown because many drugs never reach routine testing (95% of eligible episodes with a result) at some hospitals;
the routine-testing table follows. A bar
that reaches far to the right means many eligible episodes have no result. Bars starting at the left edge hide a
lower limit withheld for a small count.
""")
    nb.code('section("## Routine testing", FAMILIES / "overview.md")')
    nb.code('section("## All years", FAMILIES / "overview.md")')
    nb.code('section("## Is the gated formula verified?", FAMILIES / "overview.md")')
    nb.md("""
**Reading it.** Identification depends on the graph's shape, so it is the same for every family: """ + nv(
"""at ECUH and UTSW nursing history is unmeasured, which leaves only bounds""",
"""with nursing history left out at ECUH and UTSW, every hospital is identified under M_base, M0, M1 and M4""") + """;
under the full revision no model is identified by the gated formula anywhere.
""")
    nb.code('''
if "## The models tested against the data" in (FAMILIES / "overview.md").read_text():
    section("## The models tested against the data", FAMILIES / "overview.md")
else:
    print("no graph tests yet: run amr-mdag family-analysis --tests drafted covariates full")
''')
    nb.md("""
**Reading it.** As for meropenem, the drafted covariate missingness is rejected nearly everywhere; adding the
covariate-missingness arrows removes most rejections. The full revision adds every arrow the tests ask for and
leaves no claim to test. These are tests on patients who did not choose the upstream sets.
""")
    return nb


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", type=Path, default=ROOT / "reports/meropenem_analysis")
    ap.add_argument("--out", type=Path, default=ROOT / "reports/meropenem_notebooks")
    ap.add_argument("--screen", type=Path, default=ROOT / "reports/cascade_screen",
                    help="results of `amr-mdag cascade-screen`; its notebook is built when they exist")
    ap.add_argument("--families", type=Path, default=ROOT / "reports/families",
                    help="results of `amr-mdag family-analysis` and `family-combine`; their notebook is built when they exist")
    ap.add_argument("--families-selection", type=Path, default=ROOT / "reports/cascade_families")
    ap.add_argument("--config", type=Path, default=ROOT / "config/analysis.toml",
                    help="the analysis configuration the results were made under ('none' for the built-in defaults)")
    ap.add_argument("--no-run", action="store_true")
    args = ap.parse_args(argv)
    global CONFIG_PATH, N_LEFT_OUT
    sys.path.insert(0, str(ROOT / "src"))
    from amr_identifiability.amr import analysis_config as AC

    cfg = AC.load("none" if str(args.config).lower() == "none" else args.config.resolve())
    CONFIG_PATH = args.config.resolve() if str(args.config).lower() != "none" else Path("none")
    N_LEFT_OUT = sorted({s for s, v, _ in cfg.drop if v == "N"})
    if not (args.results / "summary.md").exists():
        print(f"no analysis results in {args.results}; run `amr-mdag meropenem-analysis` first", file=sys.stderr)
        return 2
    args.out.mkdir(parents=True, exist_ok=True)
    books = notebooks(args.results.resolve())
    if (args.screen / "screen.csv").exists():
        books.insert(0, screen_notebook(args.screen.resolve(), args.results.resolve()))
    else:
        print(f"skipped C1_cascade_screen: no screen in {args.screen} (run `amr-mdag cascade-screen`)")
    if (args.families / "overview.md").exists() and (args.families_selection / "families.csv").exists():
        books.insert(1, families_notebook(args.families_selection.resolve(), args.families.resolve(), args.results.resolve()))
    else:
        print(f"skipped C2_cascade_families: no overview in {args.families} (run `amr-mdag family-analysis`, then `family-combine`)")
    for nb in books:
        if nb.key.startswith("M3") and not (args.results / "graph_tests.csv").exists():
            print(f"skipped {nb.key}: no graph tests in {args.results} (run `amr-mdag meropenem-tests run`, then `combine`)")
            continue
        doc = nbf.v4.new_notebook()
        doc["cells"] = nb.cells
        doc["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}
        path = args.out / f"{nb.key}.ipynb"
        if not args.no_run:
            from nbclient import NotebookClient
            NotebookClient(doc, timeout=3600, kernel_name="python3", resources={"metadata": {"path": str(args.out)}}).execute()
        nbf.write(doc, path)
        print(f"wrote {path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
