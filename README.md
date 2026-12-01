# Missing-data identification for m-graphs

A tool for targets that are partly observed, such as resistance prevalence from selectively
reported susceptibility tests. From an m-graph and a data table it:
- decides whether the target is identified, with the formula or a proof that none exists;
- tests what the graph implies, including Verma constraints;
- estimates the target;
- bounds it under stated assumptions, with a sensitivity analysis;
- finds the least costly additional measurements that would identify it.

The methods come from Mohan, Pearl and Tian (2013), Mohan and Pearl (2014, 2021), Bhattacharya et
al. (2020), Nabi et al. (2020), Nabi and Bhattacharya (2023), Manski (2005) and Tchetgen Tchetgen
et al. (2018). Two independent engines, Ananke and dosearch, check the results.

- **[docs/missing_data_tutorial.ipynb](docs/missing_data_tutorial.ipynb)**: one notebook that walks through the
  seven papers in order on a small survey with a known answer: draw the m-graph, prove independences,
  identify, estimate, test, bound, then go beyond (rebuild with `docs/examples/build_tutorial_notebook.py`)
- **[docs/notebooks/](docs/notebooks/README.md)**: one notebook per topic, from which variables are observed,
  through m-graphs, recoverability, the full law, tests, estimation, bounds and design, to a whole study and a
  family of graphs; each on a small public dataset with a known answer (rebuild with
  `docs/examples/build_topic_notebooks.py`)
- **[docs/TUTORIAL_air_quality.md](docs/TUTORIAL_air_quality.md)**: a small real example outside medicine, from
  drawing the m-graph to the final report: ozone in New York, 1973, with a monitor down for most of June
  (`docs/examples/air_quality.py`)
- **[docs/USER_GUIDE.md](docs/USER_GUIDE.md)**: how to use the tool end to end, step by step, with a runnable
  example (`docs/examples/quickstart.py`)
- **[docs/FIELD_TRIALS.md](docs/FIELD_TRIALS.md)**: the tool scored against the truth on complete data from four
  other fields (election, marriage, health insurance, biopsies) with values hidden by known mechanisms
- The ARMD analysis documents (m-graph design, data summary, meropenem framework and decisions) report
  hospital data and stay local; the graphs themselves are in `m_DAG/` and `src/amr_identifiability/amr/graphs.py`
- **[docs/TOOL_DESIGN.md](docs/TOOL_DESIGN.md)**: the design, the seven papers, related software and the
  cross-check results

The interactive explorer, described below, draws and analyses m-graphs in the browser. It opens on
the meropenem model family (M_base, M0, M1, M2, M3, M4), each as drawn, as the analysis graph and per
hospital, with the earlier M1-M3 and every paper figure in its graph menu. It shows
d-separation and every implied independence, recoverability with its derivation, testability,
and the MCAR, v-MAR and MNAR classes.

The page is one self-contained HTML file. It works offline and sends nothing anywhere.

## Building a graph

The **Build** panel on the left:

| Part | What it does |
|---|---|
| Tools | **Select** (V), **Arrow** (A) for X → Y, **Common cause** (B) for X ↔ Y, **Erase** (X). With Arrow or Common cause, drag from one node onto another. With Select, drag a node's **+** handle. |
| Add | Drag a variable, a partially observed variable (its indicator R_X and proxy X_star come with it), or a latent variable onto the canvas. Drop **Missingness R**, **Exposure** or **Outcome** onto a node. A click instead of a drag adds mid-view or applies to the selected node. |
| Link | Type links, for example `W -> R_Y`, `Y -> R_Y`, `R_X -> R_Y`, `U <-> Y`, `X -> {Y W}`. Enter adds them all as one undoable step. New names become nodes; naming an indicator `R_Y` makes Y partially observed. |
| Nodes | Every node by role. Drag one onto another, in the list or on the canvas, to join them. |
| Check | Recomputed after every edit: the m-graph rules, the missingness class, self-masking. |

Links that would break an m-graph are refused with the reason before you drop them: a
missingness indicator may point only at another indicator or its own proxy, a proxy has exactly
the parents X and R_X and no children, and the graph must stay acyclic.

Undo and redo with ⌘Z / ⇧⌘Z. Press ? in the page for every shortcut.

## Reading what the graph claims (Conditions tab)

Every line is a claim the graph makes, written as `A ⊥⊥ B | C` ("A is independent of B once C is
known") and then in plain words. Each line says whether recorded data can check it and, if so,
the form to test. Two views:

- **Minimal sets**: for each pair, the smallest sets that make it independent.
- **Every set**: every set that makes the pair independent, minimal or not. Each set is checked
  on its own, because adding a node can break an independence. On graphs with more than 16
  recorded nodes, pick a node first; at most 200 sets per pair are listed, smallest first.

Open "New here? How to read and use this list" in the tab for a short guide, and use
"Checkable only" with the CSV button to get a checklist to run on your data.

## Long searches

Some questions need a long search for a formula. On the larger AMR models a search can take
tens of seconds. Tabs always open at once. The Missing data and Compare tabs search for up to
4 s, then offer to keep searching for up to 30 s. From Python, `identify(time_limit=...)` sets the
limit.

A search that runs out of time is reported as "no verdict yet", never as "not recoverable".

## Running it locally

```bash
python3 -m pip install -e ".[dev]"
amr-mdag viz --out m_graph_explorer.html --open
```

Tests (Node.js needed for the parity and Build-panel tests):

```bash
python3 -m pytest -q
```

## Publishing with GitHub Pages

`.github/workflows/pages.yml` runs the tests, builds the page as `index.html` and publishes
it. In the repository on GitHub: **Settings → Pages → Source: GitHub Actions**. Every push to
`main` then republishes the page at `https://<user>.github.io/<repository>/`.

`.gitignore` keeps patient-level and derived ARMD data (`data/`, `*.csv`), notebooks, slides
and the paper PDF out of the repository. Check `git status` before the first commit anyway.

## Checking a graph against data: Mohan & Pearl's workflow (Data tab)

The **Data** tab applies the paper's methods to a table, one layer at a time:

| Layer | What it does | Paper |
|---|---|---|
| 1. Conditional independences | every claim the graph makes about recorded variables, tested with DAGitty's stratified chi-square test (permutation p-values, Holm's correction); the claims that can never be tested are listed with the reason | Section 4, Theorems 4–5 |
| 2. Missingness mechanism | MCAR / v-MAR / MNAR from the graph, and the data's verdict on what MCAR and v-MAR would imply | Section 2.2, Theorem 6, Corollary 3 |
| 3. Complete and available cases | whether the share among recorded results is enough, and its estimate | Corollary 2 |
| 4. Sequential factorisation | the ordered factorisation, the independences it uses (tested where possible), plug-in and logistic estimates | Theorem 1 |
| 5. R-factorisation | P(V) = P(V*, R = 0) / P(R = 0 \| V), each factor and its independences, the weighting and logistic estimates | Section 3.2, Theorem 2 |
| 6. Recovery by intervention | P(target* \| do(R = 0)) by the ID algorithm, and its estimate | Section 3.3 |
| 7. Non-recoverability | the proof, when Theorem 3 applies | Theorem 3 |

Every route that recovers the prevalence is estimated from the same patient-bootstrap samples,
so the page shows each estimate and each difference between routes with an interval. Under the
graph all routes agree in the population; a difference larger than sampling error means an
assumption that one route uses is false, or (for plug-in versions with many cells) small cells.

**Where it runs.** Open a CSV in the page (it stays in the tab's memory and is never exported),
or simulate data from any graph. For large tables run the local server:

    amr-mdag serve --data ECU=ecu.csv --data Stanford=stanford.parquet --data UTSW=utsw.csv --open

The server listens on this computer only (127.0.0.1, with an access token in the page it serves);
the page sends the graph and the column choices, the server runs dagitty in R and the estimators
on the full table, and returns results only, never rows. Choose a site column to get the analysis
for all rows and for each site. A CSV of a processed run: `amr-mdag analysis-table data/processed/<run> --out table.csv`.

**Correctness.** Every layer's formula equals the truth exactly on random models (tests/test_layers.py);
the estimators are unbiased in large samples; the R-factorisation weighting form equals the
formula's plug-in value; the page's statistic, p-value and RMSEA equal `dagitty::ciTest`; the
page's estimates equal the Python ones (tests/test_datatest_page.py).

A good first exercise: simulate from M3, switch to M1, run. The tests pass and the routes agree with
each other, yet every M1 estimate misses the simulated truth: what recovery needs most cannot be tested.

The command line runs the dagitty R package itself:

    amr-mdag check-data data/processed/<run> --model M1 --out report.md

Needs R with the `dagitty` and `jsonlite` packages. DAGitty lists every independence the graph
implies; each is rewritten in recorded variables where Mohan & Pearl's Theorem 5 allows (the
indicator of every partially observed variable fixed at R = 0) and tested with
`dagitty::ciTest(type = "cis.chisq")`. A permutation p-value from the same statistic (checked
against DAGitty's) is used, because large conditioning sets leave strata too small for the
chi-square approximation; Holm's correction is applied within each family (the graph's claims, the formula's assumptions). Tests use one order per
patient. The report then lists the independences the recovery formula uses, separating the ones
data can check from the untestable ones (Theorem 4), and estimates the prevalence (plug-in and
logistic factors, patient bootstrap) next to the complete-case estimate.

Passing the tests does not show that a prevalence is recovered: the assumption the recovery
rests on, Y ⟂ R_Y given the covariates, cannot be tested (Theorem 4).

## The multi-site pipeline (HPC)

Raw ARMD (or ARMD-format extracts) at each hospital to a publication report, on a laptop or a
Slurm cluster, with Mohan & Pearl's methods layer by layer:

    amr-mdag pipeline plan    study.toml                       # coordinator: graphs, layers, count queries
    amr-mdag pipeline site    study.toml --site S --stage ingest|table|counts|bundle
    amr-mdag pipeline combine study.toml --bundles a b c       # coordinator: per site and across sites
    amr-mdag pipeline report  study.toml                       # HTML with Plotly figures, Markdown, CSV, SVG/PDF/PNG
    amr-mdag pipeline run     study.toml                       # everything on one machine
    amr-mdag pipeline slurm   study.toml --site S | --central  # sbatch scripts in an Apptainer image

Hospitals share only bundles of counts (combinations of categorical values), never records. The
cascade platform's validated edges give a cascade-informed graph; the untestable self-masking
assumption gets an exponential-tilt sensitivity analysis with an optional prior. See
[docs/USER_GUIDE.md](docs/USER_GUIDE.md) (Section 14), `docs/examples/study_template.toml` and
`container/amr-mdag.def`.

## Figures

Every chart is Plotly, with one design shared by the report (`amr_identifiability.figures`) and the
explorer's Data tab (`core/chartspec.js`), styled from `viz/assets/plotly_theme.json`:

- **Forest plot**: every method's estimate with its 95% bootstrap interval, per site; the across-sites
  estimate is the diamond in ink.
- **Tested claims**: each tested statement at its effect size (RMSEA), by family and site; rejections
  (Holm) are red diamonds.
- **Self-masking sensitivity**: prevalence against λ with its bootstrap band, the prior's range, and the
  point where it reaches the complete-case value.

Colours come from a validated categorical palette in fixed order (colour-blind safe for adjacent series;
every series also has its own marker shape), with designed light and dark themes. The report's figures
are interactive and follow the reader's light or dark setting; each is also exported as SVG, PDF and PNG
(light) for publication, and its numbers are in `tables/*.csv`. The explorer embeds plotly.js so it works
offline, and evaluates it only when the first chart is drawn. The graph canvas and its SVG/PDF export draw
graphs, not charts, and are unchanged.
