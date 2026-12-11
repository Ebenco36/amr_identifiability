# mGraph Explorer

mGraph Explorer helps researchers determine what an incomplete dataset can tell them about a specified quantity. The inputs are a target, a table of observations and a missingness graph describing how values came to be recorded. The software derives recovery formulas under supported assumptions, checks observable implications, estimates the target, computes bounds and compares options for additional measurement.

[Open the browser explorer](https://ebenco36.github.io/amr_identifiability/) · [Read the worked tutorial](docs/TUTORIAL_air_quality.md) · [Browse the teaching notebooks](docs/notebooks/README.md)

## A worked analysis in Python

**Question.** On what proportion of the 153 study days in New York did ozone exceed 60 ppb? Ozone was measured on 116 days, and 31 readings exceeded the threshold. The 37 days without readings belong in the target population. The following steps use the same public dataset throughout. Run the Python blocks in order from the repository directory. [Data](docs/examples/airquality.csv) · [Study specification](docs/examples/airquality_study.toml) · [Graph](docs/examples/airquality_graph.txt)

### 1. Install the analysis tools

The browser explorer requires no installation. For Python, install Python 3.12 or later and Node.js 18 or later. Python calls the same graphical identification engine as the browser. The following commands are for macOS or Linux.

```bash
git clone https://github.com/Ebenco36/amr_identifiability.git
cd amr_identifiability
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[tool]"
```

### 2. Load the study and check what was observed

`Study.from_file()` reads the data, graph, column mapping and target definition. `check()` returns a `ValidationReport` with the row count, missing values, eligibility and recorded levels. Resolve validation errors before proceeding. The study file defines high ozone as the upper interval `[61, inf)` because the source readings are integers.

```python
from amr_identifiability import Study

study = Study.from_file("docs/examples/airquality_study.toml")
validation = study.check()
print(validation)
validation.raise_for_errors()

model = study.model
event = study.target_value
```

`model` is a `MissingDataModel` for one target. Its analysis table contains the recoded values used in subsequent calculations. For your own study, specify the data path, graph, target node, target value and column mappings. Target eligibility determines which rows enter the analysis. [Configuration example](docs/examples/airquality_study.toml) · [Study and column mapping API](src/amr_identifiability/study.py)

### 3. Read the recording assumption in the graph

An `MGraph` distinguishes the underlying ozone level (`Ozone`), its missingness indicator (`R_Ozone`, where 1 means missing), and the value available to the analyst (`Ozone_star`). In this graph, month can affect reporting. Within month, the graph implies that the underlying ozone level is independent of its own recording indicator.

```python
graph = model.graph
print(sorted(graph.partially_observed))
print(sorted(graph.parents("R_Ozone")))
print(graph.is_d_separated("Ozone", "R_Ozone", ["Month"]))
```

The last call returns `True`. This is a consequence of the arrows specified by the researcher. It does not empirically establish the recording mechanism.

### 4. Identify the target and inspect the formula

`identify()` asks whether the target distribution can be recovered under the graph. The returned `Identification` object records the verdict, method, formula and reason. Its `full_law` field answers the separate question of whether the joint distribution of the substantive variables and recording indicators is identified.

```python
result = model.identify()
print(result.status.value)
print(result.formula)
print(result.full_law)
```

Here the target verdict is `IDENTIFIED`. The formula averages the ozone distribution among recorded days in each month, using the month frequencies of **all 153 days**. Estimation requires observed readings in every month with positive weight.

| Target verdict | Interpretation |
|---|---|
| `IDENTIFIED` | A supported criterion derives a formula under the encoded assumptions. |
| `NON_IDENTIFIED` | An applicable result establishes that the observed law permits different target values. Inspect the reason and any certificate. |
| `UNRESOLVED` | The implemented search reached no conclusion. Check the reason and time limit. |
| `INVALID_SPECIFICATION` | The inputs need correction before this query can be interpreted. |

### 5. Check implications that the recorded data can challenge

`testability()` lists graphical claims and indicates which have an observable test. For supported claims, it reports the statistic, sample size and adjusted p-value. Use the notes to inspect the tested form and any limitations. The testing layer also handles supported transformed constraints when applicable.

```python
from amr_identifiability.workflow import testability

checks = testability(model, permutations=999)
print(checks[["claim", "testable", "n", "p (Holm)"]].to_string(index=False))
```

A rejection challenges the proposed graph or the assumptions behind the test. The dependence of an unrecorded ozone value on its own recording process cannot be checked simply by examining days with measurements.

### 6. Estimate the event probability

`estimate("plugin")` evaluates the recovered formula using empirical probabilities. Its `Estimate` object stores the estimated distribution, recorded-only comparison and optional bootstrap intervals by outcome category.

```python
estimate = model.estimate("plugin", bootstrap=500, seed=1)
print(f"Recorded days: {estimate.complete_case[event]:.1%}")
print(f"All days under the graph: {estimate.distribution[event]:.1%}")
print("Bootstrap interval:", estimate.intervals[event])
```

The recorded proportion is **26.7%**. The month-standardized estimate is **25.1%**. The bootstrap describes sampling variation under the analysis assumptions. It cannot resolve uncertainty over which graph describes recording.

### 7. Change one assumption and examine the range

Suppose ozone itself can cause a monitor outage. `with_changes()` creates a revised graph; `MissingDataModel` applies it to the same analysis table and target. `bound()` computes the range of compatible event probabilities. `sensitivity()` shows how the range changes as the allowed difference in odds between missing and observed days increases.

```python
from amr_identifiability import MissingDataModel

self_masking = graph.with_changes(add=[("Ozone", "R_Ozone")])
alternative = MissingDataModel(model.data, self_masking, target="Ozone")
print(alternative.identify().status.value)

bounds = alternative.bound(value=event)
print(f"Worst-case range: {bounds.lower:.1%} to {bounds.upper:.1%}")
curve = alternative.sensitivity(value=event, within=["Month"], gammas=[1, 2, 5])
print(curve["rows"])
```

The revised graph yields `NON_IDENTIFIED`. The worst-case range is **20.3%–44.4%**: 31/153 if every missing day had low ozone, and 68/153 if every missing day had high ozone. This is an identification range for the study days. In the sensitivity analysis, a bound of 1 on the odds ratio assumes equal odds within month; larger bounds permit greater differences.

### 8. Compare measurement options

`design()` evaluates the graph changes and costs in each user-supplied `Strategy`. In this example, a future monitoring protocol would have to eliminate the direct effect of ozone on outages for the proposed arrow removal to be justified. `validation_plan()` addresses a different practical question: how to allocate a budget for randomly remeasuring missing outcomes within strata.

```python
from amr_identifiability.design import Strategy, cheapest

protocol = Strategy("Prevent ozone-dependent outages", 1.0,
                    remove=(("Ozone", "R_Ozone"),))
plans = alternative.design([protocol], max_size=1)
print([plan.strategies for plan in cheapest(plans)])

validation_plan = alternative.validation_plan(["Month"], budget=20)
print(validation_plan.allocation)
```

The structural comparison uses the candidate strategies and relative costs supplied. The validation allocation assumes remeasurement is feasible and uses the specified budget and planning assumptions.

### 9. Save a report or inspect the graph interactively

`study.run()` writes a validation file, a Markdown report and per-target tables. `draw()` can save a standalone interactive graph. To reproduce a particular weighted result or binary event, check the population, weights and event label in the generated report against the direct model analysis. The current report path rebuilds the model and uses a default binary event.

```python
from pathlib import Path

output = Path("reports/airquality_example")
study.run(output)
model.draw(output / "graph.html")
```

The equivalent commands for checking the study and generating its report are:

```bash
amr-mdag study check docs/examples/airquality_study.toml
amr-mdag study run docs/examples/airquality_study.toml --out reports/airquality_example
```

## Python reference for further analysis

The examples below continue with the variables defined above. Expand the section relevant to your question.

<details>
<summary>Specify a study directly from a DataFrame</summary>

`Variable` describes a column’s coding, missing values, eligibility or bins. `ColumnMap` connects these definitions to graph nodes. `Study` accepts this mapping and a table directly. This small alternative study contains two substantive variables and one recording indicator.

```python
from amr_identifiability import ColumnMap, Study, Variable, parse_dagitty

small_graph = parse_dagitty("""dag {
Month -> Ozone
Month -> R_Ozone
Ozone -> Ozone_star
R_Ozone -> Ozone_star
}""")
columns = ColumnMap({"Month": "Month", "Ozone": Variable("Ozone", "Ozone")})
small_study = Study(data=model.data, graph=small_graph, columns=columns,
                    target="Ozone", target_value=event)
print(small_study.check())
```

</details>

<details>
<summary>Inspect paths, independences and recovery criteria</summary>

`load_dagitty()` reads a graph file; `parse_dagitty()` reads graph text; `to_dagitty()` serializes an `MGraph`. `Independence` represents a conditional independence. `MGraph.paths()` returns `PathReport` objects. `ConditionCatalogue.pair()` returns a `PairConditions` entry for two nodes.

```python
from amr_identifiability import ConditionCatalogue, Independence, load_dagitty, to_dagitty

source_graph = load_dagitty("docs/examples/airquality_graph.txt")
claim = Independence.of("Ozone", "R_Ozone", ["Month"])
print(source_graph.implies(claim))
print(source_graph.explain(claim))
print(ConditionCatalogue(source_graph).pair("Ozone", "R_Ozone").reason)
print(to_dagitty(source_graph))
```

`ordered_factorisation()` checks a supplied ordering; its `Recovery` object records the individual `Step` results. `find_recovery()` searches orderings within specified limits. `r_factorisation_problems()` checks a separate set of graphical conditions. For the broader engine, `model.criteria()` lists criterion-specific results and `model.plan()` lists estimators and their applicability.

```python
from amr_identifiability import find_recovery, ordered_factorisation, r_factorisation_problems

route = ordered_factorisation(graph, ["Ozone"], covariates=["Month"])
print(route.report())
print([r.functional for r in find_recovery(graph, "Ozone", limit=2)])
print(r_factorisation_problems(graph))
for row in model.criteria():
    print(row["criterion"], row["verdict"])
print([choice.method for choice in model.plan() if choice.applies])
```

</details>

<details>
<summary>Investigate other targets, restrictions and numerical evidence</summary>

`odds_ratio()` checks recovery of a binary association. `effect()` asks for a causal effect under an intervention. `BoundedOdds` supplies an explicit restriction for bounding the event probability. Interpretation of each answer depends on its query and assumptions.

```python
from amr_identifiability.bounds import BoundedOdds

print(model.odds_ratio("Temp", "Ozone")["status"])
print(model.effect(treatment=["Temp"], outcome=["Ozone"])["identifiable"])
print(alternative.bound(value=event, assumptions=[BoundedOdds(2, within=("Month",))]))
```

For small discrete graphs, `counterexample()` searches numerically for two models that agree on observables and disagree on the target. Failure to find a pair leaves the question open. The independent Jacobian diagnostic evaluates local behavior near a parameter point. Shadow-variable identification requires additional exclusion and rank conditions. [Numerical witnesses](src/amr_identifiability/witness.py) · [Jacobian diagnostics](src/amr_identifiability/referee.py) · [Shadow-variable methods](src/amr_identifiability/shadow.py)

</details>

## Methods, benchmarks and reproducibility

Graphical recoverability and testability build on Mohan, Pearl and Tian and later work. The tool distinguishes a target distribution from the full law, which includes recording indicators. [Original m-graph paper](https://proceedings.neurips.cc/paper/2013/file/0ff8033cf9437c213ee13937b1c4c455-Paper.pdf) · [Mohan and Pearl review](https://doi.org/10.1080/01621459.2021.1874961) · [Full-law identification](https://proceedings.mlr.press/v119/nabi20a.html)

Use the comparator that answers the same question. The benchmark examines query-specific identification with dosearch, full-law identification with Ananke, joint-law identification with flexMissing and missing-data analysis guidance with midoc. The testing benchmark runs DAGitty tests on the available cases for each claim. The estimation benchmark compares methods on shared masked draws across seven public datasets and nine missingness scenarios. [Benchmark protocol](benchmarks/PROTOCOL.md) · [Comparison code](benchmarks/) · [Cluster instructions](HPC_USAGE.md) · [midoc](https://elliecurnow.github.io/midoc/) · [dosearch](https://santikka.r-universe.dev/dosearch/doc/manual.html)

The package installs as `amr-identifiability`, imports as `amr_identifiability`, and exposes the `amr-mdag` command. The motivating surveillance application is available through the multi-site pipeline. [Version history](CHANGELOG.md) · [Command-line interface](src/amr_identifiability/cli.py) · [Multi-site template](docs/examples/study_template.toml) · [Report an issue](https://github.com/Ebenco36/amr_identifiability/issues)
