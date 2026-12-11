# Tutorial: a missing-data analysis from first drawing to final report

*How often was ozone high in New York in the summer of 1973, when the monitor was down for much of June?*

This tutorial applies the tool to a small, real, non-medical dataset. It goes through every step in order:
1. look at the data;
2. draw the m-graph;
3. check it;
4. decide whether the question can be answered;
5. test the graph against the data;
6. estimate;
7. bound and stress-test the answer;
8. study an association;
9. plan the extra measurements that would settle the remaining doubt;
10. write the report.

Nothing here is specific to air quality. Swap the variables for your own, and every step stays the same.

The whole analysis is one script that runs in about 30 seconds:

```bash
.venv/bin/python docs/examples/air_quality.py
```

Every output shown below is copied from that script. The test `tests/test_user_guide.py` fails if any of them changes.

---

## Step 0: the question and the data

**Data.** `airquality`, built into R (Chambers et al. 1983): daily readings in New York from 1 May to 30 September 1973, 153 days. It is saved as `docs/examples/airquality.csv`, so R is not needed.

| Column | Meaning | Missing |
|---|---|---|
| `Ozone` | Mean ozone, 13:00–15:00, ppb (Roosevelt Island) | **37 days** |
| `Solar.R` | Solar radiation, Langleys (Central Park) | 7 days |
| `Wind` | Average wind speed, mph (LaGuardia) | 0 |
| `Temp` | Maximum temperature, °F (LaGuardia) | 0 |
| `Month`, `Day` | The date | 0 |

**Target.** The share of days with high ozone (above 60 ppb): P(Ozone = 1).

**Why the obvious answer can be wrong.** The obvious estimate is the share of high-ozone days among the 116 days that have a reading: 0.267. It is valid only if the missing days are like the recorded ones, and they are not obviously so:

```
ozone missing by month: {'May': 5, 'Jun': 21, 'Jul': 5, 'Aug': 5, 'Sep': 1}
```

21 of the 30 June days are missing. June is cooler than July and August, so a June-heavy gap could bias the average.

The tool's job is to say exactly when, and how, this can be corrected, and what to do when it cannot.

---

## Step 1: prepare the data

The tool works with discrete variables, one row per unit (here, a day), and NaN for a missing value:

```python
raw = pd.read_csv("docs/examples/airquality.csv")
df = pd.DataFrame({
    "Month": raw["Month"].map({5: "May", 6: "Jun", 7: "Jul", 8: "Aug", 9: "Sep"}),
    "Temp":  (raw["Temp"] >= 80).astype(int),        # 1 = hot day
    "Wind":  (raw["Wind"] >= 10).astype(int),        # 1 = windy day
    "Solar": np.where(raw["Solar.R"].isna(), np.nan, (raw["Solar.R"] >= 200).astype(float)),   # 1 = sunny
    "Ozone": np.where(raw["Ozone"].isna(), np.nan, (raw["Ozone"] > 60).astype(float)),         # 1 = high ozone
})
```

```
days: 153 | missing: {'Month': 0, 'Temp': 0, 'Wind': 0, 'Solar': 7, 'Ozone': 37}
```

**What matters here.**
- **Keep NaN as NaN.** When coding a partly missing variable, make the code missing where the value is missing. `np.where(raw["Ozone"].isna(), np.nan, ...)` does that; a plain comparison would silently turn every missing ozone into "not high".
- **Choose cut-points before looking at results.** Here: 80 °F, 10 mph, 200 Langleys (roughly the medians) and 60 ppb, close to the upper quartile.
- **Do not create indicator columns.** The tool derives R_Ozone (1 = missing) from the NaN pattern itself.

---

## Step 2: draw the m-graph

An m-graph is a causal diagram plus the missingness. Draw it in three layers.

**Layer 1: the substantive variables and their causes.** Every arrow is a claim about mechanism, so write down why:

| Arrow | Why |
|---|---|
| Month → Temp, Month → Solar | The season sets temperature and day length |
| Month → Weather; Weather → Temp, Wind, Solar | The day's weather regime: a high-pressure system brings hot, calm, sunny days. It is not measured, so it is **latent** |
| Solar → Ozone | Ozone forms photochemically, in sunlight |
| Temp → Ozone | Formation is faster in heat |
| Wind → Ozone | Wind disperses ozone |

The arrows left out are claims too. For example, there is no Month → Ozone: the season acts on ozone only through temperature, sunlight and wind. Step 4 tests that.

**Layer 2: why values are missing.** For each variable with gaps, add its indicator `R_X` (1 = missing) and draw its causes:

| Arrow | Why |
|---|---|
| Month → R_Ozone | The June gap: instrument downtime was a matter of calendar, not of the air |
| Month → R_Solar | The few solar gaps cluster in May and August |

**Layer 3: what is recorded.** For each such variable, the recorded value `X_star` equals X when R_X = 0 and is missing otherwise: `X → X_star ← R_X`. The tool adds these arrows by itself. Write them only when you also give the nodes positions, as below.

**The three candidate graphs.** Which arrows belong in layer 2 is the crux, and the data cannot fully settle it (Step 4 explains why). So write down the alternatives as separate graphs:

| Graph | Missingness mechanism |
|---|---|
| **G1** (primary) | Downtime depends on the month only |
| **G2** | A latent heat wave causes both high ozone and monitor failures (overheated equipment): Heatwave → Temp, Ozone, R_Ozone |
| **G3** | High ozone itself makes the monitor fail or the reading be rejected: Ozone → R_Ozone |

![G1](examples/figures/air_quality_G1.svg)

![G2: the heat wave is an unmeasured common cause of ozone and its missingness](examples/figures/air_quality_G2.svg)

### Drawing it in the explorer, click by click

1. Open the explorer: `amr-mdag viz --open`. Or open `docs/examples/output/air_quality_G1.html` after running the script; it is already drawn.
2. Top left, click the graph name, then **New graph**.
3. Open the **Build** panel (the panel icon at the left of the tool row). In the **Link** box, type the arrows, one per line, then press Enter. They are added as one undoable step:
   ```
   Month -> Weather
   Month -> Temp
   Month -> Solar
   Weather -> Temp
   Weather -> Wind
   Weather -> Solar
   Temp -> Ozone
   Wind -> Ozone
   Solar -> Ozone
   Month -> R_Ozone
   Month -> R_Solar
   ```
   Naming a node `R_Ozone` makes Ozone partially observed, and its recorded proxy `Ozone_star` appears with both arrows.
4. Make Weather latent: click it, then on the **Node** tab switch on **Unmeasured (latent)**. Alternatively, drag **Latent** from the **Add** palette onto the canvas and name it.
5. Tidy the layout by dragging nodes (press **V** for the select tool). **F** fits the view.
6. The **Check** section of the Build panel shows the m-graph rules and the missingness class. For G1 it says **v-MAR**: given the fully observed variables, missingness does not depend on anything unobserved.
7. Save the graph: **Download** (top right), then **DAGitty graph** (a `.txt` file), or **Copy DAGitty text**.

### The same graph as text

This is exactly what the explorer exports, here with positions:

```
dag {
  Month [pos="3,0"]
  Weather [latent,pos="5,1"]
  R_Solar [pos="0,1.2"]
  Solar [pos="1.5,2.2"]
  Temp [pos="3,2.2"]
  Wind [pos="4.6,2.2"]
  Solar_star [pos="0.2,3.2"]
  Ozone [pos="3,3.6"]
  R_Ozone [pos="1.2,4.4"]
  Ozone_star [pos="3,5.2"]
  Month -> Weather
  Month -> Temp
  Month -> Solar
  Weather -> Temp
  Weather -> Wind
  Weather -> Solar
  Temp -> Ozone
  Wind -> Ozone
  Solar -> Ozone
  Month -> R_Ozone
  Month -> R_Solar
  Solar -> Solar_star
  R_Solar -> Solar_star
  Ozone -> Ozone_star
  R_Ozone -> Ozone_star
}
```

`pos` only places the nodes. `[latent]` marks an unmeasured node.

---

## Step 3: load and check the specification

```python
m = MissingDataModel(df, G1, target="Ozone")
m.problems            # []
```

```
specification problems: []
```

`problems` would list any mismatch between the graph and the data:
- a column with gaps but no `R_` indicator in the graph;
- a target that is not in the data;
- an indicator column supplied by hand.

Any of these makes every later step return `INVALID_SPECIFICATION`, rather than a misleading answer.

Draw it with the explorer's renderer at any time:

```python
m.draw("air_quality_G1.svg")        # .pdf too; .html gives the interactive explorer
```

---

## Step 4: can the question be answered? (identification)

Identification asks whether the target can be computed from what is recorded, **for every set of numbers consistent with the graph**. It uses no data values, only the graph and which columns exist. Run it under each graph:

```python
for g in (G1, G2, G3):
    print(MissingDataModel(df, g, target="Ozone").identify())
```

```
G1: IDENTIFIED (Theorem 1)
    Σ_{Month} P(Ozone* | Month, R_Ozone = 0) P(Month)
    full law: True []
G2: NON_IDENTIFIED (Theorem 3)
    Ozone and R_Ozone are neighbours (Ozone ↔ R_Ozone, through latent variables), so P(Ozone) is not recoverable (Theorem 3).
    full law: False ['Ozone ↔ R_Ozone: Ozone and R_Ozone share hidden causes']
G3: NON_IDENTIFIED (Theorem 3)
    Ozone and R_Ozone are neighbours (Ozone → R_Ozone), so P(Ozone) is not recoverable (Theorem 3).
    full law: False ['Ozone → R_Ozone: Ozone drives its own missingness']
```

**Reading G1's formula.**

P(Ozone) = Σ_month P(Ozone* | month, R_Ozone = 0) · P(month)

1. Compute the high-ozone share among the *recorded* days of each month.
2. Average those shares over months, weighting each by its number of days (all 30 June days count, not just the 9 recorded).

This works because, under G1, R_Ozone ⊥⊥ Ozone | Month. Within a month, the missing days are like the recorded ones. The engine found it by sequential factorisation (Theorem 1 of Mohan & Pearl 2021).

**Reading G2 and G3.** These are proofs, not failed searches. In both graphs Ozone and its own indicator are adjacent:
- G3: directly, Ozone → R_Ozone;
- G2: through a latent common cause, Ozone ↔ R_Ozone.

Theorem 3 then shows there are two different summers, with different high-ozone shares, that produce the same recorded data. No method can tell them apart, however clever.

The **full law** line answers a bigger question: can the joint distribution of everything, including the missingness, be recovered (Nabi, Bhattacharya & Shpitser 2020)? When it cannot, the witness names the reason. Here it is the self-censoring arrow, or the shared hidden cause.

**What to take from Step 4.** Under G1 the question has an answer. Under G2 and G3 it does not, and Step 7 will say how much that matters.

---

## Step 5: do the data contradict the graph? (testing)

A graph also claims independences that the data can check:

```python
m.test(permutations=999)
```

```
  Month _||_ Ozone | R_Ozone, R_Solar, Solar, Temp, Wind n = 111  p = 0.325  rejected = False
  R_Ozone _||_ R_Solar | Month             n = 153  p = 0.176  rejected = False
  R_Ozone _||_ Solar | Month, R_Solar      n = 146  p = 0.848  rejected = False
  R_Ozone _||_ Temp | Month                n = 153  p = 1.000  rejected = False
  R_Ozone _||_ Wind | Month                n = 153  p = 0.337  rejected = False
  R_Solar _||_ Temp | Month                n = 153  p = 0.587  rejected = False
  R_Solar _||_ Wind | Month                n = 153  p = 0.375  rejected = False
```

How to read them:
- **`R_Ozone _||_ Temp | Month`**: within a month, the monitor's downtime is unrelated to temperature (p = 1.000). This is the observable part of the downtime story. If downtime had followed hot days, as G2's heat-wave story suggests, this test could have caught it.
- **`Month _||_ Ozone | Temp, Solar, Wind, …`**: the season acts on ozone only through temperature, sunlight and wind. This tests the arrow left out in Step 2.
- The other tests check the solar gaps and the link between the two missingness patterns.

Each test conditions on the indicators of the variables it involves (n = 111 is the days with both ozone and solar recorded). It uses DAGitty's stratified statistic with a permutation p-value, and Holm's correction across all seven. None is rejected.

**What the data cannot test.** The decisive claim, Ozone ⊥⊥ R_Ozone | Month, is untestable (Theorem 4 of Mohan & Pearl). No recorded data can show what the missing readings would have been. That is why G2 and G3 cannot be ruled out by data, only made more or less plausible, and why Step 7 exists. The explorer's **Missing** tab lists the untestable claims for any graph.

---

## Step 6: estimate (under G1)

```python
m.estimate("plugin", bootstrap=500, seed=1)
m.estimate("logistic")
```

```
plugin: P(Ozone = 0.0) = 0.7486 [0.6644, 0.8257] (complete cases 0.7328); P(Ozone = 1.0) = 0.2514 [0.1743, 0.3356] (complete cases 0.2672)
logistic: P(Ozone = 0.0) = 0.7483 (complete cases 0.7328); P(Ozone = 1.0) = 0.2517 (complete cases 0.2672)
complete cases: 0.2672 of 116 days
```

- **plugin** evaluates the formula with frequencies. **logistic** fits each conditional factor with a smoothed logistic model, which is useful when cells are sparse. They agree.
- **The correction is small but real:** 0.251 against 0.267. June was cooler, so its missing days are mostly low-ozone days. Leaving them out overstated the high-ozone share.
- **The interval** [0.174, 0.336] is a 95% bootstrap interval (resampling days). With 153 days it is wide. Use `cluster="..."` to resample groups instead, for example patients or stations.

---

## Step 7: what if G1 is wrong? (bounds and sensitivity)

G2 and G3 cannot be excluded (Step 5), so report what the data allow without G1. Bounds use no graph at all:

```python
m.bound()                                                                  # nothing assumed
m.bound(assumptions=[MonotoneSelection("missing_higher", within=("Month",))])
m.bound(assumptions=[BoundedOdds(2.0, within=("Month",))])
```

```
worst case:         P(Ozone = 1) in [0.2026, 0.4444] (width 0.2418)
monotone (higher):  P(Ozone = 1) in [0.2514, 0.4444] (width 0.1930)
bounded odds 2:     P(Ozone = 1) in [0.2325, 0.2765] (width 0.0440)
```

- **Worst case** (Manski): the missing days could all be low or all be high. The width, 0.24, is exactly the share of days missing. The data alone already say: between 20% and 44% of days.
- **Monotone selection, "missing higher":** this is G3's story. If the monitor failed preferentially on high-ozone days, then within each month missing days are at least as often high as recorded ones. The lower end rises to G1's estimate, 0.251. So if G3 is true, G1 *underestimates*.
- **Bounded odds, Γ = 2:** within each month, the odds of high ozone on missing days are within a factor 2 of recorded days.

**Sensitivity.** How far must missing days differ from recorded days, within months, before the conclusion changes?

```python
m.sensitivity(gammas=(1, 1.5, 2, 3, 5), within=("Month",), threshold=0.30)
```

```
  gamma   1: [0.251, 0.251]
  gamma 1.5: [0.240, 0.265]
  gamma   2: [0.233, 0.276]
  gamma   3: [0.224, 0.294]
  gamma   5: [0.217, 0.317]
smallest gamma whose bounds reach 30%: 5
```

Γ = 1 is G1 itself, and reproduces the point estimate. To reach 30% high-ozone days, the odds of high ozone on missing days would have to be about five times those on recorded days of the same month. That is a large difference for instrument downtime, which is what makes the G1 answer credible.

| Assumption | Statement it supports |
|---|---|
| None | "Between 20% and 44% of days had high ozone." |
| G1 (MAR within month) | "About 25% (95% CI 17%–34%)." |
| Differences up to Γ = 2 | "Between 23% and 28%." |

---

## Step 8: an association: hot days and high ozone

```python
m.odds_ratio("Temp", "Ozone")                              # under G1, over the whole summer
MissingDataModel(df, G3, target="Ozone").odds_ratio("Temp", "Ozone")
MissingDataModel(df, G3, target="Ozone").odds_ratio("Temp", "Ozone", given={"Month": "Jul"})
```

```
G1, pooled: IDENTIFIED; from P(Temp, Ozone) (Theorem 1); odds ratio 66.4
G3, pooled: UNRESOLVED; no route identifies it; odds ratio not finite
G3, July: IDENTIFIED; complete cases (selection depends on only one of the two, given the rest); odds ratio not finite a cell of the complete-case table is empty, so the odds ratio is not finite
```

Three lessons:
1. **Under G1**, the odds ratio comes from the recovered joint distribution. It is huge, about 66, because over the whole summer high ozone occurred on only one day that was not hot. A single day drives the number, so treat it as very imprecise.
2. **Under G3**, the overall odds ratio is not identified. A complete-case odds ratio is valid only when missingness depends on one of the two variables, given the rest. Under G3, missingness depends on ozone and, through the month, on temperature.
3. **Within one month under G3, it is identified:** missingness then depends on ozone only. But the data cannot deliver it, because July has no cool day with high ozone. Identification and estimability are different questions, and the tool reports both.

---

## Step 9: what would settle the doubt? (measurement design)

**Structural design.** Suppose G2 is the truth. What could we measure to identify the target again, and at what cost?

```python
opts = MissingDataModel(df, G2, target="Ozone").design([
    Strategy("record heat-wave days from the weather service", 1.0, measure=("Heatwave",)),
    Strategy("measure the daily weather regime", 3.0, measure=("Weather",)),
], max_size=2)
cheapest(opts)
```

```
  cost   0: status quo                                              -> False (Theorem 3)
  cost 1.0: record heat-wave days from the weather service          -> True (Theorem 1)
  cost 3.0: measure the daily weather regime                        -> False (Theorem 3)
  cost 4.0: record heat-wave days from the weather service + measure the daily weather regime -> True (Theorem 1)
cheapest identifying plans: [('record heat-wave days from the weather service',)]
```

Recording heat-wave days identifies the target, because it blocks the shared cause. The weather regime, though dearer, does not help: the heat wave's path to the monitor bypasses it. The engine checks every combination, so you need not reason this out by hand.

A `Strategy` can:
- **measure** a latent node;
- **remove** arrows, for example a maintenance policy that makes downtime independent of conditions;
- **add** arrows.

**Validation design.** Alternatively, recover readings for a random sample of the missing days, for instance from a second monitor or archived records. With a budget of 20 days:

```python
plan = m.validation_plan(["Month"], budget=20)
```

```
re-measure ozone on missing days (budget 20): {'Aug': 3, 'Jul': 3, 'Jun': 11, 'May': 3, 'Sep': 0} | width 0.242 -> 0.007, se 0.018
```

The plan puts most of the budget into June, where most of the missing days are. It skips September, which has a single missing day, too few to be worth a test. In a stratum with a random validation sample, the missing days are measured directly, so that stratum's contribution to the width disappears whatever graph is true. Twenty days reduce the width of the identified set from 0.242 to 0.007, at a sampling error of 0.018. The objective trades the remaining width against sampling error and, with `lam`, against cost.

---

## Step 10: the report

```python
open("air_quality_report.md", "w").write(m.report())
```

The report collects:
- the status and the formula;
- the full-law verdict;
- every test with its p-value;
- both estimates;
- the worst-case bounds.

The script writes it to `docs/examples/output/air_quality_report.md`. A complete write-up reports all of the following:

1. **The question and the population:** high-ozone days, New York, May–September 1973.
2. **The graphs, and why:** G1, G2 and G3, each arrow with its reason (Step 2).
3. **Identification under each graph:** G1 identified by the month-weighted formula; G2 and G3 not identified, with the proofs (Step 4).
4. **Tests:** seven implications, none rejected; the key independence untestable (Step 5).
5. **The estimate under G1:** 25.1% (17.4%–33.6%), against 26.7% from the recorded days only (Step 6).
6. **Without G1:** 20%–44% with no assumption. To reach 30%, missing days would need about five times the odds of high ozone (Step 7).
7. **What would settle it:** heat-wave records (structural), or 20 re-measured days, mostly in June (validation) (Step 9).

---

## Applying the same steps to your own problem

| Step | Air quality | Your field (examples) |
|---|---|---|
| Unit | A day | A patient, a household, a test order, a survey respondent |
| Target | P(high ozone) | P(resistant), mean income, P(disease), response rate |
| Partially observed | Ozone, solar radiation | A lab result, an income question, a follow-up visit |
| Why missing (primary graph) | Calendar downtime | Ordering rules, a skip pattern, scheduled visits |
| Unmeasured common cause (G2) | Heat wave | Severity, wealth, frailty |
| Self-masking (G3) | High ozone breaks the monitor | Resistant results reported preferentially, high earners declining, sick patients dropping out |
| Design | Heat-wave records, re-measured days | A variable to collect, a validation subsample |

The tool does not choose the graph. You do, arrow by arrow, with reasons. It works out every consequence: what is identified, what can be tested, what the data can and cannot say, and what to measure next.

For the full reference of every function and option, see [USER_GUIDE.md](USER_GUIDE.md). A larger, real application is in [m_graph_design.md](m_graph_design.md): antimicrobial resistance at three hospitals, with 37 nodes and the same steps.
