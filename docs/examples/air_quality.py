"""The tutorial example (docs/TUTORIAL_air_quality.md): ozone in New York, May to September 1973.

    .venv/bin/python docs/examples/air_quality.py

Data: R's built-in `airquality` (153 days; ozone missing on 37 days, solar radiation on 7),
saved as docs/examples/airquality.csv. Every step of the tool, in order.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from amr_identifiability.bounds import BoundedOdds, MonotoneSelection
from amr_identifiability.design import Strategy, cheapest
from amr_identifiability.model import MissingDataModel

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
OUT.mkdir(exist_ok=True)

# ---------------------------------------------------------------- step 1: prepare the data
raw = pd.read_csv(HERE / "airquality.csv")
months = {5: "May", 6: "Jun", 7: "Jul", 8: "Aug", 9: "Sep"}
df = pd.DataFrame({
    "Month": raw["Month"].map(months),
    "Temp": (raw["Temp"] >= 80).astype(int),                  # 1 = hot day (80 °F or more)
    "Wind": (raw["Wind"] >= 10).astype(int),                  # 1 = windy day (10 mph or more)
    "Solar": np.where(raw["Solar.R"].isna(), np.nan, (raw["Solar.R"] >= 200).astype(float)),   # 1 = sunny
    "Ozone": np.where(raw["Ozone"].isna(), np.nan, (raw["Ozone"] > 60).astype(float)),         # 1 = high ozone
})
print("days:", len(df), "| missing:", df.isna().sum().to_dict())
print("ozone missing by month:", df.groupby("Month", sort=False)["Ozone"].apply(lambda s: int(s.isna().sum())).to_dict())

# ---------------------------------------------------------------- step 2: the m-graphs
G1 = """dag {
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
}"""
# G2: heat waves cause both high ozone and monitor outages (an unmeasured common cause)
G2 = G1.replace("}", '  Heatwave [latent,pos="5,3.6"]\n  Heatwave -> Temp\n  Heatwave -> Ozone\n  Heatwave -> R_Ozone\n}')
# G3: high ozone itself makes the monitor fail (self-masking)
G3 = G1.replace("}", "  Ozone -> R_Ozone\n}")

m = MissingDataModel(df, G1, target="Ozone")
print("specification problems:", m.problems)

# ---------------------------------------------------------------- step 3: draw
FIG = HERE / "figures"
FIG.mkdir(exist_ok=True)
for name, g in (("G1", G1), ("G2", G2), ("G3", G3)):
    MissingDataModel(df, g, target="Ozone").draw(FIG / f"air_quality_{name}.svg", spacing=1)
m.draw(OUT / "air_quality_G1.html")                       # the interactive explorer

# ---------------------------------------------------------------- step 4: identify, under each graph
for name, g in (("G1", G1), ("G2", G2), ("G3", G3)):
    i = MissingDataModel(df, g, target="Ozone").identify()
    print(f"{name}: {i.status.value} ({i.method})")
    print("   ", i.formula or i.reason)
    print("    full law:", i.full_law, [w["text"] for w in i.full_law_witnesses])

# ---------------------------------------------------------------- step 5: test G1's implications
for t in m.test(permutations=999):
    print(f"  {t.statement:40s} n = {t.n:3d}  p = {t.p:.3f}  rejected = {t.rejected}")

# ---------------------------------------------------------------- step 6: estimate under G1
print(m.estimate("plugin", bootstrap=500, seed=1))
print(m.estimate("logistic"))
print(f"complete cases: {df['Ozone'].mean():.4f} of {df['Ozone'].notna().sum()} days")

# ---------------------------------------------------------------- step 7: bounds and sensitivity (G2, G3)
print("worst case:        ", m.bound())
print("monotone (higher): ", m.bound(assumptions=[MonotoneSelection("missing_higher", within=("Month",))]))
print("bounded odds 2:    ", m.bound(assumptions=[BoundedOdds(2.0, within=("Month",))]))
sens = m.sensitivity(gammas=(1, 1.5, 2, 3, 5), within=("Month",), threshold=0.30)
for gam, lo, hi in sens["rows"]:
    print(f"  gamma {gam:>3}: [{lo:.3f}, {hi:.3f}]")
print("smallest gamma whose bounds reach 30%:", sens["tipping_gamma"])

# ---------------------------------------------------------------- step 8: odds ratio, hot days and high ozone
def show(label, o):
    val = "not finite" if o["odds_ratio"] is None else f"{o['odds_ratio']:.1f}"
    print(f"{label}: {o['status']}; {o['method'] or 'no route identifies it'}; odds ratio {val} {o.get('note', '')}")


show("G1, pooled", MissingDataModel(df, G1, target="Ozone").odds_ratio("Temp", "Ozone"))
show("G3, pooled", MissingDataModel(df, G3, target="Ozone").odds_ratio("Temp", "Ozone"))
show("G3, July", MissingDataModel(df, G3, target="Ozone").odds_ratio("Temp", "Ozone", given={"Month": "Jul"}))

# ---------------------------------------------------------------- step 9: measurement design
opts = MissingDataModel(df, G2, target="Ozone").design([
    Strategy("record heat-wave days from the weather service", 1.0, measure=("Heatwave",)),
    Strategy("measure the daily weather regime", 3.0, measure=("Weather",)),
], max_size=2)
for o in opts:
    print(f"  cost {o.cost:>3}: {' + '.join(o.strategies) or 'status quo':55s} -> {o.recoverable} ({o.method})")
print("cheapest identifying plans:", [o.strategies for o in cheapest(opts)])
plan = m.validation_plan(["Month"], budget=20)
print("re-measure ozone on missing days (budget 20):", {k[0]: v for k, v in plan.allocation.items()},
      f"| width {plan.width_before:.3f} -> {plan.width_after:.3f}, se {plan.se_after:.3f}")

# ---------------------------------------------------------------- step 10: report
(OUT / "air_quality_report.md").write_text(m.report())
print("wrote", OUT / "air_quality_report.md")
