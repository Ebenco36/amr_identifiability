"""Measurement design (design.py): structural strategies on the ARMD graph, and validation allocation."""

import shutil

import numpy as np
import pandas as pd
import pytest

from mgraph_explorer.design.measurement import Strategy, apply, cheapest, structural_design, validation_design
from amr_identifiability.amr.graphs import build


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")
def test_cheapest_strategy_on_the_armd_graph():
    # today at ECUH/UTSW: no record depth and no usable prior resistance
    g = build("M1", 1).with_changes(latent=["K", "PR_rec"])
    strategies = [
        Strategy("construct record depth K", 1.0, measure=("K",)),
        Strategy("rebuild prior resistance (days 1-365)", 2.0, measure=("PR_rec",)),
        Strategy("measure severity", 10.0, measure=("U_Sev",)),
    ]
    opts = structural_design(g, ["Yk"], strategies, given=["I"], max_size=2, time_limit=30)
    assert opts[0].strategies == () and opts[0].recoverable is False          # status quo: not recoverable
    best = cheapest(opts)
    assert [o.strategies for o in best] == [("construct record depth K", "rebuild prior resistance (days 1-365)")]
    assert best[0].cost == 3.0 and best[0].method == "Theorem 1"


def test_apply_measures_and_removes():
    g = build("M1Q", 1)
    g2 = apply(g, [Strategy("laboratory confirms no MIC rule", 0.5, remove=(("Qj", "R_Yk"),))])
    assert ("Qj", "R_Yk") not in g2.edges and "K" not in g2.latent


def frame(seed=0):
    rng = np.random.default_rng(seed)
    n = 10000
    s = rng.choice(["urine", "blood", "resp"], n, p=[0.7, 0.2, 0.1])
    y = rng.random(n) < 0.1
    miss = rng.random(n) < np.where(s == "urine", 0.6, 0.3)
    return pd.DataFrame({"S": s, "Y": np.where(miss, np.nan, y.astype(float))})


def test_validation_respects_budget_and_prefers_large_strata():
    df = frame()
    plan = validation_design(df, "Y", ["S"], budget=50, cost=1.0)
    assert plan.cost <= 50
    assert plan.width_after < plan.width_before
    assert plan.allocation[("urine",)] >= plan.allocation[("resp",)]     # urine carries most missing weight
    assert abs(plan.width_before - df["Y"].isna().mean()) < 1e-12


def test_validation_full_budget_collapses_width_and_costs_matter():
    df = frame()
    big = validation_design(df, "Y", ["S"], budget=3000, cost=1.0)
    assert big.width_after == 0 and big.se_after > 0
    # an expensive stratum is validated last
    dear = validation_design(df, "Y", ["S"], budget=12, cost={("urine",): 1.0, ("blood",): 1.0, ("resp",): 50.0}, min_per_stratum=5)
    assert dear.allocation[("resp",)] == 0
    # with a price on tests (lambda), the plan stops before the budget is spent
    thrifty = validation_design(df, "Y", ["S"], budget=3000, cost=1.0, lam=1e-3)
    assert thrifty.cost < big.cost
