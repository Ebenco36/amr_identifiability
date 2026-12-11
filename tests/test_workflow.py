"""The general workflow (workflow.py): any data, any graph; every criterion on its own."""

import shutil

import pytest

from amr_identifiability import teaching as T
from mgraph_explorer.analysis.workflow import Settings, Workflow, fragility, recoverability_map, theorem_panel

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")
S = T.SCENARIOS


def verdicts(key):
    p = theorem_panel(S[key].graph(), "B", time_limit=20)
    return dict(zip(p.criterion.str.split(":").str[0], p.verdict))


def test_every_criterion_is_reported_on_its_own():
    v = verdicts("mar_a")
    assert v["Theorem 1"] == "recovers" and v["Corollary 2(a)"] == "does not apply" and v["Theorem 3"] == "does not apply"
    r = verdicts("rfact")
    assert r["Theorem 1"] == "does not apply" and r["Theorem 2"] == "recovers"          # pure Theorem 1 finds no order
    i = verdicts("intervention")
    assert i["Recovery by intervention on indicators"] == "recovers" and i["Theorem 2"] == "does not apply"
    sm = verdicts("self_masking")
    assert sm["Theorem 3"] == "proves not recoverable" and sm["Shadow variables (generic identification)"] == "identifies (generically)"


def test_a_counterexample_is_added_when_nothing_recovers():
    p = theorem_panel(S["u_confounded"].graph(), "B", time_limit=20)
    ce = p[p.criterion.str.startswith("Counterexample")].iloc[0]
    assert ce.verdict == "proves not recoverable"


def test_recoverability_map_covers_every_variable_and_the_laws():
    m = recoverability_map(S["sequential"].graph(), time_limit=20)
    assert list(m["query"][:2]) == ["P(A)", "P(B)"] and (m["recoverable"][:3] == "yes").all()
    assert m["query"].iloc[-1] == "the full law p(V, R)"


def test_fragility_names_the_arrows_recovery_rests_on():
    f = fragility(S["mar_a"].graph(), "B", time_limit=10)
    assert "B → R_B" in set(f["if this arrow were present"]) and any("hidden" in x for x in f["if this arrow were present"])
    assert "C → R_B" not in set(f["if this arrow were present"])                  # C does not break it


@pytest.mark.parametrize("key, recoverable", [("sequential", True), ("u_confounded", False)])
def test_the_nine_steps_on_any_data(key, recoverable, tmp_path):
    obs, _ = T.simulate(S[key], 40_000, seed=1)
    wf = Workflow(obs, S[key].graph(), ["B"], Settings(bootstrap=30, time_limit=20))
    r = wf.run("B")
    assert len(r.tables["workflow"]) == 9 and all(r.answers[k] for k in r.answers)
    if recoverable:
        est = r.tables["estimation"]
        assert est.iloc[0]["method"] == "plugin" and abs(float(est.iloc[0]["estimate"].rstrip("%")) / 100 - T.exact(S[key])) < 0.02
    else:
        assert r.answers["Non-recoverability"].startswith("proves not recoverable") and "measure U" in r.answers["Measurement design"] or \
            "rule out U" in r.answers["Measurement design"]
    path = wf.report(tmp_path)
    assert "## Recoverability map" in path.read_text() and (tmp_path / "target_B" / "theorem_panel.csv").exists()


def test_small_cells_withhold_estimates():
    obs, _ = T.simulate(S["mar_a"], 3_000, seed=1)
    r = Workflow(obs, S["mar_a"].graph(), ["B"], Settings(bootstrap=0, time_limit=20, small_cell=10_000)).run("B")
    assert r.answers["Estimation"].startswith("withheld")


def test_study_files_carry_the_analysis_section(tmp_path):
    from mgraph_explorer.analysis.study import Study, StudyError

    obs, _ = T.simulate(S["mar_a"], 5_000, seed=1)
    obs.to_csv(tmp_path / "d.csv", index=False)
    (tmp_path / "g.txt").write_text(S["mar_a"].graph())
    base = '[study]\ntarget = "B"\n[data]\npath = "d.csv"\n[graph]\npath = "g.txt"\n[variables]\n'
    (tmp_path / "s.toml").write_text(base + '[analysis]\ntargets = ["B"]\nbootstrap = 20\ntime_limit = 20\n')
    st = Study.from_file(tmp_path / "s.toml")
    assert st.analysis["bootstrap"] == 20
    (tmp_path / "bad.toml").write_text(base + '[analysis]\nbootstrapp = 20\n')
    with pytest.raises(StudyError, match="unknown option"):
        Study.from_file(tmp_path / "bad.toml")

    from mgraph_explorer.cli import main

    assert main(["study", "run", str(tmp_path / "s.toml"), "--out", str(tmp_path / "out")]) == 0
    assert (tmp_path / "out" / "report.md").exists() and (tmp_path / "out" / "target_B" / "workflow.csv").exists()
    assert main(["study", "notebook", str(tmp_path / "s.toml"), "--out", str(tmp_path / "nb"), "--no-run"]) == 0
    assert (tmp_path / "nb" / "s.ipynb").exists()
    assert main(["recoverability", str(tmp_path / "g.txt"), "--out", str(tmp_path / "rec"), "--time-limit", "20"]) == 0
    assert (tmp_path / "rec" / "criteria_B.csv").exists()


def test_conditional_targets_are_estimated_at_each_level():
    obs, full = T.simulate(S["mar_a"], 40_000, seed=2)
    r = Workflow(obs, S["mar_a"].graph(), ["B"], Settings(bootstrap=0, time_limit=20), given=["A"]).run("B")
    est = r.tables["estimation"]
    plug = est[est.method == "plugin"]
    assert set(plug["given"]) == {f"A = {a}" for a in sorted(obs.A.dropna().unique())}
    for _, row in plug.iterrows():
        a = type(obs.A.iloc[0])(row["given"].split("= ")[1])
        truth = full.loc[full.A == a, "B"].mean()
        assert abs(float(row["estimate"].rstrip("%")) / 100 - truth) < 0.02
    assert set(r.tables["bounds"]["given"]) == set(plug["given"]) and " | " in r.answers["Estimation"]


def test_a_given_variable_missing_from_the_data_is_refused():
    obs, _ = T.simulate(S["mar_a"], 2_000, seed=1)
    wf = Workflow(obs, S["mar_a"].graph(), ["B"], Settings(bootstrap=0, time_limit=20), given=["A"])
    wf.data = obs.drop(columns="A")
    with pytest.raises(Exception):
        wf._given_levels()


def test_many_categories_and_the_level_limit():
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(0)
    n = 20_000
    a = rng.integers(0, 25, n)
    y = (rng.integers(0, 12, n) + a % 3) % 12
    obs = pd.DataFrame({"A": a, "Y": np.where(rng.random(n) < 1 / (1 + np.exp(-(0.5 - a % 3))), y, np.nan)})
    g = "dag {\nA -> Y\nA -> R_Y\n}"
    with pytest.raises(Exception, match="max_levels"):
        Workflow(obs, g, ["Y"], Settings(bootstrap=0, time_limit=20)).run("Y")         # 25 levels > 20 by default
    r = Workflow(obs, g, ["Y"], Settings(bootstrap=0, time_limit=20), max_levels=None).run("Y")
    plug = r.tables["estimation"].query("method == 'plugin'")
    assert len(plug) == 12                                                               # every category of Y reported
    truth = pd.Series(y).value_counts(normalize=True)
    for _, row in plug.iterrows():
        v = float(row["quantity"].split("= ")[1].rstrip(")"))
        assert abs(float(row["estimate"].rstrip("%")) / 100 - truth[int(v)]) < 0.015


def test_fragility_looks_at_every_indicator():
    g = ("dag {\nMALE -> DEGREE\nMALE -> LONG\nMALE -> RICH\nDEGREE -> LONG\nDEGREE -> RICH\nLONG -> RICH\n"
         "DEGREE -> R_LONG\nMALE -> R_RICH\nLONG -> R_RICH\nR_LONG -> R_RICH\n}")
    f = fragility(g, "RICH", time_limit=10)
    arrows = set(f["if this arrow were present"])
    assert {"RICH → R_RICH", "LONG → R_LONG", "a hidden common cause of RICH and R_RICH"} <= arrows   # LONG's own indicator matters too
    assert "DEGREE → R_RICH" not in arrows and "MALE → R_LONG" not in arrows                          # these leave it recoverable


def test_every_recovering_criterion_gets_its_own_estimate():
    from mgraph_explorer.analysis.model import MissingDataModel

    obs, _ = T.simulate(S["sequential"], 40_000, seed=1)
    m = MissingDataModel(obs, graph=S["sequential"].graph(), target="B")
    plan = {c.method: c for c in m.plan()}
    assert plan["plugin"].criterion.startswith("Theorem 1")                       # the engine's choice, named
    assert plan["theorem2"].applies and plan["fixing"].applies                     # the other recovering criteria
    ref = m.estimate("plugin").distribution[1]
    for key in ("theorem2", "fixing", "fixing_schedule"):
        assert abs(m.estimate(key).distribution[1] - ref) < 0.01
    with pytest.raises(Exception, match="does not recover"):
        m.estimate("corollary2a")                                                 # complete cases do not recover B here
    r = Workflow(obs, S["sequential"].graph(), ["B"], Settings(bootstrap=0, time_limit=20)).run("B")
    crit = set(r.tables["estimation"]["criterion"])
    assert any(c.startswith("Theorem 2") for c in crit) and any(c.startswith("Fixing") for c in crit)


def test_testability_lists_every_claim_the_graph_makes():
    import pandas as pd

    from mgraph_explorer.analysis.model import MissingDataModel
    from mgraph_explorer.analysis.workflow import testability

    obs, _ = T.simulate(S["self_masking"], 5_000, seed=1)
    g = S["self_masking"].graph()
    t = testability(MissingDataModel(obs, graph=g, target="B"))
    from mgraph_explorer.io import as_mgraph
    from itertools import combinations
    G = as_mgraph(g)
    nodes = sorted(G.fully_observed | G.partially_observed | G.indicators)
    skel = G.graph.to_undirected(as_view=True)
    import networkx as nx
    implied = {frozenset((u, v)) for u, v in combinations(nodes, 2) if not skel.has_edge(u, v)
               and nx.find_minimal_d_separator(G.graph, {u}, {v}, restricted=set(nodes) - {u, v}) is not None}
    from mgraph_explorer.graph.mgraph import Independence
    statements = [Independence.parse(c) for c in t["claim"] if "_||_" in c]      # other rows are model tests
    listed = {frozenset((a, b)) for ind in statements for a in ind.x for b in ind.y}
    assert implied <= listed and isinstance(t, pd.DataFrame)
