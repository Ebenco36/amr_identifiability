"""DAGitty bridge, analysis table and prevalence estimation.

Tests that call R are skipped when Rscript with dagitty and jsonlite is not installed.
No test reads the ARMD-derived data: data are simulated from random models.
"""

import json

import numpy as np
import pytest

from amr_identifiability import build_model
from amr_identifiability.dagitty_bridge import (
    analysis_graph,
    chisq_statistic,
    classify,
    cross_check,
    dagitty_available,
    dagitty_text,
    formula_assumptions,
    implications,
    local_tests,
    permutation_p,
)
from amr_identifiability.dagitty import parse_dagitty
from amr_identifiability.estimand import Table, evaluate
from amr_identifiability.mgraph import Independence
from amr_identifiability.prevalence import estimate
from amr_identifiability.simulate import RandomModel

pd = pytest.importorskip("pandas")
needs_r = pytest.mark.skipif(not dagitty_available(), reason="needs R with dagitty and jsonlite")


def sample(model: RandomModel, n: int, seed: int = 0):
    """n independent rows from the model: fully observed variables, indicators and proxies."""
    rng = np.random.default_rng(seed)
    p = model.joint()
    states = model._states()[rng.choice(len(p), size=n, p=p / p.sum())]
    g = model.graph
    col = {v: states[:, model._index[v]] for v in model.nodes}
    data = {v: col[v] for v in sorted(g.fully_observed | g.indicators)}
    for v in sorted(g.partially_observed):
        data[v + "_star"] = np.where(col["R_" + v] == 0, col[v], np.nan)
    out = pd.DataFrame(data)
    out["anon_id"] = np.arange(n)
    return out


VMAR = "dag { Z -> Y  Z -> R_Y  Y -> Y_star  R_Y -> Y_star  W -> Z }"


# ---------------------------------------------------------------------- graph side (no R)


def test_dagitty_text_drops_proxies_and_marks_latents():
    g = analysis_graph(build_model("M1"), measured=set(build_model("M1").nodes) - {"H", "U_B"})
    text = dagitty_text(g)
    assert "Yk_star" not in text and "H [latent]" in text and "U_B [latent]" in text


def test_classify_follows_theorems_4_and_5():
    g = build_model("M1")
    own = classify(g, Independence.parse("Yk _||_ R_Yk | Yj1, Yj2, Yj3, Yj4, S, W, T"))
    assert own.status == "untestable" and "Theorem 4" in own.reason
    added = classify(g, Independence.parse("D _||_ R_Yj4 | A, B, C, G, H, N, S, T, W"))
    assert added.status == "testable with indicators"
    assert added.recorded == "D_star _||_ R_Yj4 | A, B, C, G, H, N, S, T, W, R_D = 0"
    clash = classify(g, Independence.parse("Yk _||_ R_Yj1 | Yj1, Yj2, Yj3, Yj4, S, W, T, R_Yk"))
    assert clash.status == "untestable" and "R_Yj1" in clash.reason
    stated = classify(g, Independence.parse("R_Yj1 _||_ Yj2 | S, T, W, R_Yj2"))
    assert stated.status == "testable" and stated.recorded == "R_Yj1 _||_ Yj2_star | S, T, W, R_Yj2 = 0"


def test_formula_assumptions_of_a_v_mar_formula():
    g = parse_dagitty(VMAR)
    expr = {"t": "sum", "over": ["Z"], "body": {"t": "prod", "factors": [
        {"t": "P", "vars": [["Y_star", "Y"]], "given": [["Z", "Z"], ["R_Y", 0]], "do": []},
        {"t": "P", "vars": [["Z", "Z"]], "given": [], "do": []}]}}
    items = formula_assumptions(g, expr)
    assert [str(i.statement) for i in items] == ["Y _||_ R_Y | Z"]
    assert items[0].status == "untestable"


def test_zero_weight_terms_do_not_need_their_stratum():
    # P(A | B = 1) is undefined when P(B = 1) = 0, but the product with P(B = 1) is 0
    t = Table(("A", "B"), np.array([[0.4, 0.0], [0.6, 0.0]]))
    expr = {"t": "sum", "over": ["b"], "body": {"t": "prod", "factors": [
        {"t": "P", "vars": [["A", 1]], "given": [["B", "b"]], "do": []},
        {"t": "P", "vars": [["B", "b"]], "given": [], "do": []}]}}
    assert evaluate(expr, t, {}) == pytest.approx(0.6)
    bad = {"t": "P", "vars": [["A", 1]], "given": [["B", 1]], "do": []}
    with pytest.raises(ZeroDivisionError):
        evaluate(bad, t, {})


def test_chisq_statistic_is_pearsons_without_strata():
    scipy = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(3)
    x, y = rng.integers(0, 3, 400), rng.integers(0, 2, 400)
    table = np.zeros((3, 2))
    np.add.at(table, (x, y), 1)
    expected = scipy.chi2_contingency(table, correction=False)[0]
    assert chisq_statistic(x, y, np.zeros(400, dtype=int)) == pytest.approx(expected)


def test_permutation_p_is_uniform_under_independence_and_small_otherwise():
    rng = np.random.default_rng(4)
    z = rng.integers(0, 4, 600)
    x = (rng.random(600) < 0.3 + 0.1 * z).astype(int)
    y = (rng.random(600) < 0.2 + 0.15 * z).astype(int)          # x and y share only z
    _, p, strata, _ = permutation_p(x, y, z, 499, rng)
    assert p > 0.01 and strata == 4
    y2 = np.where(rng.random(600) < 0.7, x, y)                    # y copies x
    _, p2, _, used = permutation_p(x, y2, z, 499, rng)
    assert p2 < 0.001 and used > 499                              # resolved with more permutations


# ---------------------------------------------------------------------- with R


@needs_r
@pytest.mark.parametrize("name", ["M1", "M2", "M3"])
def test_dagitty_implications_agree_with_this_package(name):
    g = build_model(name)
    items = implications(g)          # raises if DAGitty states an independence the graph does not imply
    assert items and all(i.holds_in_graph for i in items)
    statements = [i.statement for i in items] + [i.test for i in items if i.test]
    assert all(cross_check(g, statements))


@needs_r
def test_tests_pass_on_data_from_the_graph_and_fail_when_an_edge_is_missing():
    truth = parse_dagitty("dag { X -> Z  Z -> Y  W -> R_Y  Y -> Y_star  R_Y -> Y_star  X -> R_Y }")
    data = sample(RandomModel(truth, seed=5, low=0.1, high=0.9), 6000, seed=1)
    claimed = truth.with_changes(remove=[("X", "R_Y")])     # says X _||_ R_Y | W
    res = local_tests(claimed, data, implications(claimed), permutations=199)
    target = [r for r in res if r.implication.test.x | r.implication.test.y == {"X", "R_Y"}]
    assert target and all(r.rejected for r in target)
    ok = local_tests(truth, data, implications(truth), permutations=199)
    assert not any(r.rejected for r in ok)


@needs_r
def test_constant_indicator_is_reported_not_tested():
    g = parse_dagitty("dag { X -> Y  Y -> Y_star  R_Y -> Y_star  W }")
    data = pd.DataFrame({"X": [0, 1] * 50, "W": [0, 0, 1, 1] * 25, "R_Y": 0, "Y_star": [0, 1, 1, 0] * 25})
    res = local_tests(g, data, implications(g), permutations=0)
    assert any("one value" in r.note for r in res)


# ---------------------------------------------------------------------- prevalence


def test_prevalence_recovers_a_v_mar_target():
    g = parse_dagitty(VMAR)
    model = RandomModel(g, seed=8, low=0.1, high=0.9)
    truth = model.truth(["Y"])[(1,)]
    data = sample(model, 40000, seed=2)
    r = estimate(g, data, target="Y", bootstrap=30, seed=1)
    assert r.recoverable
    assert abs(r.plugin - truth) < 0.012 and abs(r.logistic - truth) < 0.012
    lo, hi = r.intervals["plugin"]
    assert lo < r.plugin < hi


def test_prevalence_reports_theorem_3():
    g = parse_dagitty("dag { Y -> R_Y  Y -> Y_star  R_Y -> Y_star }")
    data = pd.DataFrame({"R_Y": [0, 1, 0, 1], "Y_star": [1, np.nan, 0, np.nan]})
    r = estimate(g, data, target="Y")
    assert r.recoverable is False and "Theorem 3" in r.method and r.complete_case == 0.5


# ---------------------------------------------------------------------- analysis table


def candidate(n=8):
    rows = {
        "anon_id": [f"P{i // 2}" for i in range(n)],
        "A90_recorded_any": [True, False] * (n // 2),
        "comorbidity__has_source_rows": [False, True] * (n // 2),
        "organism_history__has_source_rows": [False] * n,
        "nursing_visits__has_source_rows": [True] * n,
        "S": ["Urine", "Blood", "Respiratory", "Other"] * (n // 4),
        "W_IP": ["1", "0", "0", "0"] * (n // 4), "W_OP": ["0", "1", "0", "0"] * (n // 4),
        "W_ER": ["0", "0", "1", "0"] * (n // 4), "W_ICU": ["0", "0", "0", "1"] * (n // 4),
        "T_star_year": [2020, 2022, 2021, 2023] * (n // 4),
        "D_national_recorded": ["10", "30.5", "60", "99"] * (n // 4),
        "R_B": [0] * n, "B_star": ["Female", "Male"] * (n // 2),
        "R_G": [0] * (n - 1) + [1], "G_star": ["18", "39", "40", "74", "75", "87", "60", None][:n],
        "comorbidity__records_json": [None] * n,
        "organism_history__records_json": [None] * n,
    }
    # Elixhauser categories recorded more than 90 days before the culture count; later records
    # (inside the exposure window) and other conditions do not
    elix = ["Congestive heart failure", "Renal failure", "Obesity", "Depression", "Hypothyroidism", "Liver disease"]
    rec = lambda names, days: json.dumps([{"comorbidity_component": c, "comorbidity_component_start_days_culture": d}  # noqa: E731
                                          for c, d in zip(names, days)])
    rows["comorbidity__records_json"][1] = rec([elix[0], elix[1], "Abdominal pain"], ["400", "30", "500"])   # 1 counted
    rows["comorbidity__records_json"][3] = rec(elix[:5], ["91"] * 5)                                         # 5 counted
    rows["comorbidity__records_json"][5] = rec(elix[:3] + [elix[0]], ["200"] * 4)                            # 3 counted
    rows["organism_history__has_source_rows"] = [False, False, True, False, True, False, False, False][:n]
    rows["organism_history__records_json"][2] = json.dumps([{"prior_infecting_organism_days_to_culture": "200"}])
    rows["organism_history__records_json"][4] = json.dumps([{"prior_infecting_organism_days_to_culture": "10"}])
    for k, cat in enumerate(["resistant", "susceptible", "intermediate", None]):
        p = f"ast_00{k + 1}"
        cats = [cat, "resistant", None, "susceptible"] * (n // 4)
        rows[f"{p}__category_star"] = cats
        rows[f"{p}__R_SIR"] = [0 if c else 1 for c in cats]
        rows[f"{p}__R_binary"] = [0 if c in ("resistant", "susceptible") else 1 for c in cats]
        rows[f"{p}__Y_star"] = [1.0 if c == "resistant" else 0.0 if c == "susceptible" else np.nan for c in cats]
    return pd.DataFrame(rows)


PREFIXES = {"a": "ast_001", "b": "ast_002", "c": "ast_003", "d": "ast_004"}


def test_analysis_table_codes_every_node():
    from amr_identifiability.analysis_table import build, measured_nodes, one_per_patient

    t = build(candidate(), PREFIXES, upstream=["a", "b", "c"], downstream="d")
    # the order without an age is left out: sex and age are fully observed in the graphs
    assert len(t) == 7 and t.attrs["excluded"] == 1 and "R_G" not in t and "G_star" not in t
    assert list(t["S"][:4]) == [0, 1, 2, 3] and list(t["W"][:4]) == [0, 1, 2, 3]
    assert list(t["T"][:4]) == [0, 1, 0, 1] and list(t["D_star"][:4]) == [0, 1, 2, 3] and (t["R_D"] == 0).all()
    assert list(t["G"]) == [0, 0, 0, 2, 3, 3, 1] and list(t["B"]) == [0, 1] * 3 + [0]
    assert list(t["C"]) == [0, 1, 0, 3, 0, 2, 0] and t.attrs["comorbidity"] == "Elixhauser count"
    assert list(t["H"]) == [0, 0, 1, 0, 0, 0, 0]   # the prior organism 10 days before is in the exposure window
    # intermediate counts as a non-resistant result by default
    assert t["R_Yj3"][0] == 0 and t["Yj3_star"][0] == 0
    assert measured_nodes(t) >= {"A", "B", "G", "C", "D", "H", "N", "S", "T", "W", "Yj1", "Yj2", "Yj3", "Yk"}
    assert len(one_per_patient(t)) == 4


def test_analysis_table_intermediate_as_missing():
    from amr_identifiability.analysis_table import build

    t = build(candidate(), PREFIXES, upstream=["a", "b", "c"], downstream="d", intermediate="missing")
    assert t["R_Yj3"][0] == 1 and np.isnan(t["Yj3_star"][0])


def test_never_missing_variable_becomes_fully_observed():
    from amr_identifiability.data_check import fully_recorded

    g = parse_dagitty("dag { B -> Y  B -> B_star  R_B -> B_star  Y -> Y_star  R_Y -> Y_star  B -> R_Y }")
    data = pd.DataFrame({"B_star": [0, 1, 1, 0], "R_B": 0, "R_Y": [0, 1, 0, 1], "Y_star": [1, np.nan, 0, np.nan]})
    g2, t2, done = fully_recorded(g, data)
    assert done == ["B"] and "B" in g2.fully_observed and "R_B" not in g2.nodes
    assert list(t2["B"]) == [0, 1, 1, 0] and "Y" in g2.partially_observed


def test_random_tables_keep_margins_and_match_brute_force_shuffling():
    from amr_identifiability.dagitty_bridge import _random_tables

    rng = np.random.default_rng(11)
    R, C = np.array([[3, 5, 2], [7, 0, 4]]), np.array([[4, 4, 2], [5, 3, 3]])
    t = _random_tables(R, C, 500, rng)
    assert (t.sum(axis=3) == R[:, None, :]).all() and (t.sum(axis=2) == C[:, None, :]).all() and (t >= 0).all()

    z = rng.integers(0, 3, 300)
    x = rng.integers(0, 3, 300)
    y = np.where(rng.random(300) < 0.15, x % 2, rng.integers(0, 2, 300))   # a weak dependence
    _, p_tables, _, _ = permutation_p(x, y, z, 4000, rng, max_permutations=4000)
    observed = chisq_statistic(x, y, z)
    hits = 0
    for _ in range(4000):
        xs = x.copy()
        for s in range(3):
            idx = np.flatnonzero(z == s)
            xs[idx] = rng.permutation(xs[idx])
        hits += chisq_statistic(xs, y, z) >= observed - 1e-9
    p_shuffle = (1 + hits) / 4001
    assert abs(p_tables - p_shuffle) < 4 * np.sqrt(p_shuffle * (1 - p_shuffle) / 4000) + 0.005


@needs_r
def test_tests_from_count_tables_equal_dagitty_on_the_rows():
    from amr_identifiability.counts import count_cells, counts_test, stratified_table
    from amr_identifiability.dagitty_bridge import test_spec

    g = parse_dagitty("dag { A -> Y  A -> W  W -> R_Y  S -> R_Y  S -> W  Y -> Y_star  R_Y -> Y_star  A -> X  X -> X_star  R_X -> X_star  W -> R_X  X -> R_Y }")
    data = sample(RandomModel(g, seed=12, low=0.1, high=0.9), 4000, seed=3)
    items = [i for i in implications(g) if i.testable]
    rows = local_tests(g, data, items, permutations=0)
    cells, n = count_cells(data, [c for c in data.columns if c != "anon_id"])
    for item, r in zip(items, rows):
        if not r.df:
            continue
        t = counts_test(stratified_table(cells, n, test_spec(g, item.test)), permutations=0)
        assert t["x2"] == pytest.approx(r.x2, rel=1e-9) and t["df"] == r.df
        assert t["p"] == pytest.approx(r.p, rel=1e-7, abs=1e-12)
        assert t["rmsea"] == pytest.approx(r.rmsea, rel=1e-7, abs=1e-9)
