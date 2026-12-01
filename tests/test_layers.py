"""Mohan & Pearl's methods one by one (engine.layers) and their estimators (prevalence.estimate_layers).

Every formula a layer gives must equal the truth exactly on the population, and every estimator
must be unbiased in large samples. The R-factorisation weighting form must equal the plug-in value
of the R-factorisation formula on any sample.
"""

import numpy as np
import pytest

from amr_identifiability import build_model
from amr_identifiability.dagitty import parse_dagitty
from amr_identifiability.engine import layers
from amr_identifiability.estimand import evaluate
from amr_identifiability.prevalence import Coded, _domains, estimate_layers, expression_columns, rfactor_estimate, target_symbol
from amr_identifiability.simulate import RandomModel

from test_data_check import sample

pd = pytest.importorskip("pandas")

GRAPHS = {
    "small": ("dag { A -> Y  A -> W  W -> R_Y  S -> R_Y  S -> W  Y -> Y_star  R_Y -> Y_star "
              "A -> X  X -> X_star  R_X -> X_star  W -> R_X  X -> R_Y }", "Y"),
    "v-MAR": ("dag { Z -> Y  Z -> R_Y  Y -> Y_star  R_Y -> Y_star }", "Y"),
    "R to R": ("dag { X -> Y  X -> X_star  R_X -> X_star  Y -> Y_star  R_Y -> Y_star  X -> R_Y  R_X -> R_Y }", "Y"),
    "chain of results": ("dag { A -> X  X -> Y  X -> X_star  R_X -> X_star  Y -> Y_star  R_Y -> Y_star  "
                         "X -> R_Y  A -> R_X  U [latent]  U -> A  U -> Y }", "Y"),
}


def graphs():
    out = [(name, parse_dagitty(text), target) for name, (text, target) in GRAPHS.items()]
    out.append(("M1, one upstream", build_model("M1", 1), "Yk"))
    return out


def value(expr, table, target):
    return evaluate(expr, table, {target_symbol(expr, target): 1})


@pytest.mark.parametrize("name,g,target", graphs(), ids=[x[0] for x in graphs()])
def test_every_layer_formula_is_exact_on_the_population(name, g, target):
    lay = layers(g, target)
    found = [k for k in ("sequential", "rfactorisation", "intervention") if (lay.get(k) or {}).get("found")]
    if lay["theorem3"]["applies"]:
        assert not found
        return
    assert found, f"no layer recovers P({target}) in {name}"
    for seed in (1, 2):
        model = RandomModel(g, seed=seed)
        truth = model.truth([target])[(1,)]
        obs = model.observed()
        for k in found:
            assert value(lay[k]["expr"], obs, target) == pytest.approx(truth, abs=1e-9), (name, k)
        if lay["cases"]["complete"]["holds"]:
            assert value(lay["cases"]["complete"]["expr"], obs, target) == pytest.approx(truth, abs=1e-9)


def test_layers_on_m1_m2_m3():
    for name in ("M1", "M2", "M3"):
        lay = layers(build_model(name), "Yk")
        assert lay["mechanism"]["mechanism"] == "MNAR"
        if name == "M1":
            assert lay["sequential"]["found"] and lay["rfactorisation"]["found"]
            assert not lay["rfactorisation"]["theorem2"]["applies"]          # indicators share causes
            assert not lay["cases"]["complete"]["holds"]
        else:
            assert lay["theorem3"]["applies"]


@pytest.mark.parametrize("name", ["small", "R to R"])
def test_weighting_form_equals_the_r_factorisation_formula_on_samples(name):
    g = parse_dagitty(GRAPHS[name][0])
    target = GRAPHS[name][1]
    rf = layers(g, target)["rfactorisation"]
    data = sample(RandomModel(g, seed=3), 20000, seed=4)
    b = expression_columns(rf["expr"])
    coded = Coded.from_frame(data, sorted(b))
    plug = evaluate(rf["expr"], coded.table(), {target_symbol(rf["expr"], target): 1}, domains=_domains(b, coded))
    assert rfactor_estimate(data, g, rf, target)["value"] == pytest.approx(plug, abs=1e-12)


@pytest.mark.parametrize("name", ["M1", "chain of results"])
def test_estimators_are_unbiased(name):
    g = build_model("M1", 1) if name == "M1" else parse_dagitty(GRAPHS[name][0])
    target = "Yk" if name == "M1" else GRAPHS[name][1]
    lay = layers(g, target)
    model = RandomModel(g, seed=2)
    truth = model.truth([target])[(1,)]
    runs = [estimate_layers(g, sample(model, 60000, seed=50 + s), target, lay, bootstrap=0)["estimates"] for s in range(12)]
    if name == "M1":
        # nine covariates and the upstream result: some cells of the sequential formula are empty
        # even at 60,000 records, so its plug-in is not defined (the weighting form is)
        assert all(r["sequential_plugin"]["value"] is None and "positivity" in r["sequential_plugin"]["note"] for r in runs)
    keys = ("rfactorisation",) if name == "M1" else ("sequential_plugin", "rfactorisation")
    errors = pd.DataFrame([{k: r[k]["value"] - truth for k in keys} for r in runs])
    for k in keys:
        se = errors[k].std() / np.sqrt(len(errors))
        assert abs(errors[k].mean()) < 4 * se + 1e-4, (k, errors[k].mean(), se)


def test_shared_bootstrap_gives_intervals_for_differences():
    g = parse_dagitty(GRAPHS["small"][0])
    lay = layers(g, "Y")
    data = sample(RandomModel(g, seed=6), 6000, seed=7)
    out = estimate_layers(g, data, "Y", lay, bootstrap=60, seed=1)
    keys = {d["a"] + "-" + d["b"] for d in out["differences"]}
    assert "sequential_plugin-rfactorisation" in keys
    for d in out["differences"]:
        if d["interval"]:
            assert d["interval"][0] <= d["value"] + 0.05 and d["agree"] in (True, False)


def to_cells(frame):
    """Rows -> distinct combinations with a count (what a site exports)."""
    cols = [c for c in frame.columns if c != "anon_id"]
    g = frame[cols].fillna(-1).groupby(cols).size().reset_index(name="_n")
    return g.replace(-1, np.nan), g["_n"].to_numpy(dtype=float)


@pytest.mark.parametrize("name", ["small", "R to R"])
def test_count_tables_give_the_same_estimates_as_rows(name):
    g = parse_dagitty(GRAPHS[name][0])
    target = GRAPHS[name][1]
    lay = layers(g, target)
    data = sample(RandomModel(g, seed=8), 20000, seed=9)
    rows = estimate_layers(g, data, target, lay, bootstrap=0)
    cells, n = to_cells(data)
    assert len(cells) < len(data) / 20
    counted = estimate_layers(g, cells.drop(columns="_n"), target, lay, bootstrap=0, weights=n)
    for k, v in rows["estimates"].items():
        assert counted["estimates"][k]["value"] == pytest.approx(v["value"], abs=1e-9), k


def test_poisson_replicates_are_reproducible_by_index():
    from amr_identifiability.prevalence import poisson_replicates

    groups = np.repeat(np.arange(50), 3)
    a = poisson_replicates(groups, 10, seed=4)
    b = poisson_replicates(groups, 4, seed=4, start=6)
    assert np.array_equal(a[6:], b)                       # replicates can be made in separate jobs
    assert (a.reshape(10, 50, 3).std(axis=2) == 0).all()  # one count per patient, shared by its rows


def test_tilted_formula_recovers_the_truth_under_self_masking_with_the_true_lambda():
    """Population with logit P(R_Y = 1 | x, y) = h(x) + lam * y: the tilt with that lam is exact."""
    from amr_identifiability.estimand import Table
    from amr_identifiability.sensitivity import TiltTable

    g = parse_dagitty("dag { X -> Y  X -> R_Y  Y -> Y_star  R_Y -> Y_star }")
    lay = layers(g, "Y")
    expr = lay["sequential"]["expr"]
    rng = np.random.default_rng(3)
    px = np.array([0.3, 0.7]); py = rng.uniform(0.1, 0.9, 2); h = rng.normal(0, 1, 2)
    for lam in (-1.5, 0.0, 0.8):
        t = np.zeros((2, 3, 2))               # X, Y_star (0, 1, missing), R_Y
        truth = 0.0
        for x in (0, 1):
            for y in (0, 1):
                p = px[x] * (py[x] if y else 1 - py[x])
                miss = 1 / (1 + np.exp(-(h[x] + lam * y)))
                t[x, y, 0] += p * (1 - miss)
                t[x, 2, 1] += p * miss
                truth += p * y
        tab = Table(("X", "Y_star", "R_Y"), t)
        got = evaluate(expr, TiltTable(tab, "Y", lam), {target_symbol(expr, "Y"): 1})
        assert got == pytest.approx(truth, abs=1e-12), lam
        if lam:
            assert abs(evaluate(expr, tab, {target_symbol(expr, "Y"): 1}) - truth) > 1e-3   # the untilted formula is biased


@pytest.mark.parametrize("smooth", [False, True])
def test_weighting_tilt_recovers_the_truth_under_self_masking_with_the_true_lambda(smooth):
    """The same population for the R-factorisation route: rows are cells weighted by their
    probability. With the true lambda the weighting form is exact; lambda = 0 is the untilted formula."""
    from amr_identifiability.prevalence import rfactor_curve

    g = parse_dagitty("dag { X -> Y  X -> R_Y  Y -> Y_star  R_Y -> Y_star }")
    rf = layers(g, "Y")["rfactorisation"]
    rng = np.random.default_rng(3)
    px = np.array([0.3, 0.7]); py = rng.uniform(0.1, 0.9, 2); h = rng.normal(0, 1, 2)
    for lam in (-1.5, 0.0, 0.8):
        rows, truth = [], 0.0
        for x in (0, 1):
            for y in (0, 1):
                p = px[x] * (py[x] if y else 1 - py[x])
                miss = 1 / (1 + np.exp(-(h[x] + lam * y)))
                rows += [(x, y, 0, p * (1 - miss)), (x, np.nan, 1, p * miss)]
                truth += p * y
        cells = pd.DataFrame(rows, columns=["X", "Y_star", "R_Y", "w"])
        got = rfactor_curve(cells, g, rf, "Y", [0.0, lam], smooth=smooth, weights=cells["w"].to_numpy())
        # X has two levels, so the logistic fits are saturated: exact up to their small ridge penalty
        assert got[1]["value"] == pytest.approx(truth, abs=1e-5 if smooth else 1e-12), lam
        assert got[0]["value"] == pytest.approx(rfactor_estimate(cells, g, rf, "Y", weights=cells["w"].to_numpy(), smooth=smooth)["value"])
        if lam:
            assert abs(got[0]["value"] - truth) > 1e-3


def test_a_search_that_runs_out_of_time_is_no_verdict():
    # a latent facility behind ADI, its missingness and reporting: ADI is then confounded with its
    # own indicator and lies on a path between Yk and R_Yk, and both searches run very long
    import time

    g = build_model("M1", 4).with_changes(add=[("U_F", "D"), ("U_F", "R_D"), ("U_F", "U_L"), ("U_F", "U_W"), ("U_F", "S")],
                                          latent={"U_F"})
    start = time.monotonic()
    lay = layers(g, "Yk", time_limit=2)
    assert time.monotonic() - start < 30
    for key in ("sequential", "rfactorisation"):
        assert lay[key]["found"] is False and lay[key]["timedOut"] is True and lay[key]["seconds"] == 2


def test_sparse_table_equals_the_dense_table():
    """Wide formulas use SparseTable (the dense array would be too large): same probabilities, with weights."""
    from amr_identifiability.estimand import Table
    from amr_identifiability.prevalence import SparseTable

    rng = np.random.default_rng(0)
    shape = (2, 3, 4, 5)
    codes = np.column_stack([rng.integers(0, k, 500) for k in shape])
    weights = rng.integers(1, 6, 500).astype(float)
    cols = ("a", "b", "c", "d")
    dense = np.zeros(shape)
    np.add.at(dense, tuple(codes.T), weights)
    t, s = Table(cols, dense / dense.sum()), SparseTable(cols, codes, shape, weights)
    for event, given in [({"a": 1}, {}), ({"b": 2, "d": 4}, {}), ({"c": 3}, {"a": 0, "b": 1}), ({"d": 0}, {"a": 1, "b": 2, "c": 3})]:
        assert s.prob({**event, **given}) == pytest.approx(t.prob({**event, **given}), abs=1e-12)
        if given:
            assert s.conditional(event, given) == pytest.approx(t.conditional(event, given), abs=1e-12)


def test_curve_tilts_the_weighting_form_when_the_sequential_sums_are_too_large():
    from amr_identifiability.sensitivity import curve

    g = parse_dagitty(GRAPHS["small"][0])
    lay = layers(g, "Y")
    data = sample(RandomModel(g, seed=6), 4000, seed=7)
    small = curve(data, "Y", lay, [-1.0, 0.0, 1.0], graph=g)
    wide = curve(data, "Y", lay, [-1.0, 0.0, 1.0], graph=g, max_terms=0)
    assert small["route"] == "sequential" and wide["route"] == "rfactorisation"
    v = wide["kinds"]["plugin"]["value"]
    assert v[1] == pytest.approx(rfactor_estimate(data, g, lay["rfactorisation"], "Y")["value"]) and v[0] < v[1] < v[2]
    assert curve(data, "Y", lay, [0.0], max_terms=0) is None   # the weighting form needs the graph
