import pytest

from amr_identifiability import build_model, load_dagitty, parse_dagitty, to_dagitty


def test_file_reads_every_arrow(dagitty_file):
    path, _ = dagitty_file
    text = path.read_text()
    assert load_dagitty(path).graph.number_of_edges() == text.count("->")


def test_built_model_equals_file(dagitty_file):
    """The models in code and the DAGitty files must not drift apart."""
    path, (name, n_upstream) = dagitty_file
    from_file, built = load_dagitty(path), build_model(name, n_upstream)
    assert from_file.edges == built.edges
    assert from_file.latent == built.latent
    assert from_file.nodes == built.nodes


def test_round_trip(dagitty_file):
    path, _ = dagitty_file
    g = load_dagitty(path)
    again = parse_dagitty(to_dagitty(g))
    assert again.edges == g.edges and again.latent == g.latent
    assert again.positions.keys() == g.positions.keys()


@pytest.mark.parametrize("name", ["M1", "M2", "M3"])
@pytest.mark.parametrize("n_upstream", [1, 2, 4])
def test_models_are_valid_m_graphs(name, n_upstream):
    g = build_model(name, n_upstream)
    assert g.validate() == []
    masking = g.self_masking()
    results = g.partially_observed - {"D"}   # the culture results; U_C does not reach ADI
    if name == "M1":
        assert masking == {}
    elif name == "M2":
        # U_C -> U_B -> Y and U_C -> U_W -> R_Y for every culture result
        assert set(masking) == results
        assert all("unrecorded cause" in reason for reason in masking.values())
    else:
        assert masking == {"Yk": "direct edge Yk -> R_Yk"}


def test_m2_adds_only_u_c():
    m1, m2 = build_model("M1"), build_model("M2")
    assert m2.edges - m1.edges == {("U_C", "U_B"), ("U_C", "U_W")}
    assert m2.latent - m1.latent == {"U_C"}


def test_m3_adds_only_self_masking():
    assert build_model("M3").edges - build_model("M1").edges == {("Yk", "R_Yk")}


def test_unknown_model():
    with pytest.raises(ValueError):
        build_model("M4")


def test_parser_handles_quoted_labels_and_bidirected():
    g = parse_dagitty('dag {\n"A: long label" [latent,pos="1,2"]\nB\n"A: long label" -> B\nB <-> C\n}')
    assert ("A", "B") in g.edges and "A" in g.latent and g.positions["A"] == (1.0, 2.0)
    assert {"L_B_C"} <= g.latent and ("L_B_C", "C") in g.edges


def test_parser_rejects_non_dagitty():
    with pytest.raises(ValueError):
        parse_dagitty("graph { a -> b }")


def test_open_paths_match_listing_every_path():
    """The pruned search for open paths finds exactly the open ones among all simple paths."""
    import random

    from amr_identifiability.mgraph import MGraph

    rng = random.Random(1)
    for _ in range(200):
        n = rng.randint(4, 9)
        nodes = [f"v{i}" for i in range(n)]
        edges = [(nodes[i], nodes[j]) for i in range(n) for j in range(i + 1, n) if rng.random() < 0.35]
        if not edges:
            continue
        g = MGraph(edges, nodes=set(nodes))
        x, y = rng.sample(nodes, 2)
        rest = [v for v in nodes if v not in (x, y)]
        z = set(rng.sample(rest, rng.randint(0, min(3, len(rest)))))
        for cutoff in (None, 3):
            every = {r.path for r in g.paths(x, y, z, max_paths=10**9, max_length=cutoff) if r.open}
            assert {r.path for r in g.paths(x, y, z, only_open=True, max_paths=10**9, max_length=cutoff)} == every


def test_m1_with_armd_reporting_rules_implies_s1_to_s4():
    """The sequential recovery of the framework document (Section 8): S1–S4 hold in M1 with the
    ARMD reporting rules; the single upstream condition and the S, W, T set do not suffice."""
    from amr_identifiability.models import ARMD_REPORTING

    X = {"A", "B", "C", "G", "H", "N", "S", "T", "W"}
    J = {"Yj1", "Yj2", "Yj3", "Yj4"}
    RJ = {"R_" + y for y in J}
    g = build_model("M1", 4, ARMD_REPORTING)
    sep = g.is_d_separated
    assert sep("Yj1", {"R_Yj1", "R_Yj3"}, X) and sep("Yj3", {"R_Yj1", "R_Yj3"}, X)          # S1
    assert sep("Yj4", {"R_Yj1", "R_Yj3", "R_Yj4"}, X | {"Yj1", "Yj3"})                       # S2
    assert not sep("Yj4", {"R_Yj2"}, X | {"Yj1", "Yj3"})
    assert sep("Yj2", RJ, X | {"Yj1", "Yj3", "Yj4"})                                         # S3
    assert sep("Yk", RJ | {"R_Yk"}, X | J)                                                   # S4
    assert not all(sep(v, RJ, X) for v in J | {"Yk"})            # the single upstream condition fails
    for v in X:                                                   # every covariate is needed
        assert not sep("Yk", {"R_Yk"}, (X - {v}) | J | RJ)
    assert not sep("Yk", {"R_Yk"}, {"S", "W", "T"} | J | RJ)
    for name in ("M2", "M3"):
        assert not build_model(name, 4, ARMD_REPORTING).is_d_separated("Yk", RJ | {"R_Yk"}, X | J)
