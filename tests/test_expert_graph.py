"""The revised ARMD m-graphs (amr/graphs.py): structure and identification results."""

import shutil

import pytest

from amr_identifiability.amr.graphs import ARMD_REPORTING, NODES, build, edges, ALL
from mgraph_explorer import ordered_factorisation

Z = ["I", "T", "S", "W", "K", "A_rec", "C_rec", "H_rec", "N_rec", "PR_rec"]


@pytest.mark.parametrize("model", ALL)
@pytest.mark.parametrize("n", [1, 4])
def test_valid_m_graphs(model, n):
    g = build(model, n, ARMD_REPORTING if n == 4 else ())
    assert g.validate() == []
    # no indicator for a history variable: those are measured, not missing
    assert not any(r in g.nodes for r in ("R_B", "R_C", "R_A", "R_H", "R_N", "R_PR", "R_PC"))
    # every edge is documented
    assert all(e.mechanism and e.example and e.evidence in ("data", "domain", "assumption") for e in edges(n))


def test_information_flow_testing_uses_recorded_history_only():
    g = build("M1", 1)
    for true in ("C", "A", "H", "N", "PR", "PC"):
        assert "U_W" not in g.children(true) and "U_L" not in g.children(true)
        assert true in g.latent


def test_m1_conditions_by_d_separation():
    g = build("M1", 1)
    assert g.is_d_separated({"Yj"}, {"R_Yj"}, set(Z))                       # M1.1
    assert g.is_d_separated({"Yk"}, {"R_Yj", "R_Yk"}, set(Z) | {"Yj"})      # M1.2
    for model in ("M2", "M3", "M1Q"):
        assert not build(model, 1).is_d_separated({"Yk"}, {"R_Yj", "R_Yk"}, set(Z) | {"Yj"})


def test_each_recorded_input_to_testing_is_needed():
    g = build("M1", 1)
    for v in ("K", "PR_rec", "N_rec", "C_rec", "H_rec", "A_rec", "W", "S"):
        z = [x for x in Z if x != v]
        assert not g.is_d_separated({"Yk"}, {"R_Yj", "R_Yk"}, set(z) | {"Yj"}), v


def test_four_upstream_sequential_order():
    g = build("M1", 4, ARMD_REPORTING)
    assert ordered_factorisation(g, ["Yj1", "Yj3", "Yj4", "Yj2", "Yk"], Z).recoverable
    assert not ordered_factorisation(g, ["Yj1", "Yj2", "Yj3", "Yj4", "Yk"], Z).recoverable


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")
def test_engine_verdicts():
    from mgraph_explorer.identification.engine import recover

    r = recover(build("M1", 1), ["Yk"], ["I"], time_limit=120)
    assert r["recoverable"] is True and r["method"] == "Theorem 1"
    for v in ("A_rec", "C_rec", "H_rec", "K", "N_rec", "PR_rec", "S", "T", "W"):
        assert v in r["text"]
    for model in ("M2", "M3", "M1Q"):
        assert recover(build(model, 1), ["Yk"], ["I"], time_limit=120)["recoverable"] is False
    # the draft's arrow from true comorbidity into testing makes M1 non-recoverable
    assert recover(build("M1", 1).with_changes(add=[("C", "U_W")]), ["Yk"], ["I"], time_limit=120)["recoverable"] is False


def test_node_table_covers_every_node():
    g = build("M2", 4, ARMD_REPORTING)
    for n in g.nodes:
        base = n[2:] if n.startswith("R_") else n[:-5] if n.endswith("_star") else n
        assert base in NODES or base.startswith("Yj"), n
