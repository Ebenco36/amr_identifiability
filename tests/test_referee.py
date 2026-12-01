"""The referee (referee.py): independent of the engine, and right on cases with known answers."""

import ast
from pathlib import Path

import pytest

from amr_identifiability.adapters import as_mgraph
from amr_identifiability.referee import (collider_paths, cross_graph, inducing, inducing_graph, joined, model_dimension, path_graph,
                                         pins, pins_effect, pins_full_law, random_bank, strict_no)

G = lambda text: as_mgraph("dag {" + text + "}")  # noqa: E731


def test_it_never_uses_the_engine():
    tree = ast.parse(Path(__file__).resolve().parents[1].joinpath("src/amr_identifiability/referee.py").read_text())
    imported = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)} | {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    assert not any(m and ("engine" in m or "viz" in m or "model" == m.split(".")[-1]) for m in imported), imported


@pytest.mark.parametrize("text, target, expected", [
    ("X -> Y  R_Y", ["Y"], True),                 # MCAR
    ("X -> Y  X -> R_Y", ["Y"], True),            # MAR
    ("Y -> R_Y", ["Y"], False),                   # self-masking
    ("X -> R_Y  Y -> R_X", ["X", "Y"], True),     # Mohan & Pearl 2021, Example 4b (R-factorisation)
])
def test_textbook_targets(text, target, expected):
    assert pins(G(text), target) is expected


def test_generic_and_strict_answers_differ_where_the_paper_says_they_do():
    g = G("Y -> I  I -> R_I")                     # Mohan & Pearl 2021, Example 7: a shadow variable
    assert pins(g, ["I"]) is True and strict_no(g, ["I", "R_I"], ["I"])


def test_too_simple_a_hidden_variable_can_fake_identification():
    g = G("U [latent]  U -> X  U -> R_X  Z -> X  Z -> R_Z")
    assert pins(g, ["X"], hidden_levels=3) is False


def test_effects_and_the_full_law():
    assert pins_effect(G("Z -> X  Z -> Y  X -> Y  R_Z"), "Y", "X") is True
    assert pins_effect(G("U [latent]  U -> X  U -> Y  X -> Y"), "Y", "X") is False
    assert pins_full_law(G("X1 -> R_X2  X2 -> R_X1")) is True
    assert pins_full_law(G("X1 -> R_X2  R_X1 -> R_X2  X2")) is False      # a colluder


def test_testability_by_dimension():
    rank, saturated = model_dimension(G("X -> R_X"))
    assert rank == saturated                       # one variable: nothing to test
    rank, saturated = model_dimension(G("X1 -> X2  R_X1  R_X2"))
    assert rank < saturated                        # MCAR with two variables restricts the data


def test_paths_and_certificate_graphs():
    g = G("X -> Z  R_X <- Z  U [latent]  U -> Z  U -> R_X")
    assert joined(g, "X", "R_X") and ["X", "Z", "R_X"] in collider_paths(g, "X", "R_X")
    sub = path_graph(g, ["X", "Z", "R_X"])
    assert ("Z", "R_X") not in sub.edges and {("U", "Z"), ("U", "R_X"), ("X", "Z")} <= sub.edges
    cc = cross_graph(G("X1 -> X2  X1 -> X3  X2 -> R_X1  R_X1 -> R_X2  X1 -> R_X2"), "X1", "X2")
    assert ("X1", "X3") not in cc.edges and pins(cc, ["X1", "X2"]) is False
    fig4a = G("X -> Y  U1 [latent] U1 -> Y  U1 -> Z  U2 [latent] U2 -> Z  U2 -> R_Y  Z -> R_Y")
    assert inducing(fig4a, "Y", "R_Y") and pins_effect(inducing_graph(fig4a, "Y", "R_Y"), "Y", "X") is False


def test_random_bank_is_reproducible_and_distinct():
    a, b = random_bank(30, 1), random_bank(30, 1)
    assert [sorted(g.edges) for g in a] == [sorted(g.edges) for g in b]
    assert len({(tuple(sorted(g.edges)), tuple(sorted(g.latent))) for g in a}) == 30
