"""Counterexamples for non-identification (witness.py): found where the theory says, never where
the target is identified."""

import pytest

pytest.importorskip("scipy")

from amr_identifiability.adapters import as_mgraph
from amr_identifiability.witness import counterexample


@pytest.mark.parametrize("text, target", [
    ("Y -> R_Y\nY", ["Y"]),                                       # self-masking, no shadow variable
    ("X -> Y\nX -> R_Y\nY <-> R_Y", ["Y"]),                        # hidden common cause of Y and R_Y
    ("dag {\n H [latent]\n M -> T\n T -> O\n M -> R_O\n H -> T\n H -> O\n H -> R_O\n}", ["O"]),   # heat wave
])
def test_pairs_found_and_exact(text, target):
    w = counterexample(as_mgraph(text), target)
    assert w.found and w.observed_gap < 1e-10 and w.target_gap >= 0.02
    # recompute independently from the two models
    import numpy as np

    assert np.max(np.abs(w.model_a.observed().probs - w.model_b.observed().probs)) < 1e-10
    assert max(abs(w.truth_a[k] - w.truth_b[k]) for k in w.truth_a) >= 0.02


@pytest.mark.parametrize("text, target", [
    ("X -> Y\nX -> R_Y", ["Y"]),                                                       # MAR: identified
    ("X1 -> R_X2\nR_X1 -> R_X2\nX1 -> X2\nX1\nX2\nR_X1\nR_X2", ["X1", "X2"]),         # colluder: target law identified
    ("X -> Y\nY -> R_Y", ["Y"]),                                                       # shadow variable: generically identified
])
def test_no_pair_where_the_target_is_determined(text, target):
    w = counterexample(as_mgraph(text), target)
    assert not w.found and w.target_gap < 1e-8
