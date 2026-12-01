"""Counterexamples for non-identification: two models of the same m-graph with the same observed
law and different targets.

Theorem 3 of Mohan & Pearl (2021) and the completeness results of Nabi, Bhattacharya & Shpitser
(2020) prove non-identification by the existence of such a pair. This module constructs one,
numerically, for small discrete graphs, so the proof can be checked rather than cited:

    w = counterexample(graph, ["Y"])
    w.found, w.observed_gap, w.target_gap        # True, < 1e-9, e.g. 0.12
    w.model_a, w.model_b                          # two RandomModel objects

Method: start from a random model A (every conditional table strictly inside (0, 1)); search
for model B, in the same graph, that keeps the observed-data distribution P(V*, V_o, R) equal to
A's while moving P(target) as far as possible. The search minimises

    -|P_B(target) - P_A(target)| + penalty * ||P_B(observed) - P_A(observed)||²

over B's conditional tables (logit parameters), then refines with the penalty raised. The pair is
accepted only when the observed laws agree to `tol` and the targets differ by at least
`min_gap`. Failure to find a pair is not a proof of identification. Note that some targets that
are not recoverable in Mohan & Pearl's sense are still determined for generic models (a shadow
variable, shadow.py): the models that break them form a set of measure zero, which a search from
a random model does not reach, so no pair is reported, correctly.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from amr_identifiability.mgraph import MGraph
from amr_identifiability.simulate import RandomModel


@dataclass
class Counterexample:
    found: bool
    target: list
    observed_gap: float          # max |P_A(o) - P_B(o)| over observed cells
    target_gap: float            # max |P_A(t) - P_B(t)| over target values
    model_a: RandomModel
    model_b: RandomModel
    truth_a: dict
    truth_b: dict
    note: str = ""


def _params(m: RandomModel) -> np.ndarray:
    out = []
    for n in m.nodes:
        p = np.clip(m.cpt[n], 1e-9, 1)
        out.append(np.log(p[..., 1:] / p[..., :1]).ravel())     # logits against level 0
    return np.concatenate(out)


def _set(m: RandomModel, theta: np.ndarray) -> None:
    i = 0
    for n in m.nodes:
        shape = m.cpt[n].shape
        size = int(np.prod(shape[:-1], dtype=int)) * (shape[-1] - 1)
        z = theta[i:i + size].reshape(shape[:-1] + (shape[-1] - 1,))
        i += size
        full = np.concatenate([np.zeros(shape[:-1] + (1,)), z], axis=-1)
        full = np.exp(full - full.max(axis=-1, keepdims=True))
        m.cpt[n] = full / full.sum(axis=-1, keepdims=True)
    m.p1 = {n: m.cpt[n][..., 1] for n in m.nodes}
    m._joint = None


def counterexample(graph: MGraph, target: Sequence[str], given: Sequence[str] = (), seed: int = 0, min_gap: float = 0.02,
                   tol: float = 1e-8, restarts: int = 4) -> Counterexample:
    from scipy.optimize import least_squares, minimize  # noqa: F401 (L-BFGS-B and least squares only)

    target, given = list(target), list(given)
    a = RandomModel(graph, seed=seed)
    obs_a = a.observed().probs.ravel()
    truth_a = a.truth(target, given)
    keys = sorted(truth_a)
    ta = np.array([truth_a[k] for k in keys])
    best = None
    for r in range(restarts):
        b = copy.deepcopy(a)
        rng = np.random.default_rng(seed + 1000 + r)
        theta0 = _params(a) + rng.normal(0, 0.5, len(_params(a)))

        def gaps(theta):
            _set(b, theta)
            ob = b.observed().probs.ravel()
            tb = b.truth(target, given)
            return ob - obs_a, np.array([tb[k] for k in keys]) - ta

        # penalties of increasing weight push the target apart while the observed laws are pulled
        # together. No equality-constrained solver here: the observed law has more cells than the
        # model has parameters (many are structural zeros, and they always sum to 1), and SLSQP
        # needs no more equality constraints than variables. SciPy before 1.16 refused such a
        # problem; the C port in SciPy 1.16.0 writes out of bounds on it and corrupts the heap
        # (found with Guard Malloc; it surfaced as random crashes at interpreter exit).
        for penalty in (1e2, 1e4, 1e6, 1e8):
            def f(theta, penalty=penalty):
                do, dt = gaps(theta)
                return -np.max(np.abs(dt)) + penalty * float(do @ do)

            res = minimize(f, theta0, method="L-BFGS-B", options={"maxiter": 4000})
            theta0 = res.x
        # project onto the set of models with exactly A's observed law (least squares to machine
        # precision); the target moves little, because the search left it far from A's
        proj = least_squares(lambda th: gaps(th)[0], theta0, xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=20000)
        do, dt = gaps(proj.x)
        cand = (float(np.max(np.abs(do))), float(np.max(np.abs(dt))), proj.x)
        if best is None or (cand[0] <= tol and cand[1] > best[1]) or (best[0] > tol and cand[0] < best[0]):
            best = cand
        if best[0] <= tol and best[1] >= min_gap:
            break
    b = copy.deepcopy(a)
    _set(b, best[2])
    truth_b = b.truth(target, given)
    found = best[0] <= tol and best[1] >= min_gap
    note = "" if found else ("the observed laws could not be matched" if best[0] > tol
                             else f"the targets differ by only {best[1]:.3g}")
    return Counterexample(found, target, best[0], best[1], a, b, truth_a, truth_b, note)
