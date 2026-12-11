"""Teaching scenarios for the cefepime notebooks (docs/notebooks/cefepime/).

Variables, all binary (1 = resistant, or 1 = missing for an indicator):

    A     true ceftriaxone resistance            R_A   ceftriaxone result missing
    B     true cefepime resistance               R_B   cefepime result missing (R_B = 0: observed)
    C     true meropenem resistance              R_C   meropenem result missing
    D     true resistance to a fourth drug       R_D   (only the Appendix A.2 example needs it)
    U     an unobserved factor (never in the data)
    B*    the recorded cefepime result: B where R_B = 0, missing where R_B = 1
    Q     P(B = 1), the true prevalence of cefepime resistance: the target

Each scenario is a set of logistic structural equations with known coefficients, so its full-data
distribution is known exactly (`exact`) and any sample can be drawn from it (`simulate`). The
observed data hide every value whose indicator is 1 and every unobserved variable, exactly as a
laboratory record would. Nothing here is fitted to real data: the point is that the truth is
known, so every recovery formula can be checked against it.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from graphlib import TopologicalSorter
from typing import Mapping

import numpy as np

from mgraph_explorer.analysis.workflow import dsep_table, evaluate_formula, testability, tilt_curve  # noqa: F401 (re-exported)

LABELS = {"A": "ceftriaxone resistance", "B": "cefepime resistance", "C": "meropenem resistance", "D": "fourth-drug resistance",
          "U": "unobserved factor", "R_A": "ceftriaxone result missing", "R_B": "cefepime result missing",
          "R_C": "meropenem result missing", "R_D": "fourth-drug result missing"}


@dataclass(frozen=True)
class Scenario:
    """A data-generating process. `equations[node] = (intercept, {parent: coefficient})` on the
    logit scale: P(node = 1 | parents) = expit(intercept + sum coefficient * parent). For an
    indicator R_X, node = 1 means X is missing. `latent` nodes are never observed."""

    name: str
    story: str
    equations: Mapping[str, tuple]
    latent: tuple = ()
    target: str = "B"
    extra_edges: tuple = field(default=())      # arrows in the graph with no effect in the equations (none by default)

    @property
    def nodes(self) -> list[str]:
        deps = {n: set(self.equations[n][1]) for n in self.equations}
        return list(TopologicalSorter(deps).static_order())

    @property
    def edges(self) -> list[tuple[str, str]]:
        return sorted({(p, n) for n, (_, coef) in self.equations.items() for p in coef} | set(self.extra_edges))

    @property
    def partially_observed(self) -> list[str]:
        return sorted(n[2:] for n in self.equations if n.startswith("R_"))

    def graph(self) -> str:
        """The m-graph as DAGitty text (proxies X* are added by the tool)."""
        lines = [f"{u} [latent]" for u in self.latent]
        lines += [f"{a} -> {b}" for a, b in self.edges]
        lines += [n for n in self.nodes if not any(n in e for e in self.edges)]
        return "dag {\n" + "\n".join(lines) + "\n}"

    def with_equation(self, node: str, intercept: float, coef: Mapping[str, float], name: str | None = None, story: str | None = None,
                      latent: tuple | None = None) -> "Scenario":
        eq = dict(self.equations)
        eq[node] = (intercept, dict(coef))
        return Scenario(name or self.name, story or self.story, eq, self.latent if latent is None else latent, self.target, self.extra_edges)


def _expit(x):
    return 1.0 / (1.0 + np.exp(-x))


def simulate(sc: Scenario, n: int = 200_000, seed: int = 0):
    """(observed, full): `full` holds every variable, `observed` what a laboratory record holds:
    a partly observed variable is NaN where its indicator is 1; unobserved variables are dropped;
    indicators are left out (the tool reads them from the NaNs)."""
    import pandas as pd

    rng = np.random.default_rng(seed)
    full = {}
    for node in sc.nodes:
        b0, coef = sc.equations[node]
        eta = np.full(n, float(b0))
        for p, c in coef.items():
            eta = eta + c * full[p]
        full[node] = (rng.random(n) < _expit(eta)).astype(int)
    full = pd.DataFrame(full)
    obs = {}
    for node in sc.nodes:
        if node.startswith("R_") or node in sc.latent:
            continue
        x = full[node].astype(float)
        if f"R_{node}" in full:
            x = x.where(full[f"R_{node}"] == 0)
        obs[node] = x
    return pd.DataFrame(obs), full


def exact(sc: Scenario, target: Mapping[str, int] | str | None = None, given: Mapping[str, int] | None = None,
          do: Mapping[str, int] | None = None) -> float:
    """The exact probability of `target` (default: the scenario's target = 1), given `given`,
    under the intervention `do`, from the equations (every binary state is enumerated)."""
    target = {sc.target: 1} if target is None else ({target: 1} if isinstance(target, str) else dict(target))
    given, do = dict(given or {}), dict(do or {})
    nodes = sc.nodes
    num = den = 0.0
    for states in itertools.product((0, 1), repeat=len(nodes)):
        v = dict(zip(nodes, states))
        if any(v[k] != x for k, x in do.items()):
            continue
        p = 1.0
        for node in nodes:
            if node in do:
                continue
            b0, coef = sc.equations[node]
            q = float(_expit(b0 + sum(c * v[k] for k, c in coef.items())))
            p *= q if v[node] else 1 - q
        if all(v[k] == x for k, x in given.items()):
            den += p
            if all(v[k] == x for k, x in target.items()):
                num += p
    return num / den


# ---------------------------------------------------------------------- the scenarios

# shared biology: co-resistance. Ceftriaxone resistance (often an ESBL) makes cefepime resistance far
# more likely; meropenem resistance is rare and more likely in cefepime-resistant isolates.
BIOLOGY = {"A": (-1.1, {}), "B": (-2.6, {"A": 2.4}), "C": (-5.0, {"A": 0.8, "B": 2.2})}


def _sc(name, story, extra, latent=(), base=BIOLOGY, target="B"):
    eq = dict(base)
    eq.update(extra)
    return Scenario(name, story, eq, latent, target)


SCENARIOS = {
    # 1. direct recovery
    "mcar": _sc("MCAR", "Cefepime is tested on a random 40% of isolates, whatever their results.", {"R_B": (0.4, {})}),
    "mar_a": _sc("MAR given A", "Cefepime is tested mostly when ceftriaxone is resistant (a cascade rule).",
                 {"R_B": (2.0, {"A": -3.5})}),
    # 2. conditional recovery: mar_a; it fails when an unobserved factor drives both B and its testing
    "u_confounded": _sc("Unobserved selection", "An unrecorded factor U (say, a referral pathway from long-term care) makes "
                        "cefepime and meropenem resistance more likely and cefepime testing more likely, beyond the cascade rule.",
                        {"U": (-0.8, {}), "B": (-2.9, {"A": 2.4, "U": 1.6}), "C": (-5.2, {"A": 0.8, "B": 2.2, "U": 0.9}),
                         "R_B": (2.2, {"A": -3.2, "U": -2.0})}, latent=("U",)),
    # 3. sequential factorisation: ceftriaxone also partly missing
    "sequential": _sc("Two results missing", "Ceftriaxone is reported less often when meropenem is resistant; cefepime is tested "
                      "when ceftriaxone is resistant, and rarely when ceftriaxone was not reported.",
                      {"R_A": (-1.0, {"C": 1.5}), "R_B": (1.8, {"A": -3.2, "R_A": 1.5})}),
    # 4. R-factorisation: each result's reporting depends on the other drug's result
    "rfact": _sc("Reporting depends on the other result", "Ceftriaxone is suppressed from the report more often when cefepime is "
                 "resistant (selective reporting); cefepime is tested when ceftriaxone is resistant.",
                 {"R_A": (-1.2, {"B": 1.8}), "R_B": (1.6, {"A": -3.0})}),
    "criss_cross": _sc("Criss-cross", "As before, and cefepime is also tested more often when ceftriaxone was suppressed.",
                       {"R_A": (-1.2, {"B": 1.8}), "R_B": (1.6, {"A": -3.0, "R_A": 1.2})}),
    # 5. intervention (Mohan & Pearl 2021, Example 6, Figure 5a) and a Verma constraint
    "intervention": _sc("Reporting chain", "Cefepime resistance affects whether ceftriaxone is reported, ceftriaxone reporting "
                        "affects meropenem testing, meropenem testing affects cefepime reporting, and an unobserved workflow U "
                        "affects both ceftriaxone and cefepime reporting.",
                        {"U": (-0.5, {}), "R_A": (-0.8, {"B": 1.5, "U": 1.2}), "R_C": (-0.5, {"R_A": 1.5}),
                         "R_B": (-0.2, {"R_C": 1.4, "U": 1.3})}, latent=("U",)),
    "verma": _sc("A Verma constraint", "Ceftriaxone and cefepime resistance are independent here (no co-resistance); meropenem "
                 "resistance drives whether cefepime is reported, and cefepime reporting drives ceftriaxone reporting.",
                 {"A": (-1.1, {}), "B": (-1.6, {}), "C": (-3.5, {"A": 1.5, "B": 1.8}), "R_B": (0.2, {"C": -2.0}),
                  "R_A": (-0.6, {"R_B": 1.6})}, base={}),
    # 6. matrix inversion: cefepime resistance drives its own testing; ceftriaxone is a shadow variable
    "self_masking": _sc("Self-masking", "Resistant cefepime results are released, susceptible ones often suppressed: B drives "
                        "its own missingness. Ceftriaxone (A) is recorded for everyone and tells about B.",
                        {"R_B": (1.2, {"B": -2.4})}),
    # 7. causal effect, 8. direct causal query (targets are effects; B partly observed)
    "effect_a": _sc("Effect of A on C", "Cefepime resistance (partly recorded) affects both ceftriaxone and meropenem "
                    "resistance; cefepime is tested when ceftriaxone is resistant. Query: P(C = 1 | do(A = a)).",
                    {"A": (-1.6, {"B": 2.6}), "B": (-1.2, {}), "C": (-5.0, {"A": 0.8, "B": 2.2}), "R_B": (2.0, {"A": -3.5})},
                    base={}, target="C"),
    "effect_b": _sc("Effect of B on C", "Query: P(C = 1 | do(B = b)), with the treatment B itself partly recorded.",
                    {"R_B": (2.0, {"A": -3.5})}, target="C"),
    # 9. complex recovery (Mohan & Pearl 2021, Appendix A.2, Figure 5c), with a fourth drug D
    "complex": Scenario("Interlocking mechanisms", "Four partly recorded results whose reporting depends on other results and on "
                        "each other's reporting (Mohan & Pearl 2021, Figure 5c, relabelled).",
                        {"A": (-1.0, {}), "B": (-1.4, {}), "C": (-2.0, {"A": 1.5, "B": 1.5}), "D": (-1.5, {"C": 2.0}),
                         "R_D": (-0.5, {"C": 1.2}), "R_B": (-0.6, {"A": 1.4, "D": 1.0}), "R_A": (-0.8, {"B": 1.3, "D": 1.1, "R_B": 1.0})}),
}


def naive(observed, target: str = "B") -> float:
    """The recorded-only prevalence: the mean of the recorded results."""
    return float(observed[target].mean())


def add_arrows(sc: Scenario, arrows, latent=(), name: str | None = None, story: str | None = None) -> str:
    """The scenario's graph with more arrows (and latent nodes): a failure case, as graph text."""
    lines = sc.graph().rstrip().rstrip("}").rstrip().split("\n")
    lines += [f"{u} [latent]" for u in latent] + [f"{a} -> {b}" for a, b in arrows]
    return "\n".join(lines) + "\n}"



def validation_estimate(observed, full, target: str, strata, sample: Mapping, seed: int = 0) -> float:
    """Double sampling: re-test `sample[stratum]` randomly chosen episodes whose `target` is missing,
    in each stratum (the true value comes from `full`, as a laboratory re-test would give it), and
    combine: P(target = 1) = sum_s [P(s, recorded) mean(recorded | s) + P(s, missing) mean(re-tested | s)].
    Strata with missing results and no re-test keep their worst case open: the function then
    returns NaN (use the bounds)."""
    rng = np.random.default_rng(seed)
    strata = list(strata)
    keys = observed[strata].astype(str).agg("|".join, axis=1) if strata else np.array([""] * len(observed))
    keys = np.asarray(keys)
    # the planner keys a stratum by its tuple of values ((0.0,), or ((),) with no strata)
    alloc = {}
    for k, v in dict(sample).items():
        k = k if isinstance(k, tuple) else (k,)
        alloc["" if not strata else "|".join(str(x) for x in k)] = alloc.get("" if not strata else "|".join(str(x) for x in k), 0) + int(v)
    total, n = 0.0, len(observed)
    recorded = observed[target].notna().to_numpy()
    for s in np.unique(keys):
        in_s = keys == s
        rec, miss = in_s & recorded, in_s & ~recorded
        if rec.any():
            total += rec.sum() / n * observed.loc[rec, target].mean()
        if miss.any():
            k = alloc.get(s, 0)
            if k <= 0:
                return float("nan")
            idx = rng.choice(np.flatnonzero(miss), size=min(k, miss.sum()), replace=False)
            total += miss.sum() / n * full[target].to_numpy()[idx].mean()
    return float(total)


# ---------------------------------------------------------------------- the workflow's tables


def equations_table(sc: Scenario):
    """The data-generating equations, one row per variable (logit scale)."""
    import pandas as pd

    rows = []
    for node in sc.nodes:
        b0, coef = sc.equations[node]
        rows.append({"variable": node, "meaning": LABELS.get(node, node) + (" (unobserved)" if node in sc.latent else ""),
                     "P(= 1) at baseline": round(float(_expit(b0)), 3),
                     "log-odds effects": ", ".join(f"{p} {c:+.1f}" for p, c in coef.items()) or "none"})
    return pd.DataFrame(rows)




WORKFLOW = ("Graphical verification", "Testability", "Statistical testing", "Recoverability", "Estimation", "Non-recoverability",
            "Partial identification", "Sensitivity analysis", "Measurement design")


def workflow_table(results: Mapping[str, str]):
    """The notebook's answers to the nine questions, in order."""
    import pandas as pd

    questions = {"Graphical verification": "Does the assumed graph imply the independence the method needs?",
                 "Testability": "Can that independence be examined with the observed data?",
                 "Statistical testing": "Do the observations contradict the testable restrictions?",
                 "Recoverability": "Is the target uniquely determined under the assumptions?",
                 "Estimation": "What is the numerical value?",
                 "Non-recoverability": "When the assumptions fail, can two models fit the data and disagree?",
                 "Partial identification": "What values remain possible without the assumptions?",
                 "Sensitivity analysis": "How much does the answer depend on untestable assumptions?",
                 "Measurement design": "What extra information would settle it?"}
    return pd.DataFrame([{"step": k, "question": questions[k], "this notebook's answer": results.get(k, "")} for k in WORKFLOW])


