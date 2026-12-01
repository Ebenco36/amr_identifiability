"""Partial identification: sharp bounds on P(Y = y) from incomplete discrete data (Manski 2005).

When a target is not recoverable, or the graph that recovers it is in doubt, the data still bound
it. The unknown is the full law q(v, pattern) of the variables and their missingness pattern; it
must reproduce the observed law, so for every recorded pattern cell the masses of its possible
completions add up to the cell's observed share. Each assumption below is a set of linear
constraints on q, so the sharp bounds are two linear programs (SciPy's HiGHS solver):

    WorstCase()                         nothing beyond the data (Manski's worst-case bounds)
    MonotoneSelection(direction, within)
                                        among records with Y missing, Y = y is no more common
                                        ("missing_lower") or no less common ("missing_higher")
                                        than among records with Y observed, within strata
    BoundedOdds(gamma, within)          the odds of Y = y differ between missing and observed
                                        records by a factor of at most gamma, within strata
                                        (gamma = 1 is missing at random given the strata)
    MissingAtRandom(within)             R_Y independent of Y given the strata (a point)
    Instrument(z, within)               Y independent of a fully observed Z given the strata
    Independence(a, b, given)           a independent of b given c, any of them incomplete: the
                                        constraints are bilinear, and the bounds come from spatial
                                        branch and bound over McCormick relaxations. The outer
                                        interval is certified; the inner one is attained by
                                        feasible full laws; their gap is reported

Strata (`within`) and instruments must be fully observed. Other variables may themselves be
incomplete; their completions are part of q. A conditional target P(Y = y | X = x) with X fully
observed is the same problem on the records with X = x. Infeasible constraints mean the
assumptions contradict the data, which is reported, not hidden.

    from amr_identifiability.bounds import bounds, WorstCase, MonotoneSelection
    b = bounds(df, "Yk", value=1, assumptions=[MonotoneSelection("missing_lower", within=["T"])])
    b.lower, b.upper, b.status
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np


# ---------------------------------------------------------------------- assumptions


@dataclass(frozen=True)
class WorstCase:
    def describe(self, target: str) -> str:
        return f"no assumption about the missing values of {target}"


@dataclass(frozen=True)
class MonotoneSelection:
    direction: str = "missing_lower"          # or "missing_higher"
    within: tuple[str, ...] = ()

    def __post_init__(self):
        if self.direction not in ("missing_lower", "missing_higher"):
            raise ValueError('direction must be "missing_lower" or "missing_higher"')
        object.__setattr__(self, "within", tuple(self.within))

    def describe(self, target: str) -> str:
        cmp = "no more" if self.direction == "missing_lower" else "no less"
        strata = f" within strata of {', '.join(self.within)}" if self.within else ""
        return f"the value is {cmp} common among records with {target} missing than among those with it recorded{strata}"


@dataclass(frozen=True)
class BoundedOdds:
    gamma: float = 2.0
    within: tuple[str, ...] = ()

    def __post_init__(self):
        if not self.gamma >= 1:
            raise ValueError("gamma must be at least 1")
        object.__setattr__(self, "within", tuple(self.within))

    def describe(self, target: str) -> str:
        strata = f" within strata of {', '.join(self.within)}" if self.within else ""
        return f"the odds of the value among records with {target} missing are within a factor {self.gamma:g} of those among recorded ones{strata}"


@dataclass(frozen=True)
class MissingAtRandom:
    within: tuple[str, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "within", tuple(self.within))

    def describe(self, target: str) -> str:
        return f"R_{target} independent of {target}" + (f" given {', '.join(self.within)}" if self.within else "")


@dataclass(frozen=True)
class Instrument:
    z: str
    within: tuple[str, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "within", tuple(self.within))

    def describe(self, target: str) -> str:
        return f"{target} independent of {self.z}" + (f" given {', '.join(self.within)}" if self.within else "")


@dataclass(frozen=True)
class Independence:
    """a independent of b given `given`, where any of them may be incomplete: bilinear constraints
    P(a, b, c) P(c) = P(a, c) P(b, c), solved by spatial branch and bound (outer bounds certified,
    inner bounds attained; see bounds())."""
    a: str
    b: str
    given: tuple[str, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "given", tuple(self.given))

    def describe(self, target: str) -> str:
        return f"{self.a} independent of {self.b}" + (f" given {', '.join(self.given)}" if self.given else "")


Assumption = WorstCase | MonotoneSelection | BoundedOdds | MissingAtRandom | Instrument | Independence


@dataclass
class Bounds:
    target: str
    value: object
    lower: float | None
    upper: float | None
    status: str                      # "PARTIALLY_IDENTIFIED", "IDENTIFIED" (a point) or "REFUTED"
    assumptions: list[str]
    n: int
    observed_share: float            # share of records with the target recorded
    intervals: dict[str, tuple[float, float]] = field(default_factory=dict)   # bootstrap, per end
    note: str = ""
    inner: tuple[float, float] | None = None   # bilinear assumptions: values attained by feasible full laws

    @property
    def width(self) -> float | None:
        return None if self.lower is None else self.upper - self.lower

    def __str__(self) -> str:
        if self.status == "REFUTED":
            return f"P({self.target} = {self.value}): the assumptions contradict the data ({self.note})"
        return f"P({self.target} = {self.value}) in [{self.lower:.4f}, {self.upper:.4f}] (width {self.width:.4f})"


# ---------------------------------------------------------------------- the linear programme


class _Problem:
    """Unknown completions of the incomplete records, as LP variables."""

    def __init__(self, data, variables: Sequence[str], weights=None):
        import pandas as pd

        self.variables = list(variables)
        frame = pd.DataFrame({v: data[v] for v in self.variables})
        w = np.ones(len(frame)) if weights is None else np.asarray(weights, dtype=float)
        self.n = float(w.sum())
        if self.n <= 0:
            raise ValueError("no records")
        self.levels = {v: sorted(frame[v].dropna().unique().tolist()) for v in self.variables}
        for v, lv in self.levels.items():
            if not lv:
                raise ValueError(f"{v} is never recorded, so its values are unknown")
        key = frame.astype(object).where(frame.notna(), None)
        cells: dict[tuple, float] = {}
        for row, wt in zip(map(tuple, key.itertuples(index=False, name=None)), w):
            cells[row] = cells.get(row, 0.0) + wt
        # fixed mass: complete cells; unknowns: one per completion of each incomplete cell
        self.fixed: list[tuple[tuple, float]] = []
        self.cells: list[tuple[tuple, float, list[int]]] = []   # (recorded pattern, share, columns)
        self.completions: list[tuple[tuple, tuple]] = []        # (full values, missing set)
        for row, wt in cells.items():
            share = wt / self.n
            miss = tuple(i for i, x in enumerate(row) if x is None)
            if not miss:
                self.fixed.append((row, share))
                continue
            cols = []
            for fill in itertools.product(*(self.levels[self.variables[i]] for i in miss)):
                full = list(row)
                for i, x in zip(miss, fill):
                    full[i] = x
                cols.append(len(self.completions))
                self.completions.append((tuple(full), miss))
            self.cells.append((row, share, cols))

    def index(self, v: str) -> int:
        return self.variables.index(v)

    def known(self, pred) -> float:
        """P(event) for an event the recorded values decide (every completion of a cell agrees)."""
        total = sum(share for row, share in self.fixed if pred(row, ()))
        for row, share, cols in self.cells:
            hits = {bool(pred(*self.completions[j])) for j in cols}
            if len(hits) > 1:
                raise ValueError("the event depends on missing values")
            total += share if hits.pop() else 0.0
        return total

    def mass(self, pred) -> tuple[np.ndarray, float]:
        """P(event) as (coefficients on the unknowns, constant); pred(values, missing set)."""
        coef = np.zeros(len(self.completions))
        for j, (full, miss) in enumerate(self.completions):
            if pred(full, miss):
                coef[j] = 1.0
        const = sum(share for row, share in self.fixed if pred(row, ()))
        return coef, const


def _strata(prob: _Problem, within: Sequence[str]):
    for v in within:
        if v not in prob.variables:
            raise ValueError(f"{v} is not among the variables")
    combos = itertools.product(*(prob.levels[v] for v in within)) if within else [()]
    idx = [prob.index(v) for v in within]
    for s in combos:
        yield s, (lambda full, s=s: all(full[i] == x for i, x in zip(idx, s)))


def _fully_observed(prob: _Problem, names: Sequence[str]) -> None:
    for v in names:
        i = prob.index(v)
        if any(i in miss for _, miss in prob.completions):
            raise ValueError(f"{v} has missing values; strata and instruments must be fully observed")


def _constraints(prob: _Problem, target: str, value, assumptions: Sequence[Assumption]):
    """Rows of A_ub x <= b_ub and A_eq x = b_eq for the assumptions."""
    ub, eq = [], []
    t = prob.index(target)
    is_missing = lambda miss: t in miss  # noqa: E731
    for a in assumptions:
        if isinstance(a, WorstCase):
            continue
        if isinstance(a, (MonotoneSelection, BoundedOdds, MissingAtRandom)):
            _fully_observed(prob, a.within)
            for _, in_s in _strata(prob, a.within):
                # the observed rate in the stratum is a constant; the missing records' mass is unknown
                obs_v = prob.known(lambda f, m, in_s=in_s: in_s(f) and not is_missing(m) and f[t] == value)
                obs_all = prob.known(lambda f, m, in_s=in_s: in_s(f) and not is_missing(m))
                c_v, k_v = prob.mass(lambda f, m, in_s=in_s: in_s(f) and is_missing(m) and f[t] == value)
                # the share of records in the stratum with the target missing is known from the data
                miss_total = sum(share for row, share, _ in prob.cells if row[t] is None and in_s(row))
                if miss_total <= 0:
                    continue
                if obs_all <= 0:
                    if isinstance(a, (BoundedOdds, MissingAtRandom)):
                        raise ValueError(f"a stratum of {', '.join(a.within)} has no record with {target} recorded, so "
                                         "missing records cannot be compared with recorded ones there")
                    continue
                p = obs_v / obs_all
                if isinstance(a, MonotoneSelection):
                    if a.direction == "missing_lower":
                        ub.append((c_v, p * miss_total - k_v))
                    else:
                        ub.append((-c_v, k_v - p * miss_total))
                elif isinstance(a, MissingAtRandom):
                    eq.append((c_v, p * miss_total - k_v))
                else:
                    if p in (0.0, 1.0):
                        lo = hi = p     # odds 0 or infinite stay so under any finite factor
                    else:
                        o = p / (1 - p)
                        lo, hi = (o / a.gamma) / (1 + o / a.gamma), (o * a.gamma) / (1 + o * a.gamma)
                    ub.append((c_v, hi * miss_total - k_v))
                    ub.append((-c_v, k_v - lo * miss_total))
        elif isinstance(a, Instrument):
            _fully_observed(prob, (a.z, *a.within))
            zi = prob.index(a.z)
            for _, in_s in _strata(prob, a.within):
                p_s = prob.known(lambda f, m, in_s=in_s: in_s(f))
                if p_s <= 0:
                    continue
                for y in prob.levels[target]:
                    c_ys, k_ys = prob.mass(lambda f, m, in_s=in_s, y=y: in_s(f) and f[t] == y)
                    for z in prob.levels[a.z][:-1]:   # the last level follows from the others
                        p_zs = prob.known(lambda f, m, in_s=in_s, z=z: in_s(f) and f[zi] == z)
                        c_yzs, k_yzs = prob.mass(lambda f, m, in_s=in_s, y=y, z=z: in_s(f) and f[t] == y and f[zi] == z)
                        # P(y, z, s) = P(z | s) P(y, s)
                        r = p_zs / p_s
                        eq.append((c_yzs - r * c_ys, r * k_ys - k_yzs))
        elif isinstance(a, Independence):
            continue   # bilinear: handled by _bilinear
        else:
            raise TypeError(f"unknown assumption {a!r}")
    return ub, eq


def _bilinear(prob: _Problem, assumptions) -> list[list[tuple[float, tuple, tuple]]]:
    """Each Independence as equations Σ sign · L1(q) · L2(q) = 0 over linear forms (coef, const)."""
    out = []
    for a in assumptions:
        if not isinstance(a, Independence):
            continue
        ia, ib = prob.index(a.a), prob.index(a.b)
        ic = [prob.index(v) for v in a.given]
        combos = itertools.product(*(prob.levels[v] for v in a.given)) if a.given else [()]
        for cv in combos:
            in_c = lambda f, cv=cv: all(f[i] == x for i, x in zip(ic, cv))  # noqa: E731
            L_c = prob.mass(lambda f, m: in_c(f))
            # the last level of a and of b follows from the others
            for x in prob.levels[a.a][:-1]:
                for y in prob.levels[a.b][:-1]:
                    L_abc = prob.mass(lambda f, m, x=x, y=y: in_c(f) and f[ia] == x and f[ib] == y)
                    L_ac = prob.mass(lambda f, m, x=x: in_c(f) and f[ia] == x)
                    L_bc = prob.mass(lambda f, m, y=y: in_c(f) and f[ib] == y)
                    out.append([(1.0, L_abc, L_c), (-1.0, L_ac, L_bc)])
    return out


def _branch_and_bound(prob: _Problem, c: np.ndarray, k: float, base: dict, bil, sense: int,
                      max_nodes: int = 400, tol: float = 1e-6):
    """min (sense = 1) or max (sense = -1) of c q + k under linear constraints `base` and bilinear
    equations `bil`. Returns (outer, inner, nodes): outer is a certified bound (no feasible point
    is better), inner the best feasible value found. McCormick relaxation in auxiliary variables
    w = L1 L2, with branching on the boxes of the linear forms L."""
    import heapq

    from scipy.optimize import linprog, minimize

    nq = len(prob.completions)
    forms, index = [], {}

    def fid(L):
        key = (tuple(np.round(L[0], 15)), round(L[1], 15))
        if key not in index:
            index[key] = len(forms)
            forms.append(L)
        return index[key]

    terms = []           # (sign, form1, form2) per equation
    for eq in bil:
        terms.append([(sg, fid(L1), fid(L2)) for sg, L1, L2 in eq])
    prods = sorted({(f1, f2) for eq in terms for _, f1, f2 in eq})
    pidx = {p: i for i, p in enumerate(prods)}
    nw = len(prods)
    A_eq0 = base["A_eq"] if base["A_eq"] is not None else np.zeros((0, nq))
    b_eq0 = base["b_eq"] if base["b_eq"] is not None else np.zeros(0)
    A_ub0 = base["A_ub"] if base["A_ub"] is not None else np.zeros((0, nq))
    b_ub0 = base["b_ub"] if base["b_ub"] is not None else np.zeros(0)

    def form_range(f, box):
        coef, const = forms[f]
        lo = linprog(coef, A_ub=_ub_with_box(box), b_ub=_bub_with_box(box), A_eq=A_eq0 if len(A_eq0) else None,
                     b_eq=b_eq0 if len(b_eq0) else None, bounds=(0, None), method="highs")
        hi = linprog(-coef, A_ub=_ub_with_box(box), b_ub=_bub_with_box(box), A_eq=A_eq0 if len(A_eq0) else None,
                     b_eq=b_eq0 if len(b_eq0) else None, bounds=(0, None), method="highs")
        if lo.status != 0 or hi.status != 0:
            return None
        return (lo.fun + const, -hi.fun + const)

    def _ub_with_box(box):
        rows = [A_ub0]
        for f, (lo, hi) in box.items():
            coef = forms[f][0]
            rows.append(np.vstack([coef, -coef]))
        return np.vstack(rows) if sum(len(r) for r in rows) else None

    def _bub_with_box(box):
        vals = [b_ub0]
        for f, (lo, hi) in box.items():
            const = forms[f][1]
            vals.append(np.array([hi - const, const - lo]))
        return np.concatenate(vals) if sum(len(v) for v in vals) else None

    def relax(box):
        """The McCormick LP over z = (q, w); returns (value, q, w) or None if infeasible."""
        n = nq + nw
        A_ub, b_ub = [], []
        for row, rhs in zip(A_ub0, b_ub0):
            A_ub.append(np.concatenate([row, np.zeros(nw)]))
            b_ub.append(rhs)
        for f, (lo, hi) in box.items():
            coef, const = forms[f]
            A_ub.append(np.concatenate([coef, np.zeros(nw)]))
            b_ub.append(hi - const)
            A_ub.append(np.concatenate([-coef, np.zeros(nw)]))
            b_ub.append(const - lo)
        for (f1, f2), j in pidx.items():
            (c1, k1), (c2, k2) = forms[f1], forms[f2]
            l1, u1 = box[f1]
            l2, u2 = box[f2]
            e = np.zeros(nw)
            e[j] = 1.0
            # w >= l1 L2 + l2 L1 - l1 l2 ;  w >= u1 L2 + u2 L1 - u1 u2
            for a1, a2 in ((l1, l2), (u1, u2)):
                A_ub.append(np.concatenate([a1 * c2 + a2 * c1, -e]))
                b_ub.append(a1 * a2 - a1 * k2 - a2 * k1)
            # w <= u1 L2 + l2 L1 - u1 l2 ;  w <= l1 L2 + u2 L1 - l1 u2
            for a1, a2 in ((u1, l2), (l1, u2)):
                A_ub.append(np.concatenate([-(a1 * c2 + a2 * c1), e]))
                b_ub.append(a1 * k2 + a2 * k1 - a1 * a2)
        A_eq = [np.concatenate([row, np.zeros(nw)]) for row in A_eq0]
        b_eq = list(b_eq0)
        for eq in terms:
            row = np.zeros(n)
            for sg, f1, f2 in eq:
                row[nq + pidx[(f1, f2)]] += sg
            A_eq.append(row)
            b_eq.append(0.0)
        obj = np.concatenate([sense * c, np.zeros(nw)])
        r = linprog(obj, A_ub=np.array(A_ub) if A_ub else None, b_ub=np.array(b_ub) if b_ub else None,
                    A_eq=np.array(A_eq) if A_eq else None, b_eq=np.array(b_eq) if b_eq else None,
                    bounds=(0, None), method="highs")
        if r.status != 0:
            return None
        return r.fun, r.x[:nq], r.x[nq:]

    def residuals(q):
        vals = [f[0] @ q + f[1] for f in forms]
        return np.array([sum(sg * vals[f1] * vals[f2] for sg, f1, f2 in eq) for eq in terms])

    def polish(q0):
        """A feasible point near q0, or None: SLSQP (which also improves the objective) when there are
        fewer equality constraints than variables, otherwise a bounded least-squares projection onto
        the constraints. SLSQP needs fewer equality constraints than variables, and SciPy 1.16.0's C
        port writes out of bounds otherwise (witness.py). Either way the outer bound stays certified."""
        def feasible(q):
            return (np.max(np.abs(residuals(q))) < 1e-9 and (not len(A_eq0) or np.max(np.abs(A_eq0 @ q - b_eq0)) < 1e-9)
                    and (not len(A_ub0) or np.max(A_ub0 @ q - b_ub0) < 1e-9))

        if len(terms) + len(A_eq0) >= nq:
            from scipy.optimize import least_squares

            def viol(q):
                parts = [residuals(q)]
                if len(A_eq0):
                    parts.append(A_eq0 @ q - b_eq0)
                if len(A_ub0):
                    parts.append(np.maximum(A_ub0 @ q - b_ub0, 0.0))
                return np.concatenate(parts)

            r = least_squares(viol, np.maximum(q0, 0), bounds=(0, np.inf), xtol=1e-15, ftol=1e-15, gtol=1e-15, max_nfev=2000)
            q = np.maximum(r.x, 0)
            return q if feasible(q) else None
        cons = [{"type": "eq", "fun": lambda q: residuals(q)}]
        if len(A_eq0):
            cons.append({"type": "eq", "fun": lambda q: A_eq0 @ q - b_eq0})
        if len(A_ub0):
            cons.append({"type": "ineq", "fun": lambda q: b_ub0 - A_ub0 @ q})
        r = minimize(lambda q: sense * (c @ q), q0, method="SLSQP", bounds=[(0, None)] * nq, constraints=cons,
                     options={"maxiter": 300, "ftol": 1e-12})
        q = np.maximum(r.x, 0)
        return q if feasible(q) else None

    root = {}
    for f in range(len(forms)):
        rg = form_range(f, {})
        if rg is None:
            return None, None, 0
        root[f] = rg
    best, best_q = np.inf, None
    first = relax(root)
    if first is None:
        return None, None, 1
    heap = [(first[0], 0, root, first)]
    counter, nodes = 1, 0
    outer = first[0]
    while heap and nodes < max_nodes:
        lb, _, box, (val, q, w) = heapq.heappop(heap)
        outer = lb
        if lb >= best - tol:
            outer = min(lb, best)
            break
        nodes += 1
        res = residuals(q)
        if np.max(np.abs(res)) < 1e-10:
            if val < best:
                best, best_q = val, q
            continue
        qp = polish(q)
        if qp is not None and sense * (c @ qp) < best:
            best, best_q = sense * (c @ qp), qp
        # branch on the form of the product with the largest gap |w - L1 L2|
        vals = [f[0] @ q + f[1] for f in forms]
        gap, pick = -1.0, None
        for (f1, f2), j in pidx.items():
            g = abs(w[j] - vals[f1] * vals[f2])
            if g > gap:
                gap, pick = g, (f1, f2)
        f = max(pick, key=lambda x: box[x][1] - box[x][0])
        lo, hi = box[f]
        if hi - lo < 1e-12:
            continue
        cut = min(max(vals[f], lo + 0.1 * (hi - lo)), hi - 0.1 * (hi - lo))
        for part in ((lo, cut), (cut, hi)):
            child = dict(box)
            child[f] = part
            r = relax(child)
            if r is not None and r[0] < best - tol:
                heapq.heappush(heap, (r[0], counter, child, r))
                counter += 1
    else:
        if not heap:
            outer = best
    if heap and nodes >= max_nodes:
        outer = min(min(h[0] for h in heap), best)
    inner = best if np.isfinite(best) else None
    to_value = lambda v: None if v is None else sense * v + k  # noqa: E731
    return to_value(outer), to_value(inner), nodes


def _solve(prob: _Problem, target: str, value, assumptions: Sequence[Assumption]):
    from scipy.optimize import linprog

    t = prob.index(target)
    c, k = prob.mass(lambda f, m: f[t] == value)
    ub, eq = _constraints(prob, target, value, assumptions)
    # each incomplete cell's completions add up to its observed share
    A_eq = [np.bincount(cols, minlength=len(prob.completions)).astype(float) for _, _, cols in prob.cells]
    b_eq = [share for _, share, _ in prob.cells]
    A_eq += [row for row, _ in eq]
    b_eq += [rhs for _, rhs in eq]
    kw = dict(A_eq=np.array(A_eq) if A_eq else None, b_eq=np.array(b_eq) if b_eq else None,
              A_ub=np.array([r for r, _ in ub]) if ub else None, b_ub=np.array([b for _, b in ub]) if ub else None,
              bounds=(0, None), method="highs")
    if not len(prob.completions):
        return k, k, None
    bil = _bilinear(prob, assumptions)
    if bil:
        base = {"A_eq": kw["A_eq"], "b_eq": kw["b_eq"], "A_ub": kw["A_ub"], "b_ub": kw["b_ub"]}
        lo_out, lo_in, n1 = _branch_and_bound(prob, c, k, base, bil, sense=1)
        hi_out, hi_in, n2 = _branch_and_bound(prob, c, k, base, bil, sense=-1)
        if lo_out is None or hi_out is None:
            # the relaxation itself is infeasible: no full law satisfies the data and the assumptions
            return None, None, "the constraints have no solution"
        # outer bounds are certified even when the search found no feasible point; the inner bounds
        # (values attained by feasible full laws) are then unknown, so sharpness is not verified
        _solve.last = {"inner": (lo_in, hi_in) if lo_in is not None and hi_in is not None else None, "nodes": n1 + n2}
        return float(lo_out), float(hi_out), None
    lo = linprog(c, **kw)
    hi = linprog(-c, **kw)
    if lo.status == 2 or hi.status == 2:
        return None, None, "the constraints have no solution"
    if lo.status != 0 or hi.status != 0:
        return None, None, f"the solver stopped: {lo.message} / {hi.message}"
    _solve.last = None
    return float(lo.fun + k), float(-hi.fun + k), None


def bounds(data, target: str, value=1, given: Mapping[str, object] | None = None,
           assumptions: Sequence[Assumption] = (WorstCase(),), variables: Sequence[str] | None = None,
           weights=None, bootstrap: int = 0, cluster=None, level: float = 0.95, seed: int = 0) -> Bounds:
    """Sharp bounds on P(target = value | given) under the assumptions.

    `data` is a pandas DataFrame with one column per variable and NaN where a value is missing.
    `given` fixes fully observed variables (the records are restricted to them). `variables`
    adds variables to the problem beyond those the assumptions name. With `bootstrap` > 0 each end
    gets a percentile interval from Poisson bootstrap replicates (of `cluster` ids when given).
    """
    import pandas as pd

    assumptions = list(assumptions) or [WorstCase()]
    frame = data if isinstance(data, pd.DataFrame) else pd.DataFrame(data)
    w = None if weights is None else np.asarray(weights, dtype=float)
    if given:
        keep = np.ones(len(frame), dtype=bool)
        for v, x in given.items():
            col = frame[v]
            if col.isna().any():
                raise ValueError(f"{v} has missing values; condition only on fully observed variables")
            keep &= (col == x).to_numpy()
        frame = frame[keep]
        w = None if w is None else w[keep]
        if cluster is not None:
            cluster = np.asarray(cluster)[keep]
    needed = [target]
    for a in assumptions:
        needed += list(getattr(a, "within", ())) + ([a.z] if isinstance(a, Instrument) else [])
        if isinstance(a, Independence):
            needed += [a.a, a.b, *a.given]
    needed += list(variables or [])
    needed = list(dict.fromkeys(needed))
    if target not in frame:
        raise KeyError(f"no column {target}")
    texts = [a.describe(target) for a in assumptions]

    def run(weights_):
        prob = _Problem(frame, needed, weights_)
        return prob, _solve(prob, target, value, assumptions)

    prob, (lo, hi, err) = run(w)
    observed = 1 - float(np.average(frame[target].isna(), weights=w)) if len(frame) else 0.0
    if err:
        return Bounds(target, value, None, None, "REFUTED", texts, len(frame), observed, note=err)
    if value not in prob.levels[target]:
        raise ValueError(f"{target} is never recorded as {value!r}; its recorded values are {prob.levels[target]}")
    status = "IDENTIFIED" if hi - lo < 1e-12 else "PARTIALLY_IDENTIFIED"
    out = Bounds(target, value, lo, hi, status, texts, len(frame), observed)
    last = getattr(_solve, "last", None)
    if last and last["inner"] is not None:
        il, ih = last["inner"]
        out.inner = (il, ih)
        out.note = (f"bilinear constraints: [{lo:.6f}, {hi:.6f}] is certified (no full law consistent with the data and "
                    f"assumptions lies outside it); [{il:.6f}, {ih:.6f}] is attained by feasible full laws; "
                    f"{last['nodes']} branch-and-bound nodes")
    elif last:
        out.note = (f"bilinear constraints: [{lo:.6f}, {hi:.6f}] is certified (no full law consistent with the data and "
                    f"assumptions lies outside it), but no feasible full law was found within {last['nodes']} "
                    "branch-and-bound nodes, so whether the bounds are sharp is not verified")
    if bootstrap:
        from amr_identifiability.prevalence import poisson_replicates

        groups = np.asarray(cluster) if cluster is not None else np.arange(len(frame))
        base = np.ones(len(frame)) if w is None else w
        ends = {"lower": [], "upper": []}
        for rep in poisson_replicates(groups, bootstrap, seed):
            try:
                _, (l2, h2, e2) = run(base * rep)
            except ValueError:
                l2 = h2 = None
                e2 = "empty"
            ends["lower"].append(np.nan if e2 else l2)
            ends["upper"].append(np.nan if e2 else h2)
        a = (1 - level) / 2
        for k, v in ends.items():
            v = np.asarray(v, dtype=float)
            v = v[np.isfinite(v)]
            if len(v):
                out.intervals[k] = (float(np.quantile(v, a)), float(np.quantile(v, 1 - a)))
        # the outer interval covers the identified set (Imbens & Manski 2004 is narrower)
        if out.intervals:
            out.note = "bootstrap: percentile intervals for each end; [lower's low, upper's high] covers the identified set"
    return out


def worst_case_closed_form(data, target: str, value=1) -> tuple[float, float]:
    """Manski's worst-case bounds in closed form: [P(Y = y, recorded), that + P(missing)]."""
    y = data[target]
    n = len(y)
    rec = float(((y == value) & y.notna()).sum()) / n
    return rec, rec + float(y.isna().sum()) / n


# ---------------------------------------------------------------------- Manski: means and quantiles of a numeric outcome


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """The smallest value v with weighted F(v) >= q (the left-continuous inverse of the CDF)."""
    order = np.argsort(values, kind="stable")
    v, w = values[order], weights[order]
    cdf = np.cumsum(w) / w.sum()
    i = int(np.searchsorted(cdf, q - 1e-12, side="left"))
    return float(v[min(i, len(v) - 1)])


def mean_bounds(data, target: str, support: tuple[float, float], weights=None) -> tuple[float, float]:
    """Manski's worst-case bounds on E[Y] for a numeric Y with missing values (NaN), when Y is known
    to lie in [support[0], support[1]]:

        [(1 - p) E[Y | recorded] + p * low,  (1 - p) E[Y | recorded] + p * high],  p = P(missing).

    Without a bounded support the mean is not bounded at all (Manski 2005, Section 2.1): one
    missing value could be arbitrarily large.
    """
    y = np.asarray(data[target], dtype=float)
    w = np.ones(len(y)) if weights is None else np.asarray(weights, dtype=float)
    lo, hi = float(support[0]), float(support[1])
    rec = np.isfinite(y)
    if np.any((y[rec] < lo) | (y[rec] > hi)):
        raise ValueError(f"recorded values of {target} fall outside the stated support {support}")
    p = float(w[~rec].sum() / w.sum())
    m = float((w[rec] * y[rec]).sum() / w[rec].sum()) if rec.any() else 0.0
    return (1 - p) * m + p * lo, (1 - p) * m + p * hi


def quantile_bounds(data, target: str, q: float, support: tuple[float, float] | None = None, weights=None) -> tuple[float, float]:
    """Manski's worst-case bounds on the q-quantile of a numeric Y with missing values (NaN).

    With p = P(missing) and F_1 the distribution of the recorded values:
        lower = F_1^{-1}((q - p) / (1 - p))  if q > p,      else the lower end of the support
        upper = F_1^{-1}(q / (1 - p))        if q < 1 - p,  else the upper end of the support
    (Manski 2005, Section 2.2; Manski 1994). Unlike the mean, an interior quantile is bounded
    without any support assumption as long as p < min(q, 1 - q); `support` (default: -inf, inf)
    fills the ends otherwise.
    """
    if not 0 < q < 1:
        raise ValueError("q must be strictly between 0 and 1")
    y = np.asarray(data[target], dtype=float)
    w = np.ones(len(y)) if weights is None else np.asarray(weights, dtype=float)
    lo_s, hi_s = (-np.inf, np.inf) if support is None else (float(support[0]), float(support[1]))
    rec = np.isfinite(y)
    p = float(w[~rec].sum() / w.sum())
    yr, wr = y[rec], w[rec]
    # at q = 1 - p exactly, the recorded values alone reach q: the upper bound is the largest of them
    lower = _weighted_quantile(yr, wr, (q - p) / (1 - p)) if q > p + 1e-12 else lo_s
    upper = _weighted_quantile(yr, wr, min(q / (1 - p), 1.0)) if q <= 1 - p + 1e-12 else hi_s
    return lower, upper
