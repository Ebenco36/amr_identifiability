"""Tests and count tables: everything the data check needs, computed from counts.

Every variable in the analysis is categorical, so each test needs only the counts of
(stratum of the conditioning variables, X, Y), and each estimator only the counts of the
combinations of the columns it reads. Millions of rows become a few thousand cells, and sites
can share counts instead of records.

    cells, n = count_cells(frame, columns)              # distinct combinations and their counts
    T = stratified_table(cells, n, spec)                 # strata x levels of X x levels of Y
    result = counts_test(T, permutations=999, rng=rng)  # DAGitty's test, from the counts

`counts_test` gives the statistic, degrees of freedom, p-value and RMSEA of
dagitty::ciTest(type = "cis.chisq") (checked against R in the tests), and a permutation
p-value from random tables with the observed margins, which is what permuting X within each
stratum gives.
"""

from __future__ import annotations

import math

import numpy as np

MISSING = -1


def count_cells(frame, columns, weights=None):
    """The distinct combinations of `columns` (NaN kept as missing) and their counts.

    Returns (cells, counts): a DataFrame of the combinations with NaN where a value is missing,
    and a float array of counts (the sum of `weights` when given).
    """
    import pandas as pd

    cols = list(columns)
    codes = frame[cols].astype(float).fillna(MISSING)
    w = np.ones(len(frame)) if weights is None else np.asarray(weights, dtype=float)
    keys = pd.MultiIndex.from_frame(codes)
    idx, uniq = pd.factorize(keys)
    counts = np.bincount(idx, weights=w, minlength=len(uniq))
    cells = pd.DataFrame(list(uniq), columns=cols).replace(MISSING, np.nan)
    return cells, counts


def cell_index(frame, columns):
    """For each row, the index of its combination of `columns`, and the combinations."""
    import pandas as pd

    codes = frame[list(columns)].astype(float).fillna(MISSING)
    idx, uniq = pd.factorize(pd.MultiIndex.from_frame(codes))
    return idx, pd.DataFrame(list(uniq), columns=list(columns)).replace(MISSING, np.nan)


def stratified_table(cells, counts, spec: dict, extra_strata=None) -> np.ndarray:
    """Counts as an array (strata, levels of X, levels of Y) for one test.

    `spec` is dagitty_bridge.test_spec output: x, y, z columns, and `where` indicators fixed at 0.
    Cells with a missing tested value, or a fixed indicator not 0, are left out. `extra_strata`
    (one label per cell, such as the site) is added to the conditioning set.
    """
    keep = np.asarray(counts) > 0
    for c in spec["where"]:
        keep &= cells[c].to_numpy() == 0
    for c in spec["x"] + spec["y"] + spec["z"]:
        keep &= ~np.isnan(cells[c].to_numpy(dtype=float))
    sub = cells[keep]
    w = np.asarray(counts)[keep]
    x = sub[spec["x"][0]].to_numpy(dtype=int)
    y = sub[spec["y"][0]].to_numpy(dtype=int)
    zcols = [sub[c].to_numpy(dtype=int) for c in spec["z"]]
    if extra_strata is not None:
        zcols.append(np.unique(np.asarray(extra_strata)[keep], return_inverse=True)[1])
    if zcols:
        s = np.unique(np.column_stack(zcols), axis=0, return_inverse=True)[1].ravel()
    else:
        s = np.zeros(len(sub), dtype=int)
    kx = int(x.max()) + 1 if len(x) else 1
    ky = int(y.max()) + 1 if len(y) else 1
    ks = int(s.max()) + 1 if len(s) else 1
    T = np.zeros((ks, kx, ky))
    np.add.at(T, (s, x, y), w)
    return T


def _per_stratum(T: np.ndarray):
    rows, cols = T.sum(2), T.sum(1)
    n = rows.sum(1)
    valid = ((rows > 0).sum(1) >= 2) & ((cols > 0).sum(1) >= 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        E = rows[:, :, None] * cols[:, None, :] / n[:, None, None]
        terms = np.where(E > 0, (T - E) ** 2 / np.where(E > 0, E, 1), 0.0)
    stat = terms.sum((1, 2))
    df = ((rows > 0).sum(1) - 1) * ((cols > 0).sum(1) - 1)
    return stat, df, n, valid


def chi2_sf(x: float, df: float) -> float:
    """P(chi-square with df degrees of freedom > x)."""
    if df <= 0 or x <= 0:
        return 1.0
    try:
        from scipy.stats import chi2

        return float(chi2.sf(x, df))
    except ImportError:  # regularised upper incomplete gamma, as in the page
        a, z = df / 2, x / 2
        if z < a + 1:
            term = total = 1 / a
            for k in range(1, 10000):
                term *= z / (a + k)
                total += term
                if abs(term) < abs(total) * 1e-15:
                    break
            return max(0.0, 1 - total * math.exp(-z + a * math.log(z) - math.lgamma(a)))
        b, c, d = z + 1 - a, 1e300, 1 / (z + 1 - a)
        h = d
        for i in range(1, 10000):
            an = -i * (i - a)
            b += 2
            d = an * d + b
            d = 1 / (d if abs(d) > 1e-300 else 1e-300)
            c = b + an / c
            c = c if abs(c) > 1e-300 else 1e-300
            h *= d * c
            if abs(d * c - 1) < 1e-15:
                break
        return math.exp(-z + a * math.log(z) - math.lgamma(a)) * h


def counts_test(T: np.ndarray, permutations: int = 999, rng: np.random.Generator | None = None,
                max_permutations: int = 99_999) -> dict:
    """DAGitty's stratified chi-square test from a (strata, x, y) count array.

    Statistic and degrees of freedom: sums over strata with at least two non-empty rows and
    columns, empty rows and columns dropped (dagitty:::.chisq.test). RMSEA: the mean of the
    per-stratum RMSEA, unweighted, as dagitty computes it. The permutation p-value draws tables
    with each stratum's margins fixed; while fewer than 10 reach the observed statistic, ten
    times as many are drawn (up to max_permutations).
    """
    from amr_identifiability.dagitty_bridge import _random_tables

    T = np.asarray(T, dtype=float)
    n_total = float(T.sum())
    stat, df, n, valid = _per_stratum(T)
    x2, dof = float(stat[valid].sum()), int(df[valid].sum())
    out = {"n": n_total, "x2": x2, "df": dof, "strata": int((T.sum((1, 2)) > 0).sum())}
    if not dof:
        return {**out, "p": 1.0, "rmsea": 0.0, "note": "no stratum has both variables varying (df = 0), so nothing can be tested"}
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(stat > 0, np.sqrt(np.maximum(stat / np.maximum(df, 1) - 1, 0) / np.maximum(n - 1, 1)), 0.0)
    out["rmsea"] = float(r[valid].mean())
    out["p"] = chi2_sf(x2, dof)
    out["sparse"] = bool(n_total < 5 * dof)
    if permutations and rng is not None:
        if not np.allclose(T, np.round(T)):
            raise ValueError("permutation p-values need whole counts")
        R = T[valid].sum(2).astype(np.int64)
        C = T[valid].sum(1).astype(np.int64)
        nn = R.sum(1)
        E = R[:, :, None] * C[:, None, :] / nn[:, None, None]
        pos = E > 0
        inv = np.where(pos, 1 / np.where(pos, E, 1), 0.0)
        kx, ky = T.shape[1], T.shape[2]
        batch = int(max(1, min(2000, 4_000_000 // max(1, len(R) * kx * ky))))
        hits, done, target = 0, 0, permutations
        while True:
            while done < target:
                m = min(batch, target - done)
                t = _random_tables(R, C, m, rng)
                s = (((t - E[:, None]) ** 2) * inv[:, None]).sum(axis=(0, 2, 3))
                hits += int((s >= x2 - 1e-9 * max(1.0, x2)).sum())
                done += m
            if hits >= 10 or target >= max_permutations:
                break
            target = min(max_permutations, 10 * (target + 1) - 1)
        out["pPerm"] = (1 + hits) / (1 + done)
        out["permutations"] = done
    return out


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, running, m = [0.0] * len(ps), 0.0, len(ps)
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * ps[i]))
        adj[i] = running
    return adj


def adjust(results: list, alpha: float = 0.05) -> list:
    """Holm's correction over the informative results (permutation p when present), in place."""
    informative = [r for r in results if r and r.get("df")]
    for r in informative:
        r["pUsed"] = r.get("pPerm", r["p"])
    for r, p in zip(informative, holm([r["pUsed"] for r in informative])):
        r["pHolm"] = p
        r["rejected"] = p < alpha
    return results
