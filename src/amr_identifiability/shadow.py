"""Shadow variables: generic identification under self-masking for discrete data.

When Y -> R_Y the target P(Y) is not recoverable in Mohan & Pearl's sense (Theorem 3): some
distribution compatible with the graph has the same observed law and a different P(Y). The
proof needs such a distribution, and with a shadow variable it exists only on a set of measure
zero. A shadow variable Z is recorded for everyone, associated with Y, and independent of R_Y
given Y and the other causes C of R_Y (d'Haultfoeuille 2010; Miao & Tchetgen Tchetgen 2016;
Miao, Liu, Tchetgen Tchetgen & Geng 2024). Within a stratum c of C, write b_y = P(R_Y = 1 | y, c)
/ P(R_Y = 0 | y, c), the odds of missingness at Y = y. Then for every value z

    P(Z = z, C = c, R_Y = 1) = sum_y P(Z = z, Y = y, C = c, R_Y = 0) b_y

that is s = Q b, with Q the recorded table (|Z| rows, |Y| columns). When Q has full column
rank (Z and Y associated among recorded records, which the data can check), b is unique, and

    P(Y = y) = sum_{c, z} Q[z, y] (1 + b_y(c)).

Fitted by maximum likelihood (EM). With more shadow levels than target levels the model is
overidentified, and its likelihood-ratio statistic G2 against the saturated model tests the
shadow assumption (an observable implication; weights make it a pseudo-likelihood test). The exclusion Z independent of R_Y
given Y and C is not testable in the just-identified case.

The verdict is generic identification: it holds for every distribution in the model except
those where Q is rank-deficient, which the rank diagnostic reports. It is not recoverability in
Mohan & Pearl's sense, so identify() keeps NON_IDENTIFIED and adds the shadow route beside it.
"""

from __future__ import annotations

import itertools

import numpy as np

from amr_identifiability.mgraph import R_PREFIX


def find_shadow(g, target: str, measured, max_c: int = 3) -> dict | None:
    """Shadow variables for P(target) in the m-graph g, or None.

    Needs every parent of R_target to be the target or a fully observed variable (C), and at
    least one fully observed Z outside C with R_target independent of Z given (target, C) that the
    graph does not make independent of the target given C."""
    if target not in g.partially_observed:
        return None
    r = R_PREFIX + target
    vo = sorted(g.fully_observed & set(measured))
    pa = g.parents(r)
    if any(p != target and p not in vo for p in pa):
        return None
    base = [p for p in pa if p != target]
    others = [v for v in vo if v not in base]
    # the smallest C containing R_target's observed parents that leaves a shadow variable
    for k in range(0, min(max_c, len(others)) + 1):
        for extra in itertools.combinations(others, k):
            C = sorted(set(base) | set(extra))
            cand = [z for z in vo if z not in C and g.is_d_separated({r}, {z}, {target} | set(C))
                    and not g.is_d_separated({z}, {target}, set(C))]
            Z = []
            for z in cand:
                if g.is_d_separated({r}, set(Z) | {z}, {target} | set(C)):
                    Z.append(z)
            if Z:
                return {"target": target, "shadow": Z, "within": C,
                        "text": (f"{', '.join(Z)} {'is a shadow variable' if len(Z) == 1 else 'are shadow variables'}: "
                                 f"recorded for everyone, associated with {target}, and independent of {r} given "
                                 f"{', '.join([target] + C)}. P({target}) is then identified for discrete data whenever "
                                 f"the recorded table of ({', '.join(Z)}) by {target} has full column rank"
                                 + (f" within each stratum of {', '.join(C)}" if C else "")
                                 + " (d'Haultfoeuille 2010; Miao & Tchetgen Tchetgen 2016): estimate(method=\"shadow\")."),
                        "source": "shadow variable (d'Haultfoeuille 2010; Miao & Tchetgen Tchetgen 2016)"}
    return None


def _joint_codes(df, cols):
    if not cols:
        return np.zeros(len(df), dtype=int), 1
    codes = np.zeros(len(df), dtype=int)
    size = 1
    for c in cols:
        lv = sorted(df[c].dropna().unique().tolist())
        x = df[c].map({v: i for i, v in enumerate(lv)}).to_numpy()
        codes = codes * len(lv) + x
        size *= len(lv)
    return codes, size


def _fit(y, z, c, nz, nc, ny, w, iterations: int = 20000, tol: float = 1e-11):
    """Maximum likelihood by EM, stratum by stratum. Cells: (z, y, recorded) with probability
    p(z, y) a_y and (z, missing) with probability sum_y p(z, y) (1 - a_y), a_y = P(R_Y = 0 | y, c).
    Returns (distribution over y codes, per-stratum missingness odds b_y, smallest singular value
    of the recorded P(Z | Y), G2 against the saturated model, its degrees of freedom)."""
    from scipy.optimize import nnls

    N = w.sum()
    rec = ~np.isnan(y)
    yc = np.where(rec, y, -1).astype(int)
    p = np.zeros(ny)
    odds, smin, g2, df = {}, np.inf, 0.0, 0
    for k in range(nc):
        ink = c == k
        if not ink.any():
            continue
        n = np.zeros((nz, ny))
        m = np.zeros(nz)
        np.add.at(n, (z[ink & rec], yc[ink & rec]), w[ink & rec])
        np.add.at(m, z[ink & ~rec], w[ink & ~rec])
        keep = n.sum(axis=1) + m > 0
        n, m = n[keep], m[keep]
        if (n.sum(axis=0) <= 0).any():
            raise ZeroDivisionError(f"a value of the target is never recorded in stratum {k}")
        Qn = n / n.sum(axis=0, keepdims=True)
        sv = np.linalg.svd(Qn, compute_uv=False)
        smin = min(smin, float(sv[-1]) if len(sv) >= ny else 0.0)
        tot = n.sum() + m.sum()
        # start from the moment solution m = n b (exact when just identified), then EM: allocate
        # each z's missing records over y in proportion to p(z, y) (1 - a_y)
        b0, _ = nnls(n, m)
        alloc = n * b0[None, :]
        rs = alloc.sum(axis=1, keepdims=True)
        alloc = np.where(rs > 0, alloc * (m[:, None] / np.maximum(rs, 1e-300)),
                         m[:, None] * n / np.maximum(n.sum(axis=1, keepdims=True), 1e-300))
        a_prev = None
        for _ in range(iterations):
            pz = (n + alloc) / tot
            a = n.sum(axis=0) / np.maximum((n + alloc).sum(axis=0), 1e-300)
            miss = pz * (1 - a)[None, :]
            ms = miss.sum(axis=1, keepdims=True)
            alloc = np.where(ms > 0, m[:, None] * miss / np.maximum(ms, 1e-300), 0.0)
            if a_prev is not None and np.max(np.abs(a - a_prev)) < tol:
                break
            a_prev = a
        pz = (n + alloc) / tot
        ms = (pz * (1 - a)[None, :]).sum(axis=1)
        ll = float(np.sum(n[n > 0] * np.log((pz * a[None, :])[n > 0])) + np.sum(m[m > 0] * np.log(ms[m > 0])))
        sat = float(np.sum(n[n > 0] * np.log(n[n > 0] / tot)) + np.sum(m[m > 0] * np.log(m[m > 0] / tot)))
        g2 += 2 * max(sat - ll, 0.0)
        df += max(len(m) - ny, 0)
        odds[k] = (1 - a) / np.maximum(a, 1e-300)
        p += pz.sum(axis=0) * tot / N
    return p / p.sum(), odds, smin, g2, df


def shadow_distribution(data, target: str, shadow, within=(), weights=None, bootstrap: int = 0, seed: int = 0,
                        level: float = 0.95, cluster=None) -> dict:
    """P(target = y) for each recorded y under the shadow-variable assumption, with the rank
    diagnostic and (with `bootstrap`) percentile intervals."""
    from amr_identifiability.prevalence import poisson_replicates

    df = data
    levels = sorted(df[target].dropna().unique().tolist())
    y = df[target].map({v: i for i, v in enumerate(levels)}).to_numpy(dtype=float)
    z, nz = _joint_codes(df, list(shadow))
    c, nc = _joint_codes(df, list(within))
    if nz < len(levels):
        raise ValueError(f"the shadow variables have {nz} joint values, fewer than the {len(levels)} values of {target}")
    w = np.ones(len(df)) if weights is None else np.asarray(weights, dtype=float)
    from scipy.stats import chi2

    dist, odds, smin, g2, df_ = _fit(y, z, c, nz, nc, len(levels), w)
    out = {"distribution": {lv: float(dist[i]) for i, lv in enumerate(levels)},
           "missing_odds": {k: {lv: float(b[i]) for i, lv in enumerate(levels)} for k, b in odds.items()},
           "rank": smin, "g2": g2, "df": df_, "p": float(chi2.sf(g2, df_)) if df_ > 0 else None,
           "intervals": {}, "overidentified": df_ > 0, "note": ""}
    if smin < 0.05:
        out["note"] = (f"weak shadow: the recorded table of the shadow variables by {target} is close to rank-deficient "
                       f"(smallest singular value {smin:.3f}), so the estimate is unstable")
    if bootstrap:
        groups = np.asarray(cluster) if cluster is not None else np.arange(len(df))
        draws = []
        for rep in poisson_replicates(groups, bootstrap, seed):
            try:
                d, *_ = _fit(y, z, c, nz, nc, len(levels), w * rep)
            except (ZeroDivisionError, np.linalg.LinAlgError, FloatingPointError):
                d = np.full(len(levels), np.nan)
            draws.append(d)
        draws = np.asarray(draws)
        a = (1 - level) / 2
        for i, lv in enumerate(levels):
            v = draws[:, i]
            v = v[np.isfinite(v)]
            if len(v) >= 0.95 * bootstrap:
                out["intervals"][lv] = (float(np.quantile(v, a)), float(np.quantile(v, 1 - a)))
    return out
