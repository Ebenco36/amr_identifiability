"""Does nursing-facility history (N) matter where it is recorded?

N is recorded for very few episodes at ECUH and UTSW. There it is either kept as unmeasured (the
primary models then give bounds only) or left out of the analysis (the analysis configuration; the
estimates then assume N plays no part in testing there). Stanford records N for every episode, so
there the question can be put to the data, drug by drug:

    reporting    is the target reported more or less often with N = 1, within strata of the other
                 context (year, specimen, age band, prior antibiotics, prior resistance) and the
                 upstream history? (the arrow N -> R_target)
    resistance   among recorded results, is resistance more common with N = 1, within the same
                 strata? (the arrow N -> target)
    shift        the M1 estimate adjusting for N against the same estimate leaving N out of the
                 propensity models: what leaving N out costs, where it can be seen

N can bias an estimate that leaves it out only if it goes with both reporting and resistance; the
shift measures the two together. Mantel-Haenszel odds ratios with Robins-Breslow-Greenland intervals
and CMH tests, Benjamini-Hochberg over every test. Associations, not effects. Stanford's laboratory is
not ECUH's or UTSW's: a small shift at Stanford supports the restricted estimates elsewhere but does
not prove them, which is why the bounds stay in every report. Counts below 11 are withheld.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from amr_identifiability.amr import meropenem as M
from amr_identifiability.amr import meropenem_estimation as E
from amr_identifiability.amr.family import MEROPENEM, Family

SMALL_CELL = 11
STRATA = ("T", "S", "G", "A", "H")
PERIODS = ("routine", "selective", "all")


def mantel_haenszel(rows, exposure: str, outcome: str, strata: Sequence[str], small_cell: int = SMALL_CELL) -> dict:
    """Common odds ratio of `outcome` for `exposure` = 1 against 0 within strata (binary columns)."""
    import pandas as pd
    from scipy.stats import chi2

    x = rows[exposure].to_numpy(float)
    y = rows[outcome].to_numpy(float)
    key = pd.factorize(rows[list(strata)].astype(str).agg("|".join, axis=1))[0] if strata else np.zeros(len(rows), int)
    k = key.max() + 1 if len(key) else 0
    a = np.bincount(key, x * y, k); b = np.bincount(key, x * (1 - y), k)
    c = np.bincount(key, (1 - x) * y, k); d = np.bincount(key, (1 - x) * (1 - y), k)
    n = a + b + c + d
    keep = n > 1
    a, b, c, d, n = a[keep], b[keep], c[keep], d[keep], n[keep]
    cells = np.array([a.sum(), b.sum(), c.sum(), d.sum()])
    withheld = bool(cells.min() < small_cell)
    # episodes rounded to 100, blank when withheld: exact totals of two tests could be subtracted
    out = {"episodes": None if withheld else int(round(cells.sum(), -2)), "withheld": withheld, "odds_ratio": None, "ci_low": None,
           "ci_high": None, "p": None}
    if out["withheld"]:
        return out
    R, S = a * d / n, b * c / n
    P, Q = (a + d) / n, (b + c) / n
    if R.sum() <= 0 or S.sum() <= 0:
        return out
    orv = R.sum() / S.sum()
    var = (P * R).sum() / (2 * R.sum() ** 2) + (P * S + Q * R).sum() / (2 * R.sum() * S.sum()) + (Q * S).sum() / (2 * S.sum() ** 2)
    z = 1.959963984540054
    e = ((a + b) * (a + c) / n).sum()
    v = ((a + b) * (c + d) * (a + c) * (b + d) / (n ** 2 * np.maximum(n - 1, 1))).sum()
    out.update(odds_ratio=float(orv), ci_low=float(np.exp(np.log(orv) - z * np.sqrt(var))), ci_high=float(np.exp(np.log(orv) + z * np.sqrt(var))),
               p=float(chi2.sf((a.sum() - e) ** 2 / v, 1)) if v > 0 else None)
    return out


def _history_strata(frame, family: Family):
    """The upstream history as one stratum label: which drugs have a result, and how many were R."""
    avail = frame[[f"avail_{y}" for y in family.upstream_nodes]].astype(str).agg("|".join, axis=1)
    n_l = frame[[f"L_{y}" for y in family.upstream_nodes]].sum(axis=1).clip(upper=2).astype(str)
    return avail + "#" + n_l


def associations(frame, family: Family, site: str = "stanford", routine_starts=None, small_cell: int = SMALL_CELL) -> list[dict]:
    rows = frame[frame["hospital"] == site].copy()
    if rows["N"].isna().any():
        raise E.ContractError(f"N is not recorded for every episode at {site}")
    rows["N"] = rows["N"].astype(float)
    rows["recorded"] = 1 - rows["R_Y"]
    rows["history"] = _history_strata(rows, family)
    start = E._start(rows, site, routine_starts)
    out = []
    for period in PERIODS:
        x = rows[E._period_mask(rows, start, period)]
        if not len(x):
            continue
        for link, data, outcome, strata in (("reporting", x, "recorded", (*STRATA, "history")),
                                            ("resistance", x[x["recorded"] == 1], "Y", (*STRATA, "history"))):
            r = mantel_haenszel(data, "N", outcome, strata, small_cell)
            out.append({"target": family.target, "site": site, "period": period, "link": link, **r})
    return out


def _resistant_counts(frame, routine_starts=None) -> dict:
    """Resistant results per hospital and period, as the main report counts them: its protected cells
    (including complements chosen across hospitals) then apply here too."""
    counts = {}
    for s in pd_unique(frame["hospital"]):
        rows = frame[frame["hospital"] == s]
        start = E._start(rows, s, routine_starts)
        for period in PERIODS:
            mask = E._period_mask(rows, start, period)
            if mask.any():
                counts[(s, period)] = int(rows["Y"].to_numpy()[mask].sum())
    return counts


def pd_unique(x):
    import pandas as pd

    return list(pd.unique(x))


def shift(frame, family: Family, site: str = "stanford", model: str = "M1", routine_starts=None, small_cell: int = SMALL_CELL) -> list[dict]:
    """The estimate adjusting for N and leaving N out, per period, under disclosure control."""
    starts = {site: E._start(frame[frame["hospital"] == site], site, routine_starts)}
    with_n, without = [], []
    for period in PERIODS:
        try:
            with_n.append(E.estimate_site(frame, site, model, period=period, routine_starts=starts, family=family))
            without.append(E.estimate_site(frame, site, model, period=period, routine_starts=starts, family=family, omit=("N",)))
        except E.ContractError:
            continue
    hidden = E.protected_cells(_resistant_counts(frame, routine_starts), small_cell)
    a, b = E.public_rows(with_n, small_cell, hidden), E.public_rows(without, small_cell, hidden)
    out = []
    for r1, r0, x, y in zip(with_n, without, a, b):
        # the change is computed from the exact estimates (a ratio of two estimates reveals no count); the
        # estimates themselves are shown as published, rounded where a small count could be derived
        shown = isinstance(x["theta"], float) and isinstance(y["theta"], float) and r1.status == r0.status == "point estimate"
        out.append({"target": family.target, "site": site, "period": r1.period, "model": model, "status": r1.status,
                    "with_n": x["theta"] if shown else None, "with_n_ci": (x["ci_low"], x["ci_high"]) if shown else None,
                    "without_n": y["theta"] if shown else None,
                    "relative_change": (r0.theta - r1.theta) / r1.theta if shown and r1.theta > 0 else None,
                    "within_ci": (r1.ci_low <= r0.theta <= r1.ci_high) if shown else None,
                    "rounded": (r1.site, r1.period) in hidden,
                    "note": "" if shown else ("withheld: fewer than 11 resistant results" if r1.status == "point estimate"
                                              else "no point estimate")})
    return out


def stress(frame, family: Family, shares: dict, site: str = "stanford", model: str = "M1", routine_starts=None,
           small_cell: int = SMALL_CELL) -> list[dict]:
    """The shift if N = 1 were as common at Stanford as where N is recorded elsewhere: Stanford's
    episodes reweighted so that N = 1 has each given share, then the estimate with and without N.
    Only the relative change is reported (the reweighted estimates describe no real population)."""
    rows = frame["hospital"] == site
    n1 = (frame["N"] == 1).to_numpy() & rows.to_numpy()
    p = n1.sum() / rows.sum()
    starts = {site: E._start(frame[rows], site, routine_starts)}
    out = []
    for label, share in shares.items():
        w = np.where(n1, (share / (1 - share)) / (p / (1 - p)), 1.0)
        for period in PERIODS:
            try:
                r1 = E.estimate_site(frame, site, model, period=period, routine_starts=starts, family=family, frame_weights=w)
                r0 = E.estimate_site(frame, site, model, period=period, routine_starts=starts, family=family, frame_weights=w, omit=("N",))
            except E.ContractError:
                continue
            ok = r1.status == r0.status == "point estimate" and r1.events_used is not None and r1.events_used >= small_cell and r1.theta > 0
            out.append({"target": family.target, "period": period, "scenario": label, "n_share": share,
                        "relative_change": (r0.theta - r1.theta) / r1.theta if ok else None,
                        "within_ci": (r1.ci_low <= r0.theta <= r1.ci_high) if ok else None})
    return out


def recorded_share(table, family: Family, small_cell: int = SMALL_CELL) -> list[dict]:
    """How often N is recorded among the target's eligible episodes, per hospital (percentages). A
    share that, with the number of eligible episodes, would pin a count below `small_cell` (recorded,
    unrecorded, yes or no) is shown only as a limit."""
    d = table[table[f"eligible_{family.target_field}"] == 1]
    out = []
    for site, g in d.groupby("hospital"):
        k = int(g["prior_nursing_365d"].notna().sum())
        pos = int((g["prior_nursing_365d"] == 1).sum())
        n = len(g)
        pct = (f"<{100 * small_cell / n:.1f}" if 0 < k < small_cell else f">{100 - 100 * small_cell / n:.1f}" if 0 < n - k < small_cell
               else round(100 * k / n, 1))
        out.append({"site": site, "eligible": n, "recorded": f"<{small_cell}" if 0 < k < small_cell else k if n - k >= small_cell or k == n
                    else f">{n - small_cell}", "recorded_pct": pct,
                    "n_yes_pct": None if k == 0 or 0 < pos < small_cell or 0 < k - pos < small_cell else round(100 * pos / k, 2)})
    return out


def check(families: Sequence[tuple[Family, object]], site: str = "stanford", small_cell: int = SMALL_CELL,
          intermediate: str = "nonresistant", routine_starts=None):
    """`families`: (family, recovery-input table) pairs. Returns the four tables: associations,
    shifts, recorded shares, and the stress test at the N = 1 shares recorded elsewhere."""
    import pandas as pd

    from amr_identifiability.amr.cascade_screen import _bh

    assoc, shifts, shares, stressed = [], [], [], []
    for i, (fam, table) in enumerate(families):
        if "N" in fam.dropped(site):
            raise E.ContractError(f"nursing history is left out at {site}: the check needs a hospital where it is kept")
        frame = E.prepare(table, intermediate=intermediate, family=fam)
        here = [{"target": fam.target, **r} for r in recorded_share(table, fam, small_cell)]
        shares += here
        if i == 0:      # the N = 1 shares where N is recorded elsewhere, from the first family's table
            scen = {f"{r['site'].upper()}'s share ({r['n_yes_pct']}%)": r["n_yes_pct"] / 100 for r in here
                    if r["site"] != site and r["n_yes_pct"] is not None and r["n_yes_pct"] == r["n_yes_pct"]}
        assoc += associations(frame, fam, site, routine_starts, small_cell)
        shifts += shift(frame, fam, site, routine_starts=routine_starts, small_cell=small_cell)
        stressed += stress(frame, fam, scen, site, routine_starts=routine_starts, small_cell=small_cell)
    assoc = pd.DataFrame(assoc)
    p = assoc["p"].astype(float).to_numpy()
    assoc["q"] = _bh(np.where(assoc["withheld"].to_numpy(), np.nan, p))
    return assoc, pd.DataFrame(shifts), pd.DataFrame(shares), pd.DataFrame(stressed)


def pd_to_float(x):
    import pandas as pd

    return pd.to_numeric(x, errors="coerce")


def write_report(assoc, shifts, shares, stressed, out_dir, stamp: str | None = None) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stressed.to_csv(out / "stress.csv", index=False)
    assoc.to_csv(out / "associations.csv", index=False)
    shifts.to_csv(out / "estimate_shift.csv", index=False)
    shares.to_csv(out / "recorded_share.csv", index=False)

    def ci(r):
        if r.withheld:
            return "withheld (a cell below 11)"
        if r.odds_ratio is None or r.odds_ratio != r.odds_ratio:
            return "no discordant strata"
        q = "< 1e-300" if r.q == 0 else f"{r.q:.2g}"
        return f"{r.odds_ratio:.2f} ({r.ci_low:.2f} to {r.ci_high:.2f}), q = {q}"

    shown = shifts[shifts["relative_change"].notna()]
    sig = assoc[(~assoc["withheld"]) & (assoc["q"] < 0.05)]
    L = ["# Nursing-facility history: does it matter where it is recorded?", "",
         "Nursing-facility history (N) is recorded for very few episodes at ECUH and UTSW (table below). There it is either kept as "
         "unmeasured, which leaves bounds only, or left out, which assumes it plays no part in testing. Stanford records it for every "
         "episode, so its role can be measured there. "
         "Associations within strata of year, specimen, age band, prior antibiotics, prior resistance and the upstream history; "
         "Benjamini-Hochberg over every test. Associations, not effects. Counts below 11 are withheld.", "", *([stamp, ""] if stamp else []),
         "## Summary", ""]
    if len(shown):
        worst = shown.loc[shown["relative_change"].abs().idxmax()]
        L += [f"- Leaving N out of the adjustment moves the Stanford M1 estimate by {100 * shown['relative_change'].abs().median():.1f}% "
              f"(median) and at most {100 * abs(worst['relative_change']):.1f}% ({worst['target']}, {worst['period']}), across "
              f"{shown['target'].nunique()} drugs and {len(shown)} drug-periods; the estimate without N stays inside the 95% interval with N "
              f"in {int(shown['within_ci'].sum())} of {len(shown)}."]
    for link, what in (("reporting", "the drug being reported"), ("resistance", "resistance among recorded results")):
        t = assoc[assoc["link"] == link]
        s = sig[sig["link"] == link]
        L.append(f"- N goes with {what} at q < 0.05 in {len(s)} of {int((~t['withheld']).sum())} tests "
                 f"({int(t['withheld'].sum())} withheld)" + (f"; odds ratios {s['odds_ratio'].min():.2f} to {s['odds_ratio'].max():.2f}." if len(s) else "."))
    for label, g in (stressed.groupby("scenario", sort=False) if len(stressed) else ()):
        g = g[g["relative_change"].notna()]
        if len(g):
            w = g.loc[g["relative_change"].abs().idxmax()]
            L.append(f"- If N = 1 had {label} at Stanford, leaving N out would move the estimate by "
                     f"{100 * g['relative_change'].abs().median():.1f}% (median) and at most {100 * abs(w['relative_change']):.1f}% "
                     f"({w['target']}, {w['period']}); outside the 95% interval in {int((~g['within_ci'].astype(bool)).sum())} of {len(g)}.")
    L += ["- Stanford's laboratory is not ECUH's or UTSW's. A small shift here supports the restricted estimates there but does not prove "
          "them; the worst-case bounds, which need no assumption about N, stay the primary result at ECUH and UTSW.", "",
          "## How often N is recorded, and how often it is yes", "",
          "| Drug | Hospital | Eligible episodes | N recorded | N = 1 among recorded |", "|---|---|---|---|---|"]
    first = shares[shares["target"] == shares["target"].iloc[0]]
    for r in first.itertuples():
        yes = "withheld" if r.n_yes_pct is None or r.n_yes_pct != r.n_yes_pct else f"{r.n_yes_pct}%"
        L.append(f"| {r.target} | {r.site} | {r.eligible:,} | {r.recorded_pct}% | {yes} |")
    numeric = shares.assign(pct=pd_to_float(shares["recorded_pct"]))
    spread = numeric.groupby("site")["pct"].agg(lambda x: x.max() - x.min()).max()
    L += ["", f"The other drugs' eligible episodes give the same shares within {spread:.1f} points (recorded_share.csv). At ECUH and UTSW the "
          "share with N = 1 is among the few episodes where N is recorded, which need not represent the rest."]
    L += ["", "## The estimate with and without N (Stanford, M1, primary graph)", "",
          "| Drug | Period | With N (95% CI), % | Without N, % | Change | Inside the CI |", "|---|---|---|---|---|---|"]
    for r in shifts.itertuples():
        if r.relative_change is None or r.relative_change != r.relative_change:
            L.append(f"| {r.target} | {r.period} | {r.note} | | | |")
        else:
            mark = " (rounded)" if r.rounded else ""
            L.append(f"| {r.target} | {r.period} | {100 * r.with_n:.3f} ({100 * r.with_n_ci[0]:.3f} to {100 * r.with_n_ci[1]:.3f}){mark} | "
                     f"{100 * r.without_n:.3f}{mark} | {100 * r.relative_change:+.2f}% | {'yes' if r.within_ci else 'no'} |")
    if len(stressed):
        piv = stressed.assign(c=stressed.apply(lambda r: "" if r.relative_change is None or r.relative_change != r.relative_change
                                               else f"{100 * r.relative_change:+.2f}%" + ("" if r.within_ci else " (outside CI)"), axis=1))
        piv = piv.pivot_table(index=["target", "period"], columns="scenario", values="c", aggfunc="first", sort=False).reset_index()
        L += ["", "## Stress test: if N = 1 were as common at Stanford as elsewhere", "",
              "Stanford's episodes reweighted so that N = 1 has the share recorded at each other hospital; the change in the M1 estimate "
              "when N is left out. Blank: no point estimate, or fewer than 11 resistant results. The few Stanford episodes with N = 1 "
              "carry up to about 19 times their weight here, so the test is noisy: a smaller share can move an estimate more than a "
              "larger one. Read it as an order of magnitude.", "",
              "| " + " | ".join(piv.columns) + " |", "|" + "---|" * len(piv.columns)]
        L += ["| " + " | ".join("" if v != v else str(v) for v in r) + " |" for r in piv.itertuples(index=False)]
    L += ["", "## N and reporting, N and resistance (Stanford)", "",
          "| Drug | Period | N and reporting: odds ratio (95% CI) | N and resistance: odds ratio (95% CI) |", "|---|---|---|---|"]
    for (target, period), g in assoc.groupby(["target", "period"], sort=False):
        rep = next(g[g["link"] == "reporting"].itertuples())
        res = next(g[g["link"] == "resistance"].itertuples())
        L.append(f"| {target} | {period} | {ci(rep)} | {ci(res)} |")
    (out / "summary.md").write_text("\n".join(L) + "\n")
    return out / "summary.md"
