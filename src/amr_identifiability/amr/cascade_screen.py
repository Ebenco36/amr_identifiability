"""Layer 1 of the all-antibiotic analysis: for every ordered pair of antibiotics (downstream D,
upstream U) at each hospital, the two claims the cascade graphs make testable.

    reporting link   R_D ⊥⊥ R_U | context            is D reported more often when U was reported?
    result link      R_D ⊥⊥ Y_U | context, R_U = 0   among episodes with U's result known, is D
                                                     reported more often when U was resistant?

The result link is the cascade gate of the meropenem models (Y_U -> R_D through a recorded R):
its absence is the claim "D's reporting does not react to U's result". Both are tested within
strata of the fully observed context (year, specimen, age band, prior antibiotics, prior
resistance by default), so changes of laboratory panels over time are adjusted for. Only episodes
eligible for both drugs enter a pair; an ineligible result is never treated as missing, and
nothing is filled in.

Statistics, per pair and link: the Mantel-Haenszel common odds ratio with the Robins-Breslow-
Greenland confidence interval, and the Cochran-Mantel-Haenszel test (1 df); false-discovery rate
(Benjamini-Hochberg) within a hospital and link. These are associations in the laboratory's
reporting process, not effects. Episodes of one patient are treated as independent (the screen
is a first pass; flagged pairs go on to the graph models).

Computation: one matrix per hospital, episodes x 42 drugs (eligible, reported, result known,
resistant); within each stratum a few 42 x 42 matrix products give the 2 x 2 tables of all
1,722 ordered pairs at once.

Disclosure: a pair's odds ratio, interval and p-value are withheld when any cell of its pooled
2 x 2 table is below `small_cell` (11). Its number of episodes is rounded to 100 (blank when
withheld), so that totals of different links or of the two halves of patients cannot be subtracted.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

KEYS = ("hospital", "patient_id", "encounter_id", "culture_order_id")
OUTCOME_KEYS = ("source_site", "anon_id", "pat_enc_csn_id_coded", "order_proc_id_coded")
CONTEXT = {"T": "culture_year", "S": "specimen", "G": "age_band", "A": "prior_antibiotic_90d", "H": "prior_resistance_365d"}
DEFAULT_STRATA = ("T", "S", "G", "A", "H")
SMALL_CELL = 11


@dataclass
class SiteStates:
    site: str
    drugs: list[str]
    eligible: np.ndarray       # episodes x drugs, bool
    reported: np.ndarray       # eligible and released (S, I, R or conflicting records)
    known: np.ndarray          # reported with a known S, I or R
    resistant: np.ndarray      # known and R
    context: "object"          # pandas DataFrame of the context columns, one row per episode
    patients: np.ndarray | None = None   # patient id of each episode

    def subset(self, rows) -> "SiteStates":
        """The same hospital restricted to some episodes (a boolean mask or indices)."""
        rows = np.asarray(rows)
        return SiteStates(self.site, self.drugs, self.eligible[rows], self.reported[rows], self.known[rows], self.resistant[rows],
                          self.context[rows].reset_index(drop=True) if rows.dtype == bool else self.context.iloc[rows].reset_index(drop=True),
                          None if self.patients is None else self.patients[rows])


def load_states(outcomes_csv, context_csv, sites: Sequence[str] | None = None, intermediate: str = "nonresistant",
                columns: dict | None = None) -> list[SiteStates]:
    """Per hospital, the episode x drug state matrices and the context. `outcomes_csv` is the audited
    antibiotic-outcomes file (one row per eligible episode and antibiotic); `context_csv` the recovery
    input (one row per episode, with the fully observed context)."""
    import duckdb
    import pandas as pd

    if intermediate not in ("nonresistant", "missing"):
        raise ValueError('intermediate must be "nonresistant" or "missing"')
    con = duckdb.connect()
    columns = columns or {}           # standard name -> the context file's own column (analysis configuration [columns])
    q = lambda name: '"' + columns.get(name, name).replace('"', '""') + '"'  # noqa: E731
    names = [*KEYS, *CONTEXT.values()]
    ctx = con.execute(f"SELECT {', '.join(f'{q(n)} AS {n}' for n in names)} FROM read_csv(?, all_varchar=true)",
                      [str(context_csv)]).df()
    if ctx[list(KEYS)].duplicated().any():
        raise ValueError("the context file has duplicated episode keys")
    ctx["ep"] = np.arange(len(ctx))
    con.register("ctx", ctx[list(KEYS) + ["ep"]])
    drugs = [r[0] for r in con.execute("SELECT DISTINCT antibiotic FROM read_csv(?, all_varchar=true) ORDER BY 1", [str(outcomes_csv)]).fetchall()]
    con.register("drugs", pd.DataFrame({"antibiotic": drugs, "d": np.arange(len(drugs))}))
    known_i = "'s', 'i', 'r'" if intermediate == "nonresistant" else "'s', 'r'"
    cells = con.execute(f"""
        SELECT c.ep, d.d,
               CAST(o.r_sir = '1' AS INTEGER) AS reported,
               CAST(o.outcome_class IN ({known_i}) AS INTEGER) AS known,
               CAST(o.outcome_class = 'r' AS INTEGER) AS resistant,
               CAST(o.is_eligible = '1' AS INTEGER) AS eligible
        FROM read_csv(?, all_varchar=true) o
        JOIN ctx c ON c.hospital = o.source_site AND c.patient_id = o.anon_id
                  AND c.encounter_id = o.pat_enc_csn_id_coded AND c.culture_order_id = o.order_proc_id_coded
        JOIN drugs d ON d.antibiotic = o.antibiotic""", [str(outcomes_csv)]).df()
    n, k = len(ctx), len(drugs)
    mats = {}
    for name in ("eligible", "reported", "known", "resistant"):
        m = np.zeros((n, k), dtype=bool)
        m[cells["ep"].to_numpy(), cells["d"].to_numpy()] = cells[name].to_numpy().astype(bool)
        mats[name] = m
    mats["reported"] &= mats["eligible"]
    mats["known"] &= mats["reported"]
    mats["resistant"] &= mats["known"]
    out = []
    for site in (sites or sorted(ctx["hospital"].unique())):
        rows = (ctx["hospital"] == site).to_numpy()
        if not rows.any():
            raise ValueError(f"no episodes at {site}")
        context = pd.DataFrame({k_: ctx.loc[rows, col].to_numpy() for k_, col in CONTEXT.items()})
        out.append(SiteStates(site, drugs, *(mats[m][rows] for m in ("eligible", "reported", "known", "resistant")), context,
                              ctx.loc[rows, "patient_id"].to_numpy()))
    return out


def _chi2_sf(x):
    from scipy.stats import chi2

    return chi2.sf(x, 1)


def _bh(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg q-values over the finite entries of p."""
    q = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    v = p[ok]
    if not len(v):
        return q
    order = np.argsort(v)
    ranked = v[order] * len(v) / np.arange(1, len(v) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(len(v))
    out[order] = np.minimum(ranked, 1.0)
    q[ok] = out
    return q


def _mh(cells):
    """Mantel-Haenszel odds ratio, RGB interval and CMH test from accumulated sums (arrays over pairs)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        R, S = cells["R"], cells["S"]
        orv = R / S
        var = cells["PR"] / (2 * R ** 2) + cells["PSQR"] / (2 * R * S) + cells["QS"] / (2 * S ** 2)
        se = np.sqrt(var)
        z = 1.959963984540054          # the exact 97.5% normal quantile
        lo, hi = np.exp(np.log(orv) - z * se), np.exp(np.log(orv) + z * se)
        chi2 = (cells["a"] - cells["Ea"]) ** 2 / cells["Va"]
    p = np.where(cells["Va"] > 0, _chi2_sf(np.nan_to_num(chi2)), np.nan)
    return orv, lo, hi, chi2, p


def screen(states: SiteStates, strata: Sequence[str] = DEFAULT_STRATA, small_cell: int = SMALL_CELL):
    """Both links for every ordered pair of drugs at one hospital. Returns a DataFrame, one row per
    (link, downstream, upstream); estimates withheld where a pooled cell is below `small_cell`."""
    import pandas as pd

    s_id = pd.factorize(pd.MultiIndex.from_frame(states.context[list(strata)].astype(str)))[0]
    order = np.argsort(s_id, kind="stable")
    bounds = np.flatnonzero(np.diff(s_id[order])) + 1
    E = states.eligible.astype(np.float64)
    A = states.reported.astype(np.float64)
    K = states.known.astype(np.float64)
    Y = states.resistant.astype(np.float64)
    k = E.shape[1]
    links = {
        # (D-side "reported" matrix, D-side "eligible", U-side condition set, U-side "positive")
        "reporting": (A, E, E, A),
        "result": (A, E, K, Y),
    }
    acc = {name: {f: np.zeros((k, k)) for f in ("a", "b", "c", "d", "R", "S", "PR", "PSQR", "QS", "Ea", "Va")} for name in links}
    for rows in np.split(order, bounds):
        if len(rows) < 2:
            continue
        for name, (Dr, De, Ub, Up) in links.items():
            dr, de, ub, up = Dr[rows], De[rows], Ub[rows], Up[rows]
            n = de.T @ ub                    # eligible for D and in U's set
            a = dr.T @ up                    # D reported, U positive
            row1 = dr.T @ ub                 # D reported
            col1 = de.T @ up                 # U positive
            b, c = row1 - a, col1 - a
            d = n - row1 - col1 + a
            ac = acc[name]
            for f, v in (("a", a), ("b", b), ("c", c), ("d", d)):
                ac[f] += v
            with np.errstate(divide="ignore", invalid="ignore"):
                big = n > 1
                inv = np.where(big, 1.0 / np.where(big, n, 1.0), 0.0)
                R, S = a * d * inv, b * c * inv
                P, Q = (a + d) * inv, (b + c) * inv
                ac["R"] += R
                ac["S"] += S
                ac["PR"] += P * R
                ac["PSQR"] += P * S + Q * R
                ac["QS"] += Q * S
                ac["Ea"] += np.where(big, row1 * col1 * inv, 0.0)
                ac["Va"] += np.where(big, row1 * (n - row1) * col1 * (n - col1) * inv * inv / np.where(big, n - 1, 1.0), 0.0)
    out = []
    for name in links:
        ac = acc[name]
        orv, lo, hi, chi2, p = _mh(ac)
        off = ~np.eye(k, dtype=bool)
        p = np.where(off, p, np.nan)
        q = _bh(p.ravel()).reshape(p.shape)
        cells = np.stack([ac[f] for f in ("a", "b", "c", "d")])
        min_cell = cells.min(axis=0)
        for i in range(k):
            for j in range(k):
                if i == j:
                    continue
                withheld = bool(min_cell[i, j] < small_cell)
                n_pair = float(cells[:, i, j].sum())
                row = {"site": states.site, "link": name, "downstream": states.drugs[i], "upstream": states.drugs[j],
                       # rounded to 100 and blank when withheld: the two links' exact totals, or the full screen's
                       # and one half's, could otherwise be subtracted to reveal a small count
                       "episodes": None if withheld else int(round(n_pair, -2)), "withheld": withheld}
                if withheld:
                    row.update(odds_ratio=None, ci_low=None, ci_high=None, p=None, q=None, note="withheld: a cell below 11")
                else:
                    finite = np.isfinite(orv[i, j]) and orv[i, j] > 0
                    note = "" if finite else ("always together within strata: never one without the other"
                                              if not np.isfinite(orv[i, j]) else "never together within strata")
                    row.update(odds_ratio=float(orv[i, j]) if finite else None,
                               ci_low=float(lo[i, j]) if finite and np.isfinite(lo[i, j]) else None,
                               ci_high=float(hi[i, j]) if finite and np.isfinite(hi[i, j]) else None,
                               p=float(p[i, j]), q=float(q[i, j]), note=note)
                out.append(row)
    return pd.DataFrame(out)


def write_report(results, out_dir, anchors: Sequence[tuple[str, str]] = (("meropenem", "ceftriaxone"), ("cefepime", "ceftriaxone"),
                                                                       ("ertapenem", "ceftriaxone"), ("ceftriaxone", "ampicillin"),
                                                                       ("ceftriaxone", "cefazolin")), top: int = 25,
                 stamp: str | None = None) -> Path:
    """screen.csv (every pair; withheld estimates blank), one matrix per hospital and link, and
    summary.md: how many pairs show a link, the strongest result links, and anchor pairs."""
    import pandas as pd

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    results.to_csv(out / "screen.csv", index=False)
    for (site, link), g in results.groupby(["site", "link"]):
        g.pivot(index="downstream", columns="upstream", values="odds_ratio").to_csv(out / f"matrix_{site}_{link}.csv")
    def fmt(r):
        q = "< 1e-300" if r.q == 0 else f"= {r.q:.2g}"
        if r.odds_ratio is None or not np.isfinite(r.odds_ratio):
            return f"{r.note}, q {q}"
        return f"{r.odds_ratio:.2f} ({r.ci_low:.2f} to {r.ci_high:.2f}), q {q}"

    L = ["# Cascade screen: every ordered pair of antibiotics", "",
         "Mantel-Haenszel odds ratios within strata of the fully observed context; Benjamini-Hochberg q-values within a "
         "hospital and link. **Reporting link**: D reported more often when U was reported. **Result link**: among episodes "
         "with U's result known, D reported more often when U was resistant (the cascade gate). Associations in the "
         "laboratory's reporting process, not effects. Pairs with a pooled cell below 11 are withheld.", "",
         *([stamp, ""] if stamp else []),
         "## How many pairs show a link (q < 0.05)", "", "| Hospital | Link | Pairs tested | Withheld | Linked (OR > 1) | Inverse (OR < 1) |",
         "|---|---|---|---|---|---|"]
    for (site, link), g in results.groupby(["site", "link"]):
        t = g[~g["withheld"]]
        sig = t[t["q"] < 0.05]
        together = int((sig["note"].str.startswith("always")).sum())
        L.append(f"| {site} | {link} | {len(t)} | {int(g['withheld'].sum())} | {int((sig['odds_ratio'] > 1).sum()) + together} | "
                 f"{int((sig['odds_ratio'] < 1).sum())} |")
    L += ["", f"## The strongest result links (top {top} by odds ratio, q < 0.05)", ""]
    for site, g in results[results["link"] == "result"].groupby("site"):
        t = g[(~g["withheld"]) & (g["q"] < 0.05) & g["odds_ratio"].notna()].sort_values("odds_ratio", ascending=False).head(top)
        L += [f"**{site}**", "", "| Downstream | Upstream | Odds ratio (95% CI), q |", "|---|---|---|"]
        L += [f"| {r.downstream} | {r.upstream} | {fmt(r)} |" for r in t.itertuples()] + [""]
    L += ["## Anchor pairs", "", "| Hospital | Downstream | Upstream | Reporting link | Result link |", "|---|---|---|---|---|"]
    for site in sorted(results["site"].unique()):
        for d, u in anchors:
            cells = []
            for link in ("reporting", "result"):
                r = results[(results.site == site) & (results.link == link) & (results.downstream == d) & (results.upstream == u)]
                cells.append("-" if not len(r) else ("withheld" if r.iloc[0]["withheld"] else fmt(next(r.itertuples()))))
            L.append(f"| {site} | {d} | {u} | {cells[0]} | {cells[1]} |")
    p = out / "summary.md"
    p.write_text("\n".join(L) + "\n")
    return p
