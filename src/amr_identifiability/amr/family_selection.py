"""Choosing each downstream drug's upstream set from the cascade screen, without testing on the data
that chose it.

Patients are split into two fixed halves by a hash of hospital and patient id (all episodes of a
patient fall in one half; the split is the same on every machine and in every run):

    selection half      the screen's result link (Y_U -> R_D) chooses up to `max_upstream` upstream
                        drugs per downstream drug: linked (q < 0.05, odds ratio above 1) at
                        `min_sites` hospitals or more, ranked by the median log odds ratio across
                        those hospitals
    confirmation half   each chosen pair is tested again; Benjamini-Hochberg runs over the chosen
                        pairs only, since the choice was made on other patients. A pair is confirmed
                        when it is linked at `min_sites` hospitals or more in this half too

A family is a downstream drug and its confirmed upstream drugs, in the order of the selection.
Drugs with none have no cascade the screen can see; the six models would reduce to M_base.

Why patients and not years: laboratory panels change over the years, so a split by year would
choose links in one era and test them in another. Both halves here cover every year.

The result link is an association in the laboratory's reporting process, not an effect.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Sequence

import numpy as np

from amr_identifiability.amr.family import Family

SALT = "cascade-family-split-v1"


def patient_half(site: str, patients, salt: str = SALT) -> np.ndarray:
    """0 (selection) or 1 (confirmation) for each patient id at one hospital."""
    ids = np.asarray(patients).astype(str)
    uniq, inverse = np.unique(ids, return_inverse=True)
    half = np.array([hashlib.sha256(f"{salt}|{site}|{u}".encode()).digest()[0] & 1 for u in uniq], dtype=int)
    return half[inverse.ravel()]


def split_screens(states, strata=None, small_cell: int = 11, salt: str = SALT):
    """The screen's result link on each half. Returns (selection, confirmation) DataFrames."""
    import pandas as pd

    from amr_identifiability.amr import cascade_screen as C

    strata = tuple(strata or C.DEFAULT_STRATA)
    halves = ([], [])
    for s in states:
        if s.patients is None:
            raise ValueError("the screen states carry no patient ids; load them with cascade_screen.load_states")
        h = patient_half(s.site, s.patients, salt)
        for k in (0, 1):
            r = C.screen(s.subset(h == k), strata=strata, small_cell=small_cell)
            halves[k].append(r[r["link"] == "result"].assign(half=("selection", "confirmation")[k]))
    return pd.concat(halves[0], ignore_index=True), pd.concat(halves[1], ignore_index=True)


def _linked(rows, q: float = 0.05):
    """Linked: q below the threshold and an odds ratio above 1, or never one without the other."""
    together = rows["note"].fillna("").str.startswith("always")
    return (~rows["withheld"]) & (rows["q"] < q) & ((rows["odds_ratio"] > 1) | together)


def _log_or(rows, cap: float = np.log(1e4)):
    together = rows["note"].fillna("").str.startswith("always")
    return np.where(together, cap, np.log(rows["odds_ratio"].astype(float).clip(lower=1e-12)).clip(upper=cap))


def choose(selection, max_upstream: int = 4, min_sites: int = 2, q: float = 0.05):
    """Up to `max_upstream` upstream drugs per downstream drug from the selection half."""
    import pandas as pd

    t = selection.assign(linked=_linked(selection, q), log_or=_log_or(selection))
    t = t[t["linked"]]
    g = t.groupby(["downstream", "upstream"]).agg(selection_sites=("site", lambda x: ",".join(sorted(x))),
                                                  n_sites=("site", "size"), median_log_or=("log_or", "median")).reset_index()
    g = g[g["n_sites"] >= min_sites].sort_values(["downstream", "median_log_or", "upstream"], ascending=[True, False, True])
    g["rank"] = g.groupby("downstream").cumcount() + 1
    g = g[g["rank"] <= max_upstream]
    g["selection_median_or"] = np.exp(g["median_log_or"])
    return g.drop(columns=["median_log_or"]).reset_index(drop=True) if len(g) else pd.DataFrame(
        columns=["downstream", "upstream", "selection_sites", "n_sites", "rank", "selection_median_or"])


def confirm(chosen, confirmation, min_sites: int = 2, q: float = 0.05):
    """Test the chosen pairs on the confirmation half; BH over the chosen pairs, within hospital."""
    from amr_identifiability.amr.cascade_screen import _bh

    keys = set(zip(chosen["downstream"], chosen["upstream"]))
    c = confirmation[[k in keys for k in zip(confirmation["downstream"], confirmation["upstream"])]].copy()
    c["q"] = np.nan
    for site, idx in c.groupby("site").groups.items():
        p = c.loc[idx, "p"].astype(float).to_numpy()
        c.loc[idx, "q"] = _bh(np.where(c.loc[idx, "withheld"].to_numpy(), np.nan, p))
    c["linked"] = _linked(c, q)
    per = c[c["linked"]].groupby(["downstream", "upstream"])["site"].agg(lambda x: ",".join(sorted(x))).rename("confirmation_sites")
    out = chosen.merge(per, on=["downstream", "upstream"], how="left")
    out["confirmation_sites"] = out["confirmation_sites"].fillna("")
    out["confirmed"] = out["confirmation_sites"].str.split(",").map(lambda s: len([x for x in s if x])) >= min_sites
    withheld = c.groupby(["downstream", "upstream"])["withheld"].sum().rename("confirmation_withheld_sites")
    return out.merge(withheld, on=["downstream", "upstream"], how="left")


def families(confirmed) -> list[Family]:
    """One family per downstream drug with at least one confirmed upstream drug."""
    out = []
    for d, g in confirmed[confirmed["confirmed"]].sort_values(["downstream", "rank"]).groupby("downstream", sort=True):
        out.append(Family(d, tuple(g["upstream"])))
    return out


def families_table(fams: Sequence[Family]):
    import pandas as pd

    return pd.DataFrame([{"index": i, "target": f.target, "slug": f.slug, "upstream": ";".join(f.upstream),
                          "nodes": ";".join(f.nodes)} for i, f in enumerate(fams)])


def read_families(path) -> list[Family]:
    import pandas as pd

    t = pd.read_csv(path)
    return [Family(r.target, tuple(r.upstream.split(";"))) for r in t.itertuples()]


def write_report(selection, confirmation, confirmed, out_dir, reference: Family | None = None, settings: dict | None = None,
                 stamp: str | None = None) -> Path:
    """selection.csv and confirmation.csv (the result link on each half; withheld estimates blank),
    choices.csv, families.csv and summary.md."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    selection.to_csv(out / "selection.csv", index=False)
    confirmation.to_csv(out / "confirmation.csv", index=False)
    confirmed.to_csv(out / "choices.csv", index=False)
    fams = families(confirmed)
    families_table(fams).to_csv(out / "families.csv", index=False)
    settings = settings or {}
    drugs = sorted(set(selection["downstream"]))
    L = ["# Upstream sets chosen from the cascade screen", "",
         "Patients are split into two fixed halves. The selection half chooses, for each downstream drug, up to "
         f"{settings.get('max_upstream', 4)} upstream drugs whose resistant result is linked to the downstream drug being reported "
         f"(q < {settings.get('q', 0.05)}, odds ratio above 1) at {settings.get('min_sites', 2)} hospitals or more. The confirmation half "
         "tests each chosen pair again on other patients. Associations in the laboratory's reporting process, not effects. "
         "Pairs with a cell below 11 are withheld.", "",
         *([stamp, ""] if stamp else []),
         f"{len(drugs)} downstream drugs; {confirmed['downstream'].nunique()} with a chosen upstream drug; {len(fams)} with a confirmed one.", "",
         "## Families", "", "| Downstream | Upstream (confirmed, in order) | Chosen but not confirmed |", "|---|---|---|"]
    for d in sorted(confirmed["downstream"].unique()):
        g = confirmed[confirmed["downstream"] == d].sort_values("rank")
        yes = ", ".join(f"{r.upstream} ({r.confirmation_sites})" for r in g[g["confirmed"]].itertuples())
        no = ", ".join(r.upstream for r in g[~g["confirmed"]].itertuples())
        L.append(f"| {d} | {yes or '-'} | {no or '-'} |")
    none = [d for d in drugs if d not in set(confirmed["downstream"])]
    L += ["", f"**No upstream drug chosen** ({len(none)}): " + (", ".join(none) if none else "none") + ".", ""]
    if reference is not None:
        g = confirmed[confirmed["downstream"] == reference.target]
        chosen = list(g.sort_values("rank")["upstream"])
        kept = list(g[g["confirmed"]].sort_values("rank")["upstream"])
        L += [f"## {reference.target}: the screen against the hand-chosen set", "",
              f"- hand-chosen: {', '.join(reference.upstream)}",
              f"- chosen on the selection half: {', '.join(chosen) or 'none'}",
              f"- confirmed: {', '.join(kept) or 'none'}", ""]
        sel = selection[(selection["downstream"] == reference.target) & selection["upstream"].isin(reference.upstream)]
        L += ["| Upstream | Hospital | Selection half: odds ratio, q |", "|---|---|---|"]
        for r in sel.sort_values(["upstream", "site"]).itertuples():
            v = "withheld" if r.withheld else (r.note if r.odds_ratio != r.odds_ratio or r.odds_ratio is None else
                                                f"{r.odds_ratio:.2f}, q " + ("< 1e-300" if r.q == 0 else f"= {r.q:.2g}"))
            L.append(f"| {r.upstream} | {r.site} | {v} |")
        L.append("")
    p = out / "summary.md"
    p.write_text("\n".join(L) + "\n")
    return p
