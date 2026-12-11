#!/usr/bin/env python3
"""Check the meropenem pipeline end to end on simulated data with a known truth.

The data come from amr.synthetic: tables in the exact recovery-input format, generated from the
meropenem m-graphs with every model switch known. The real pipeline runs on them unchanged, and each
claim it makes is checked against the truth:

    coding       the three upstream states, triggers and the target's coding match the hidden values
    periods      the data-derived first routine year is the planted one
    bounds       the worst-case bounds always contain the true prevalence of the sample
    estimates    under the model that generated the data: bias near zero, 95% intervals cover
    refusals     where the formula is not verified (ECUH and UTSW, primary), only bounds are given
    assumptions  the restricted estimate is right when N does not affect reporting, and moves when it does
    pooling      the pooled estimate covers the pooled truth
    families     the same checks for other downstream drugs: 1, 4 and 6 upstream drugs, rare and common
    disclosure   no count below 11 is shown or can be derived by subtraction from the saved tables
    stability    the same input gives the same output; renamed columns give the same answer

    .venv/bin/python scripts/validate_meropenem_pipeline.py --reps 200 --out docs/meropenem_pipeline_validation.md

Exits 1 if any check fails. Simulated data only: nothing here reads patient data.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from amr_identifiability.amr import meropenem as M  # noqa: E402
from amr_identifiability.amr import meropenem_estimation as E  # noqa: E402
from amr_identifiability.amr.family import MEROPENEM, Family  # noqa: E402
from amr_identifiability.amr.synthetic import Scenario, simulate  # noqa: E402

SITES = M.SITES
PERIODS = ("routine", "selective", "all")

# Other downstream drugs, by the number of upstream drugs that may gate their testing. The drugs only
# name the columns: the simulator gives every family the same structure, so what varies is the size of
# the history the estimator conditions on, and the prevalence.
FAMILIES = {
    "1 upstream (ertapenem <- cefepime)": Family("ertapenem", ("cefepime",)),
    "4 upstream (amikacin <- gentamicin, tobramycin, aztreonam, levofloxacin)": Family("amikacin", ("gentamicin", "tobramycin", "aztreonam", "levofloxacin")),
    "6 upstream (imipenem <- ceftriaxone, cefazolin, cefepime, ceftazidime, ertapenem, piperacillin/tazobactam)":
        Family("imipenem", ("ceftriaxone", "cefazolin", "cefepime", "ceftazidime", "ertapenem", "piperacillin/tazobactam")),
}
FAMILY_PREVALENCES = {"rare (2%)": 0.02, "common (15%)": 0.15}
FAMILY_COMBOS = ([("stanford", "M1", "primary", p) for p in PERIODS]
                 + [(s, "M1", "restricted", p) for s in SITES if s != "stanford" for p in PERIODS])


# ---------------------------------------------------------------------- one replicate


def supported_truth(frame, risk, site, model, period, starts, family: Family = MEROPENEM):
    """The true prevalence of the population the point estimate describes: episodes inside the
    support (complete-covariate records reweighted to every eligible episode), each period counted
    by its eligible episodes inside the support, exactly as estimate_site combines them."""
    rows = frame[frame["hospital"] == site]
    parts = []
    for name in (("routine", "selective") if period == "all" else (period,)):
        r = rows[E._period_mask(rows, starts[site], name)]
        if not len(r):
            continue
        if not (r["R_P"] == 0).any():
            parts.append((len(r), 1.0, 0.0))
            continue
        a, wa, ap, pi_m, sup, _ = E._weights(r, site, M.adjustment(model), "interactions", 0.01, None, "history", family=family)
        use = (a["R_Y"].to_numpy() == 0) & sup
        if not use.any():
            parts.append((len(r), 1.0, 0.0))
            continue
        mass, rk = wa * ap, risk.loc[a.index].to_numpy()
        parts.append((len(r), float(mass[~sup].sum() / mass.sum()), float((mass[sup] * rk[sup]).sum() / mass[sup].sum())))
    total = sum(p[0] for p in parts)
    cover = [p[0] / total * (1 - p[1]) for p in parts]
    return sum(c * p[2] for c, p in zip(cover, parts)) / sum(cover) if sum(cover) > 0 else None


def replicate(args):
    """Simulate one table and run the estimates the checks need. Returns plain numbers only."""
    scenario, seed, combos = args
    table, truth = simulate(scenario, seed)
    family = scenario.family
    frame = E.prepare(table, family=family)
    risk = pd.Series(truth.hidden.set_index("encounter_id").loc[table["encounter_id"], "target_risk"].to_numpy(), index=table.index)
    out = {"seed": seed, "estimates": [], "bounds": [], "starts": {}, "n": {}}
    cache = {}
    for site in SITES:
        rows = frame[frame["hospital"] == site]
        out["starts"][site] = E.routine_start(rows)
        for period in PERIODS:
            mask = E._period_mask(rows, scenario.sites[site].routine_start, period)
            x = rows[mask]
            b = E.worst_case(x)
            out["bounds"].append({"site": site, "period": period, "low": b["low"], "high": b["high"],
                                  "sample": truth.prevalence(site, period, "sample"), "n": int(len(x))})
            out["n"][(site, period)] = int(len(x))
    starts = {s: scenario.sites[s].routine_start for s in SITES}
    for site, model, spec, period in combos:
        r = E.estimate_site(frame, site, model, spec, period=period, routine_starts=starts, _cache=cache, family=family)
        out["estimates"].append({"site": site, "model": model, "spec": spec, "period": period, "status": r.status, "theta": r.theta,
                                 "ci_low": r.ci_low, "ci_high": r.ci_high, "whole_low": r.whole_population_low,
                                 "whole_high": r.whole_population_high, "outside": r.outside_support, "events": r.events_used,
                                 "n_resistant": r.n_resistant, "n_eligible": r.n_eligible, "truth": truth.prevalence(site, period),
                                 "truth_supported": supported_truth(frame, risk, site, model, period, starts, family) if r.status == "point estimate" else None,
                                 "flags": r.flags})
    # the pooled estimate, for every model and specification asked about in all three hospitals
    by = {}
    for e in out["estimates"]:
        by.setdefault((e["model"], e["spec"], e["period"]), []).append(e)
    out["pooled"] = []
    for (model, spec, period), es in by.items():
        if {e["site"] for e in es} == set(SITES):
            results = [E.estimate_site(frame, e["site"], model, spec, period=period, routine_starts=starts, _cache=cache, family=family) for e in es]
            p = E.pooled(results)
            n = {e["site"]: e["n_eligible"] for e in es}
            pooled_truth = sum(n[e["site"]] * e["truth"] for e in es) / sum(n.values())
            supported = None
            if p["status"] == "point estimate":
                supported = sum(n[e["site"]] * e["truth_supported"] for e in es) / sum(n.values())
            out["pooled"].append({"model": model, "spec": spec, "period": period, "status": p["status"], "theta": p["theta"],
                                  "ci_low": p["ci_low"], "ci_high": p["ci_high"], "whole_low": p["whole_population_low"],
                                  "whole_high": p["whole_population_high"], "outside": None, "truth": pooled_truth, "truth_supported": supported})
    return out


def monte_carlo(scenario, reps, combos, seed0, workers):
    jobs = [(scenario, seed0 + i, combos) for i in range(reps)]
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            return list(pool.map(replicate, jobs, chunksize=max(1, reps // (4 * workers))))
    return [replicate(j) for j in jobs]


def summarise(runs, key=("site", "model", "spec", "period"), field="estimates"):
    rows = pd.DataFrame([dict(e) for r in runs for e in r[field]])
    out = []
    for k, g in rows.groupby(list(key), sort=False):
        est = g[g["status"] == "point estimate"]
        truth = float(g["truth"].mean())
        row = dict(zip(key, k if isinstance(k, tuple) else (k,)))
        row.update({"reps": len(g), "estimates": len(est), "truth": truth})
        if len(est):
            # the point estimate and its interval describe the supported population; the whole-population
            # interval describes every eligible episode
            theta, ts = est["theta"].astype(float), est["truth_supported"].astype(float)
            err = theta - ts
            row.update({"truth_supported": float(ts.mean()), "mean": float(theta.mean()), "bias": float(err.mean()),
                        "mc_se": float(err.std(ddof=1) / np.sqrt(len(err))) if len(err) > 1 else np.nan,
                        "relative_bias": float(err.mean() / ts.mean()), "coverage": float(((est["ci_low"] <= ts) & (ts <= est["ci_high"])).mean()),
                        "whole_coverage": float(((est["whole_low"] <= truth) & (truth <= est["whole_high"])).mean()),
                        "outside": float(est["outside"].astype(float).mean()) if est["outside"].notna().any() else np.nan})
        out.append(row)
    return pd.DataFrame(out)


# ---------------------------------------------------------------------- single-table checks


def check_coding(scenario, seed=7):
    """prepare() against the simulator's hidden values: no state merged, no trigger from a missing result."""
    table, truth = simulate(scenario, seed)
    f = E.prepare(table)
    h = truth.hidden.set_index("encounter_id").loc[table.loc[f.index, "encounter_id"].to_numpy()]
    problems = []
    rec = h["target_reported"].to_numpy()
    if not np.array_equal(f["R_Y"].to_numpy(), (~rec).astype(int)):
        problems.append("target indicator")
    if not np.array_equal(f["Y"].to_numpy(), (rec & (h["target_resistant"].to_numpy() == 1)).astype(int)):
        problems.append("target value: resistant only where reported and R")
    for node in M.UPSTREAM:
        el, rp, res = h[f"{node}_eligible"].to_numpy() == 1, h[f"{node}_reported"].to_numpy(), h[f"{node}_resistant"].to_numpy() == 1
        state = f[f"state_{node}"].to_numpy()
        expected = np.where(~el, E.INELIGIBLE, np.where(~rp, E.MISSING, np.where(res, E.RESISTANT, E.NOT_RESISTANT)))
        if not np.array_equal(state, expected):
            problems.append(f"{node} state")
        if not np.array_equal(f[f"L_{node}"].to_numpy(), (el & rp & res).astype(int)):
            problems.append(f"{node} trigger")
    counts = {s: int((f["hospital"] == s).sum()) for s in SITES}
    return problems, counts


def check_disclosure(scenario, seeds):
    """Run the whole analysis and report; then attack the saved tables."""
    failures, cells_checked, small_seen = [], 0, 0
    for seed in seeds:
        table, truth = simulate(scenario, seed)
        frame = E.prepare(table)
        audit = E.validate_contract(table)
        analysis = E.analyse(frame)
        true_counts = {(r.site, r.period): r.n_resistant for r in analysis["results"]}
        with tempfile.TemporaryDirectory() as tmp:
            E.write_report(analysis, audit, tmp)
            rows = pd.read_csv(Path(tmp) / "site_results.csv", dtype=str)
            periods = pd.read_csv(Path(tmp) / "period_summary.csv", dtype=str)
            text = (Path(tmp) / "summary.md").read_text()
        published = {}
        for _, r in rows.iterrows():
            v = r["n_resistant"]
            published.setdefault((r["site"], r["period"]), set()).add(v)
        for _, r in periods.iterrows():
            published.setdefault((r["site"], r["period"]), set()).add(r["n_resistant"])
        exact = {}
        for cell, values in published.items():
            cells_checked += 1
            nums = {v for v in values if v not in ("<11", ">=11")}
            true = true_counts.get(cell)
            if true is not None and 0 < true < 11:
                small_seen += 1
                if nums:
                    failures.append(f"seed {seed}: {cell} shows the small count {nums}")
            if nums:
                exact[cell] = int(next(iter(nums)))
        for _, r in rows.iterrows():
            true = true_counts[(r["site"], r["period"])]
            if 0 < true < 11 and isinstance(r["theta"], str) and r["theta"] not in ("", "nan"):
                failures.append(f"seed {seed}: an estimate is shown for a cell with fewer than 11 resistant results")
        # subtraction: a line (a hospital's periods, or a period's hospitals with the pooled total) in
        # which every cell but one is exact gives the last one away
        total = int(audit[E.TARGET_FIELD]["recorded_R"])
        known = dict(exact)
        known[("pooled", "all")] = total
        lines = [[(s, p) for p in PERIODS] for s in SITES] + [[(s, p) for s in SITES] + [("pooled", p)] for p in PERIODS]
        for line in lines:
            unknown = [c for c in line if c not in known and c[0] != "pooled" or (c[0] == "pooled" and c not in known)]
            present = [c for c in line if c in true_counts or c[0] == "pooled"]
            if len(unknown) == 1 and unknown[0] in true_counts:
                c = unknown[0]
                if 0 < true_counts[c] < 11:
                    failures.append(f"seed {seed}: {c} can be derived by subtraction")
        for word in ("patient", "encounter"):
            if word + "_id" in text:
                failures.append(f"seed {seed}: identifiers in the summary")
        _ = present
    return failures, cells_checked, small_seen


def check_stability(scenario, seed=3):
    table, _ = simulate(scenario, seed)
    a = E.analyse(E.prepare(table))
    b = E.analyse(E.prepare(table.sample(frac=1, random_state=1).reset_index(drop=True)))
    key = lambda r: (r.site, r.model, r.specification, r.period)  # noqa: E731
    da = {key(r): (r.status, r.theta, r.ci_low, r.ci_high, r.bound_low, r.bound_high) for r in a["results"]}
    db = {key(r): (r.status, r.theta, r.ci_low, r.ci_high, r.bound_low, r.bound_high) for r in b["results"]}
    diffs = []
    for k in da:
        x, y = da[k], db[k]
        for u, v in zip(x, y):
            if (u is None) != (v is None) or (isinstance(u, float) and abs(u - v) > 1e-9 * max(1, abs(u))) or (isinstance(u, str) and u != v):
                diffs.append(k)
                break
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "renamed.csv"
        rename = {"meropenem": "MEM_result", "culture_year": "year", "prior_nursing_365d": "nursing"}
        table.rename(columns=rename).to_csv(path, index=False)
        loaded = E.load_table(path, columns=rename)
        c = E.analyse(E.prepare(loaded))
    dc = {key(r): (r.status, r.theta) for r in c["results"]}
    renamed = [k for k in da if dc[k][0] != da[k][0] or (da[k][1] is not None and abs(dc[k][1] - da[k][1]) > 1e-9)]
    return diffs, renamed, len(da)


# ---------------------------------------------------------------------- the report


def fmt(x, pct=True, digits=3):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return ""
    return f"{100 * x:.{digits}f}" if pct else f"{x:.{digits}f}"


def table_md(df, cols, names):
    lines = ["| " + " | ".join(names) + " |", "|" + "---|" * len(names)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return lines


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "meropenem_pipeline_validation.md")
    args = ap.parse_args(argv)
    t0 = time.time()
    checks, sections = [], []

    def record(name, ok, detail):
        checks.append((name, ok, detail))
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}", flush=True)

    # coding and periods
    problems, counts = check_coding(Scenario(prevalence=0.02))
    record("Coding: states, triggers and target match the hidden values", not problems, "exact" if not problems else "; ".join(problems))

    M1_COMBOS = [(s, "M1", "primary", p) for s in SITES for p in PERIODS] + [(s, "M1", "restricted", p) for s in SITES for p in PERIODS]
    sets = {}
    for label, sc in (("common (2%)", Scenario(prevalence=0.02)), ("rare (0.05%)", Scenario(prevalence=0.0005))):
        sets[label] = (sc, monte_carlo(sc, args.reps, M1_COMBOS, 1000, args.workers))
        print(f"{label}: {args.reps} replicates done at {time.time() - t0:.0f} s", flush=True)

    starts_ok = all(r["starts"][s] == sc.sites[s].routine_start for sc, runs in sets.values() for r in runs for s in SITES)
    record("Periods: the data-derived first routine year is the planted one", starts_ok, f"{2 * args.reps * 3} hospital-tables")
    bad = sum(not (b["low"] - 1e-12 <= b["sample"] <= b["high"] + 1e-12) for _, runs in sets.values() for r in runs for b in r["bounds"])
    total = sum(len(r["bounds"]) for _, runs in sets.values() for r in runs)
    record("Bounds: worst-case bounds contain the sample's true prevalence", bad == 0, f"{total - bad} of {total}")

    # estimates under the model that generated the data
    est_rows = []
    for label, (sc, runs) in sets.items():
        s = summarise(runs)
        s.insert(0, "scenario", label)
        est_rows.append(s)
    est = pd.concat(est_rows, ignore_index=True)
    stanford = est[(est["site"] == "stanford") & (est["spec"] == "primary")]
    for _, r in stanford.iterrows():
        tol = max(3 * r["mc_se"], 0.05 * r["truth_supported"])
        record(f"Estimate, Stanford M1, {r['period']}, {r['scenario']}: unbiased", abs(r["bias"]) <= tol,
               f"bias {fmt(r['bias'])} pp (tolerance {fmt(tol)}), relative {100 * r['relative_bias']:.1f}%")
        record(f"Interval, Stanford M1, {r['period']}, {r['scenario']}: covers 95%", r["coverage"] >= 0.92, f"coverage {100 * r['coverage']:.1f}%")
        record(f"Whole-population interval, Stanford M1, {r['period']}, {r['scenario']}", r["whole_coverage"] >= 0.95,
               f"coverage {100 * r['whole_coverage']:.1f}%, mean share outside the support {100 * r['outside']:.2f}%")
    refusals = est[(est["site"] != "stanford") & (est["spec"] == "primary")]
    record("Refusal: ECUH and UTSW primary give bounds only (N unmeasured)", (refusals["estimates"] == 0).all(),
           f"{int(refusals['reps'].sum())} analyses, {int(refusals['estimates'].sum())} point estimates")
    restricted = est[(est["site"] != "stanford") & (est["spec"] == "restricted") & (est["scenario"] == "common (2%)")]
    for _, r in restricted.iterrows():
        tol = max(3 * r["mc_se"], 0.05 * r["truth_supported"])
        record(f"Restricted M1, {r['site']}, {r['period']}: right when N does not affect reporting",
               abs(r["bias"]) <= tol and r["coverage"] >= 0.92, f"bias {fmt(r['bias'])} pp, coverage {100 * r['coverage']:.1f}%")

    pooled = pd.concat([summarise(runs, key=("model", "spec", "period"), field="pooled").assign(scenario=label) for label, (sc, runs) in sets.items()])
    for _, r in pooled[pooled["spec"] == "restricted"].iterrows():
        record(f"Pooled restricted M1, {r['period']}, {r['scenario']}: unbiased and covers",
               r["coverage"] >= 0.92 and r["whole_coverage"] >= 0.95 and abs(r["bias"]) <= max(3 * r["mc_se"], 0.05 * r["truth_supported"]),
               f"bias {fmt(r['bias'])} pp, coverage {100 * r['coverage']:.1f}%, whole-population coverage {100 * r['whole_coverage']:.1f}%")

    # what the assumptions buy: data where N drives reporting, and data that break M1
    reps_small = max(40, args.reps // 2)
    probes = {}
    for label, sc, combos in (("N -> R_YM present (log-odds 1.5)", Scenario(prevalence=0.02, nursing_on_reporting=1.5), [(s, "M1", "restricted", "selective") for s in SITES]),
                              ("M3: self-masking (log-odds 2)", Scenario(prevalence=0.02, mechanism="M3"), [("stanford", "M1", "primary", p) for p in ("selective", "all")]),
                              ("M2: unmeasured selection (log-odds 2)", Scenario(prevalence=0.02, mechanism="M2"), [("stanford", "M1", "primary", p) for p in ("selective", "all")]),
                              ("M1 data, M0 analysis (gate ignored)", Scenario(prevalence=0.02), [("stanford", "M0", "primary", "selective"), ("stanford", "M_base", "primary", "selective")])):
        runs = monte_carlo(sc, reps_small, combos, 5000, args.workers)
        s = summarise(runs)
        s.insert(0, "data", label)
        probes[label] = s
        bad = sum(not (b["low"] - 1e-12 <= b["sample"] <= b["high"] + 1e-12) for r in runs for b in r["bounds"])
        record(f"Bounds hold when the analysis model is wrong: {label}", bad == 0, f"{sum(len(r['bounds']) for r in runs)} checks")
    probe = pd.concat(probes.values(), ignore_index=True)

    # other downstream drugs: the estimator conditions on each family's own upstream history
    fam_rows = []
    for (fname, family), (plabel, prev) in itertools.product(FAMILIES.items(), FAMILY_PREVALENCES.items()):
        sc = Scenario(prevalence=prev, family=family)
        runs = monte_carlo(sc, args.reps, FAMILY_COMBOS, 9000, args.workers)
        s = summarise(runs)
        s.insert(0, "prevalence", plabel)
        s.insert(0, "family", fname.split(" (")[0])
        fam_rows.append(s)
        short = f"{fname.split(' (')[0]}, {plabel}"
        for group, rows in (("Stanford M1", s[s["spec"] == "primary"]), ("restricted M1 at ECUH and UTSW", s[s["spec"] == "restricted"])):
            tol = np.maximum(3 * rows["mc_se"], 0.05 * rows["truth_supported"])
            ok = bool((rows["estimates"] == rows["reps"]).all() and (rows["bias"].abs() <= tol).all() and (rows["coverage"] >= 0.92).all())
            worst = rows.assign(z=rows["bias"].abs() / tol).sort_values("z").iloc[-1]
            record(f"Family {short}: {group} unbiased and covers 95%", ok,
                   f"{len(rows)} hospital-periods; largest bias {100 * worst['relative_bias']:+.1f}% ({worst['site']}, {worst['period']}; "
                   f"{worst['z']:.2f} of the tolerance); coverage {100 * rows['coverage'].min():.1f}-{100 * rows['coverage'].max():.1f}%")
        print(f"family {short}: {args.reps} replicates done at {time.time() - t0:.0f} s", flush=True)
    fam = pd.concat(fam_rows, ignore_index=True)

    failures, cells, small = check_disclosure(Scenario(prevalence=0.0004), seeds=range(20, 20 + max(6, args.reps // 20)))
    record("Disclosure: no count below 11 shown, none derivable by subtraction", not failures,
           f"{cells} published cells, {small} with fewer than 11 resistant results" + ("; " + "; ".join(failures[:3]) if failures else ""))
    diffs, renamed, n = check_stability(Scenario(prevalence=0.02))
    record("Stability: row order does not change any result", not diffs, f"{n} results compared")
    record("Stability: renamed columns through load_table give the same results", not renamed, f"{n} results compared")

    passed = all(ok for _, ok, _ in checks)
    # report
    lines = ["# Meropenem pipeline: validation on simulated data", "",
             f"{len(checks)} checks, {sum(ok for _, ok, _ in checks)} passed. {args.reps} replicates per main scenario; "
             f"{time.time() - t0:.0f} s. Rebuild with `.venv/bin/python scripts/validate_meropenem_pipeline.py --reps {args.reps}`.", "",
             "The data are simulated (`amr_identifiability.amr.synthetic`) in the exact recovery-input format, from the meropenem "
             "m-graphs with every model switch known: three hospitals with their testing periods, patients with repeat episodes and a "
             "shared frailty, four upstream drugs whose recorded resistance gates meropenem testing, missing covariates linked to the "
             "upstream history, and N recorded at Stanford only. The real pipeline runs on them unchanged. No patient data are used.", "",
             "## Checks", "", "| Check | Result | Detail |", "|---|---|---|"]
    lines += [f"| {name} | {'pass' if ok else '**FAIL**'} | {detail} |" for name, ok, detail in checks]
    show = est.copy()
    for c in ("truth", "truth_supported", "mean", "bias"):
        show[c] = show[c].map(lambda v: fmt(v))
    for c in ("coverage", "whole_coverage", "outside", "relative_bias"):
        show[c] = show[c].map(lambda v: "" if pd.isna(v) else f"{100 * v:.1f}")
    lines += ["", "## Estimates under the model that generated the data (M1)", "",
              "Percentages. The point estimate describes the episodes inside the testing support, so its bias and coverage are "
              "measured against their true prevalence (supported truth). The whole-population 95% interval is measured against "
              "every eligible episode (whole truth).", ""]
    lines += table_md(show, ["scenario", "site", "spec", "period", "estimates", "truth_supported", "mean", "bias", "relative_bias", "coverage", "truth", "whole_coverage", "outside"],
                      ["Scenario", "Hospital", "Specification", "Period", "Estimates", "Supported truth %", "Mean %", "Bias (pp)", "Relative bias %",
                       "Coverage %", "Whole truth %", "Whole-pop. coverage %", "Outside support %"])
    show = probe.copy()
    for c in ("truth_supported", "mean", "bias"):
        show[c] = show[c].map(lambda v: fmt(v))
    for c in ("coverage", "relative_bias"):
        show[c] = show[c].map(lambda v: "" if pd.isna(v) else f"{100 * v:.1f}")
    lines += ["", "## When the analysis model is wrong", "",
              "Not pass/fail: these show what each assumption is worth. The worst-case bounds hold in every case (checks above).", ""]
    lines += table_md(show, ["data", "site", "model", "spec", "period", "estimates", "truth_supported", "mean", "bias", "relative_bias", "coverage"],
                      ["Data", "Hospital", "Analysis model", "Specification", "Period", "Estimates", "Supported truth %", "Mean %", "Bias (pp)", "Relative bias %", "Coverage %"])
    show = fam.copy()
    for c in ("truth_supported", "mean", "bias", "truth"):
        show[c] = show[c].map(lambda v: fmt(v))
    for c in ("coverage", "whole_coverage", "relative_bias", "outside"):
        show[c] = show[c].map(lambda v: "" if pd.isna(v) else f"{100 * v:.1f}")
    lines += ["", "## Other downstream drugs", "",
              "The same pipeline for downstream drugs with 1, 4 and 6 upstream drugs, at a rare and a common prevalence. Data from M1 with "
              "N not affecting reporting, so the restricted model is correctly specified at ECUH and UTSW. "
              + "; ".join(f"{k.split(' (')[0]}: {k.split(' (')[1].rstrip(')')}" for k in FAMILIES) + ".", ""]
    lines += table_md(show, ["family", "prevalence", "site", "spec", "period", "estimates", "truth_supported", "mean", "bias", "relative_bias", "coverage", "truth", "whole_coverage", "outside"],
                      ["Family", "Prevalence", "Hospital", "Specification", "Period", "Estimates", "Supported truth %", "Mean %", "Bias (pp)", "Relative bias %",
                       "Coverage %", "Whole truth %", "Whole-pop. coverage %", "Outside support %"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines) + "\n")
    print(f"wrote {args.out} ({'all checks passed' if passed else 'SOME CHECKS FAILED'})")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
