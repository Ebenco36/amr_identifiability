"""Combine site bundles: Mohan & Pearl's layers on the counts, per site and across sites.

For each model and target:
  tests       every testable statement of each family, per site and pooled (pooled tests add
              the site to the conditioning set, so sites are never compared with each other);
              Holm's correction within each family and scope
  estimates   every layer that recovers the target, per site, from the site's counts and
              bootstrap replicate counts; across sites, the site-size-weighted average of the
              site estimates (the prevalence over all sites' orders, assuming the graph holds in
              each site), with replicate b combining every site's replicate b
  sensitivity the self-masking tilt curve per site and across sites, the prior-weighted
              estimate, and the tipping point at which the estimate reaches the complete-case value
"""

from __future__ import annotations

import time
import zlib

import numpy as np

from mgraph_explorer.testing.counts import adjust, counts_test, stratified_table
from mgraph_explorer.estimation.prevalence import estimate_layers
from mgraph_explorer.partial.sensitivity import curve, prior_summary, tipping_point

from . import planning as planmod
from .site import load_bundle

ALL = "All sites"


def _rng(*parts) -> np.random.Generator:
    return np.random.default_rng([zlib.crc32("|".join(map(str, parts)).encode())])


def _tests(study, fams: dict, sites: list[dict], model: str, target: str, progress) -> dict:
    scopes = {s["site"]: s for s in sites}
    out = {}
    names = list(scopes) + ([ALL] if len(sites) > 1 else [])
    for scope in names:
        out[scope] = {}
        for fname, items in fams.items():
            results = []
            for i, it in enumerate(items):
                if not it.get("spec"):
                    results.append(None)
                    continue
                if scope == ALL:
                    import pandas as pd

                    parts = [s["queries"][it["query"]] for s in sites]
                    cells = pd.concat([p[0] for p in parts], ignore_index=True)
                    counts = np.concatenate([p[1] for p in parts])
                    label = np.concatenate([[k] * len(p[1]) for k, p in enumerate(parts)])
                    T = stratified_table(cells, counts, it["spec"], extra_strata=label)
                else:
                    cells, counts, _ = scopes[scope]["queries"][it["query"]]
                    T = stratified_table(cells, counts, it["spec"])
                res = counts_test(T, permutations=study.permutations, rng=_rng(study.seed, model, target, fname, i, scope))
                results.append(res)
            adjust(results, study.alpha)
            out[scope][fname] = results
        progress(f"{model} / {target}: tests in {scope}")
    return out


def _strip(d: dict) -> dict:
    return {k: v for k, v in d.items() if k != "draws"}


def _combine_estimates(site_est: dict, totals: dict, level: float) -> dict:
    """Site-size-weighted average of each method, replicate by replicate."""
    names = list(site_est)
    methods = list(site_est[names[0]]["estimates"])
    n = np.array([totals[s][0] for s in names])
    nb = np.array([totals[s][1] for s in names])            # sites x replicates
    out = {"n": float(n.sum()), "estimates": {}, "differences": [], "level": level, "bootstrap": nb.shape[1] if nb.ndim == 2 else 0,
           "notes": {}, "draws": {}}
    lo, hi = (1 - level) / 2, 1 - (1 - level) / 2
    for m in methods:
        vals = [site_est[s]["estimates"][m]["value"] for s in names]
        label = site_est[names[0]]["estimates"][m]["label"]
        if any(v is None for v in vals):
            out["estimates"][m] = {"label": label, "value": None, "interval": None,
                                   "note": "not defined in every site, so not combined", "undefined": None}
            continue
        point = float(np.dot(n, vals) / n.sum())
        D = np.array([site_est[s]["draws"].get(m, []) for s in names], dtype=float)
        ci = None
        if D.size and D.shape[1]:
            comb = (nb * D).sum(0) / nb.sum(0)
            out["draws"][m] = comb.tolist()
            ok = comb[np.isfinite(comb)]
            if len(ok) >= 0.95 * len(comb):
                ci = [float(np.quantile(ok, lo)), float(np.quantile(ok, hi))]
        out["estimates"][m] = {"label": label, "value": point, "interval": ci, "note": "", "undefined": None}
    keys = [k for k in out["draws"] if k != "complete_cases"]
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            d = np.asarray(out["draws"][a]) - np.asarray(out["draws"][b])
            ok = d[np.isfinite(d)]
            ci = [float(np.quantile(ok, lo)), float(np.quantile(ok, hi))] if len(ok) >= 0.95 * len(d) and len(d) else None
            out["differences"].append({"a": a, "b": b, "value": out["estimates"][a]["value"] - out["estimates"][b]["value"],
                                       "interval": ci, "agree": None if ci is None else bool(ci[0] <= 0 <= ci[1])})
    return out


def _combine_curves(curves: dict, totals: dict, level: float) -> dict | None:
    names = [s for s in curves if curves[s]]
    if not names or len(names) < len(curves):
        return None
    lam = curves[names[0]]["lambdas"]
    n = np.array([totals[s][0] for s in names])
    nb = np.array([totals[s][1] for s in names])
    routes = {curves[s].get("route") for s in names}
    if len(routes) > 1:
        return None   # sites tilted different formulas: their curves are not the same quantity
    out = {"lambdas": lam, "kinds": {}, "route": routes.pop()}
    lo, hi = (1 - level) / 2, 1 - (1 - level) / 2
    for kind in curves[names[0]]["kinds"]:
        V = np.array([[np.nan if v is None else v for v in curves[s]["kinds"][kind]["value"]] for s in names], dtype=float)
        point = (n[:, None] * V).sum(0) / n.sum()
        draws = None
        ints = None
        if all(curves[s]["kinds"][kind]["draws"] for s in names):
            D = np.array([curves[s]["kinds"][kind]["draws"] for s in names], dtype=float)   # sites x B x lambdas
            comb = (nb[:, :, None] * D).sum(0) / nb.sum(0)[:, None]
            draws = comb.tolist()
            ints = []
            for j in range(len(lam)):
                col = comb[:, j][np.isfinite(comb[:, j])]
                ints.append([float(np.quantile(col, lo)), float(np.quantile(col, hi))] if len(col) >= 0.95 * len(comb) else None)
        out["kinds"][kind] = {"value": [None if not np.isfinite(v) else float(v) for v in point], "interval": ints, "draws": draws}
    return out


def _curve_view(c: dict | None) -> dict | None:
    if not c:
        return None
    return {"lambdas": c["lambdas"], "route": c.get("route"),
            "kinds": {k: {kk: vv for kk, vv in v.items() if kk != "draws"} for k, v in c["kinds"].items()}}


def combine(study, bundle_paths, progress=print) -> dict:
    plan = planmod.read(study.out)
    if plan["study_digest"] != study.digest():
        raise ValueError("the plan was made with different study settings; run `amr-mdag pipeline plan` again")
    sites = [load_bundle(p, plan) for p in bundle_paths]
    if len({s["site"] for s in sites}) != len(sites):
        raise ValueError("two bundles come from the same site")
    started = time.time()
    results = {"study": study.as_dict(), "study_digest": study.digest(), "plan_digest": plan["digest"],
               "sites": {s["site"]: s["manifest"] for s in sites}, "evidence": plan.get("evidence"), "models": {}}
    for model, entry in plan["models"].items():
        results["models"][model] = {"dagitty": entry["dagitty"], "latent": entry["latent"], "targets": {}}
        for target, t in entry["targets"].items():
            if "error" in t:
                results["models"][model]["targets"][target] = t
                continue
            g = planmod.graph_of(plan, model)
            lay, fams = t["layers"], t["families"]
            tests = _tests(study, fams, sites, model, target, progress)
            est, curves, totals = {}, {}, {}
            for s in sites:
                cells, counts, reps = s["queries"][t["estimation_query"]]
                totals[s["site"]] = (float(counts.sum()), reps.sum(1) if reps is not None else np.zeros(0))
                e = estimate_layers(g, cells, target, lay, weights=counts, replicates=reps)
                est[s["site"]] = e
                curves[s["site"]] = curve(cells, target, lay, study.lambdas, weights=counts, replicates=reps, graph=g)
                progress(f"{model} / {target}: estimates in {s['site']}")
            scopes = {}
            for s in sites:
                name = s["site"]
                scopes[name] = {"tests": tests[name], "estimates": _strip(est[name]), "sensitivity": curves[name]}
            if len(sites) > 1:
                scopes[ALL] = {"tests": tests[ALL], "estimates": _combine_estimates(est, totals, 0.95),
                               "sensitivity": _combine_curves(curves, totals, 0.95)}
                scopes[ALL]["estimates"] = _strip(scopes[ALL]["estimates"])
            for name, sc in scopes.items():
                c = sc["sensitivity"]
                cc = sc["estimates"]["estimates"].get("complete_cases", {}).get("value")
                sc["prior"] = prior_summary(c, study.prior, "logistic", seed=study.seed) if c else None
                sc["tipping_point"] = tipping_point(c, cc, "logistic") if c and cc is not None else None
                sc["sensitivity"] = _curve_view(c)
            results["models"][model]["targets"][target] = {"layers": lay, "families": fams, "scopes": scopes}
    results["seconds"] = round(time.time() - started, 1)
    return results
