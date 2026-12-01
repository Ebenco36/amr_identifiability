"""Layer 2 commands: choose each downstream drug's upstream set from the cascade screen, run the six
models for every family, and combine.

    amr-mdag cascade-families     choose upstream sets on one half of patients, confirm on the other
    amr-mdag family-analysis      prevalence, bounds, sensitivity and identification for a family
                                  (--index for one HPC array task, or every family)
    amr-mdag family-combine       one overview across families
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np



def _cascade_families(args: argparse.Namespace) -> int:
    from amr_identifiability.amr import analysis_config as AC
    from amr_identifiability.amr import cascade_screen as C
    from amr_identifiability.amr import family_selection as F
    from amr_identifiability.amr.family import MEROPENEM

    cfg = AC.apply(args, {"outcomes": "outcomes", "context": "recovery"})
    states = C.load_states(args.outcomes, args.context, sites=args.site, intermediate=args.intermediate, columns=dict(cfg.columns))
    selection, confirmation = F.split_screens(states, strata=args.strata, small_cell=args.small_cell)
    chosen = F.choose(selection, max_upstream=args.max_upstream, min_sites=args.min_sites, q=args.q)
    confirmed = F.confirm(chosen, confirmation, min_sites=args.min_sites, q=args.q)
    path = F.write_report(selection, confirmation, confirmed, args.out, reference=MEROPENEM,
                          settings={"max_upstream": args.max_upstream, "min_sites": args.min_sites, "q": args.q}, stamp=cfg.stamp())
    fams = F.families(confirmed)
    print(f"{len(fams)} families: " + "; ".join(f.describe() for f in fams))
    print(f"wrote {path} and {args.out / 'families.csv'}")
    return 0


def _resolve_families(args, cfg=None):
    from amr_identifiability.amr import family_selection as F
    from amr_identifiability.amr.family import Family

    with_cfg = (lambda f: cfg.family(f)) if cfg is not None else (lambda f: f)  # noqa: E731
    if args.target:
        if not args.upstream:
            raise SystemExit("--target needs --upstream")
        return [with_cfg(Family(args.target, tuple(args.upstream)))]
    fams = [with_cfg(f) for f in F.read_families(args.families)]
    index = args.index
    if index is None and os.environ.get("SLURM_ARRAY_TASK_ID") is not None and not args.all:
        task = int(os.environ["SLURM_ARRAY_TASK_ID"])
        if task >= len(fams):              # the array is sized for every drug; fewer have a family
            print(f"array task {task}: only {len(fams)} families, nothing to do")
            return []
        index = [task]
    if index is None:
        return fams
    bad = [i for i in index if not 0 <= i < len(fams)]
    if bad:
        raise SystemExit(f"--index out of range 0..{len(fams) - 1}: {bad}")
    return [fams[i] for i in index]


def _family_analysis(args: argparse.Namespace) -> int:
    import pandas as pd

    from amr_identifiability.amr import analysis_config as AC
    from amr_identifiability.amr import family_selection as F
    from amr_identifiability.amr import meropenem_estimation as E

    cfg = AC.apply(args, {"input": "wide"})
    test_half = args.test_half or ("all" if args.target else "confirmation")
    for fam in _resolve_families(args, cfg):
        out = args.out / fam.slug
        done = out / "family.json"
        if AC.is_current(done, cfg) and not args.force:
            done_tests = {k.split(":")[0] for k in json.loads(done.read_text()).get("tests", {})}
            if set(args.tests) <= done_tests:
                print(f"exists, skipped: {out}")
                continue
        out.mkdir(parents=True, exist_ok=True)
        table = E.load_table(args.input, columns=dict(cfg.columns) or None, family=fam)
        audit = E.validate_contract(table, fam)
        frame = E.prepare(table, intermediate=args.intermediate, family=fam)
        analysis = E.analyse(frame, propensity=args.propensity, covariate_weights=args.covariate_weights, family=fam,
                             routine_starts=dict(cfg.routine_start) or None)
        E.write_report(analysis, audit, out, small_cell=args.small_cell, stamp=cfg.stamp())
        sites = [s for s in E.M.SITES if (frame["hospital"] == s).any()]
        E.identification_table(sites=sites, family=fam).to_csv(out / "identification.csv", index=False)
        tested = {}
        testing = table
        if args.tests and test_half == "confirmation":
            # the upstream set was chosen on the selection half; test the models on the other patients only
            half = np.zeros(len(table), dtype=int)
            for site in sites:
                at = (table["hospital"] == site).to_numpy()
                half[at] = F.patient_half(site, table.loc[at, "patient_id"].to_numpy())
            testing = table[half == 1]
        for rev in args.tests:
            parts = []
            for site in sites:
                g, _, _ = E.graph_frame(testing, site, fam, args.intermediate)
                if len(g) < args.min_test_episodes:
                    tested[f"{rev}:{site}"] = f"skipped: fewer than {args.min_test_episodes} episodes eligible for every drug"
                    continue
                t = E.graph_tests(testing, sites=[site], revision=rev, family=fam, intermediate=args.intermediate)
                if not len(t):      # the revision's arrows leave no independence or Verma constraint to test
                    tested[f"{rev}:{site}"] = "no testable claims"
                    continue
                parts.append(t)
                tested[f"{rev}:{site}"] = "tested"
            if parts:
                t = pd.concat(parts, ignore_index=True)
                t.to_csv(out / f"graph_tests_{rev}.csv", index=False)
                E.tests_summary(t).to_csv(out / f"tests_summary_{rev}.csv")
        info = {"target": fam.target, "upstream": list(fam.upstream), "nodes": list(fam.nodes), "sites": sites,
                "starts": {k: v for k, v in analysis["starts"].items()}, "tests": tested,
                "test_half": test_half if args.tests else None, "config": cfg.fingerprint,
                "left_out": [list(d) for d in fam.drop],
                "covariate_weights": args.covariate_weights, "intermediate": args.intermediate}
        tmp = done.with_suffix(".tmp")
        tmp.write_text(json.dumps(info, indent=1))
        tmp.replace(done)                     # the family is complete only once this exists
        print(f"wrote {out}: {fam.describe()}")
    return 0


def _value(x):
    """A public value read back from CSV: a number, a "<a" limit, or nothing."""
    if x is None or (isinstance(x, float) and x != x) or x == "":
        return None
    if isinstance(x, str) and x.startswith("<"):
        return x
    return float(x)


KINDS = ("covariate missingness", "drug results", "drug-result missingness", "Verma constraint", "context")


def _family_combine(args: argparse.Namespace) -> int:
    import pandas as pd

    from amr_identifiability.amr import analysis_config as AC
    from amr_identifiability.amr import meropenem_estimation as E
    from amr_identifiability.amr.family import MEROPENEM

    cfg = AC.apply(args, {"input": "wide"})            # the families' input is part of their configuration
    rows, ident, tests = [], [], []
    listed = None
    if args.families and Path(args.families).exists():
        from amr_identifiability.amr import family_selection as F

        listed = {f.slug for f in F.read_families(args.families)}
    for done in sorted(args.out.glob("*/family.json")):
        if listed is not None and done.parent.name not in listed:
            print(f"left out, not in {args.families}: {done.parent.name}")
            continue
        if not AC.is_current(done, cfg):
            print(f"left out, made under another configuration: {done.parent.name} (rerun family-analysis)")
            continue
        info = json.loads(done.read_text())
        folder = done.parent
        res = pd.read_csv(folder / "site_results.csv", dtype=str, keep_default_na=False)
        idt = pd.read_csv(folder / "identification.csv")
        up = ", ".join(info["upstream"])
        for r in res.itertuples():
            if r.specification != "primary" or r.model not in args.models:
                continue
            d = {k: _value(getattr(r, k)) for k in ("theta", "ci_low", "ci_high", "whole_population_low", "whole_population_high",
                                                     "bound_low", "bound_high")}
            d.update(status=r.status)
            rows.append({"target": info["target"], "upstream": up, "site": r.site, "period": r.period, "model": r.model,
                         "status": r.status, "estimate": E._estimate_text(d), "whole_population": E._whole_text(d),
                         "bounds": f"{E._show(d['bound_low'])} to {E._pct_up(d['bound_high'])}", "n_eligible": r.n_eligible,
                         "n_resistant": r.n_resistant, "flags": r.flags})
        for r in idt.itertuples():
            ident.append({"target": info["target"], "revision": r.revision, "site": r.site, "model": r.model, "primary": r.primary})
        for f in sorted(folder.glob("tests_summary_*.csv")):
            for r in pd.read_csv(f).to_dict("records"):          # column names hold spaces: no itertuples
                if r["model"] in args.models:
                    tests.append({"target": info["target"], "revision": r["revision"], "site": r["site"], "model": r["model"],
                                  **{k: r[k] for k in KINDS if k in r}})
    if not rows:
        raise SystemExit(f"no finished families in {args.out}; run `amr-mdag family-analysis` first")
    overview = pd.DataFrame(rows)
    overview.to_csv(args.out / "overview.csv", index=False)
    ident = pd.DataFrame(ident)
    ident.to_csv(args.out / "identification.csv", index=False)

    def md(frame):
        head = list(frame.columns)
        return "\n".join(["| " + " | ".join(map(str, head)) + " |", "|" + "---|" * len(head)]
                         + ["| " + " | ".join("" if v is None else str(v) for v in r) + " |" for r in frame.itertuples(index=False)])

    if tests:
        pd.DataFrame(tests).to_csv(args.out / "tests_summary.csv", index=False)
    L = ["# Every cascade family: prevalence of resistance to the downstream drug", "",
         "One family per downstream drug, with the upstream drugs chosen from the cascade screen and confirmed on other patients "
         "(reports/cascade_families). The same six models as for meropenem; primary graphs. All values are percentages of eligible "
         "episodes. A point estimate appears only where the gated formula is verified for that model and hospital; worst-case bounds "
         "always. Counts below 11 are not shown. Associations and prevalences, not effects.", "", cfg.stamp(), ""]
    L += E.drop_section(cfg.family(MEROPENEM))
    L += ["## Is the gated formula verified? (primary graph)", ""]
    piv = ident.pivot_table(index=["target", "revision", "site"], columns="model", values="primary", aggfunc="first")
    piv = piv[[m for m in E.M.MODELS if m in piv.columns]]
    shape = piv.reset_index().drop(columns="target").drop_duplicates()
    if len(shape) == len(piv.reset_index()[["revision", "site"]].drop_duplicates()):
        # identification depends on the graph's shape only, and every family has the same shape
        L += ["The same for every family: the verdict depends on the graph's shape, not on which drugs fill it.", "",
              md(shape.astype(object)), ""]
    else:
        L += [md(piv.reset_index().astype(object)), ""]
    if tests:
        t = pd.DataFrame(tests)
        L += ["## The models tested against the data", "",
              "Claims rejected (Holm, within a model and hospital) out of claims tested, on the confirmation half of patients "
              "(not the patients that chose the upstream set).", "", md(t.astype(object).fillna("")), ""]
    for period in args.periods:
        L += [f"## {E.PERIOD_NAMES[period].capitalize()}", ""]
        t = overview[overview["period"] == period][["target", "upstream", "site", "model", "status", "estimate", "whole_population", "bounds",
                                                    "flags"]]
        L += [md(t), ""] if len(t) else ["No hospital has years in this period.", ""]
    (args.out / "overview.md").write_text("\n".join(L) + "\n")
    print(f"wrote {args.out / 'overview.md'}, overview.csv and identification.csv ({overview['target'].nunique()} families)")
    return 0


def _measurement_design(args: argparse.Namespace) -> int:
    """Which measurements or laboratory statements would make the target identified, per hospital."""
    from amr_identifiability.amr import analysis_config as AC
    from amr_identifiability.amr import measurement_design as D
    from amr_identifiability.amr.family import MEROPENEM, Family

    if args.target and not args.upstream:
        raise SystemExit("--target needs --upstream")
    cfg = AC.apply(args, {"input": "recovery"})
    fam = cfg.family(Family(args.target, tuple(args.upstream)) if args.target else MEROPENEM)
    costs = {}
    for item in args.cost:
        name, _, value = item.rpartition("=")
        if name not in D.DEFAULT_COSTS:
            raise SystemExit(f"--cost: unknown strategy {name!r}; choose from {', '.join(D.DEFAULT_COSTS)}")
        costs[name] = float(value)
    rows = D.design(sites=args.site, revisions=args.revision, family=fam, max_size=args.max_size, costs=costs)
    recorded = None
    if args.input and args.input.exists():
        import duckdb

        col = lambda name: '"' + cfg.columns.get(name, name).replace('"', '""') + '"'  # noqa: E731 - the export's own names
        q = (f"SELECT {col('hospital')}, avg(CAST({col('prior_nursing_365d')} IS NOT NULL AS DOUBLE)) FROM read_csv(?) "
             f"WHERE {col('eligible_' + fam.target_field)} = 1 GROUP BY 1 ORDER BY 1")
        recorded = dict(duckdb.execute(q, [str(args.input)]).fetchall())
    engine_rows = (D.confirm_with_engine([r for r in rows if r.revision in args.engine_revision], fam, costs, time_limit=args.engine)
                   if args.engine else [])
    out = args.out or (Path("reports/meropenem_analysis/design") if fam.same_drugs(MEROPENEM) else Path("reports/families") / fam.slug / "design")
    engine_note = (f"Engine: the cheapest plans were checked, search limit {args.engine:g} s." if args.engine
                   else "Engine: not run (the plans rest on the gated formula only).")
    path = D.write_report(rows, out, fam, recorded_n=recorded, costs=costs, engine_rows=engine_rows,
                          stamp=cfg.stamp() + "\n\n" + engine_note)
    print(f"wrote {path} and design.csv")
    return 0


def _nursing_check(args: argparse.Namespace) -> int:
    """Does nursing-facility history matter where it is recorded? (amr/nursing_check.py)"""
    from amr_identifiability.amr import analysis_config as AC
    from amr_identifiability.amr import family_selection as F
    from amr_identifiability.amr import meropenem_estimation as E
    from amr_identifiability.amr import nursing_check as NC
    from amr_identifiability.amr.family import MEROPENEM

    cfg = AC.apply(args, {"input": "recovery", "wide_input": "wide"})
    columns = dict(cfg.columns) or None
    first = cfg.family(MEROPENEM)
    pairs = [(first, E.load_table(args.input, columns=columns, family=first))]
    if args.families and args.families.exists() and args.wide_input.exists():
        for fam in F.read_families(args.families):
            fam = cfg.family(fam)
            pairs.append((fam, E.load_table(args.wide_input, columns=columns, family=fam)))
    elif args.families:
        print(f"families skipped: need {args.families} and {args.wide_input}")
    assoc, shifts, shares, stressed = NC.check(pairs, site=args.site, small_cell=cfg.settings["small_cell"],
                                               intermediate=cfg.settings["intermediate"], routine_starts=dict(cfg.routine_start) or None)
    note = f"Families: included ({len(pairs) - 1})." if len(pairs) > 1 else "Families: not included (meropenem only)."
    path = NC.write_report(assoc, shifts, shares, stressed, args.out, stamp=cfg.stamp() + "\n\n" + note)
    print(f"wrote {path} ({len(pairs)} drugs; associations.csv, estimate_shift.csv, recorded_share.csv)")
    return 0


def register(subparsers) -> None:
    from amr_identifiability.amr import analysis_config as AC

    strata = ["T", "S", "G", "A", "H"]
    p = subparsers.add_parser("cascade-families", help="choose each downstream drug's upstream set on half the patients, confirm on the other half")
    p.add_argument("--outcomes", type=Path, help="antibiotic outcomes (default: [inputs] outcomes of the configuration)")
    p.add_argument("--context", type=Path, help="recovery input with the context (default: [inputs] recovery)")
    AC.add_argument(p)
    p.add_argument("--out", type=Path, default=Path("reports/cascade_families"))
    p.add_argument("--site", nargs="+", default=None)
    p.add_argument("--strata", nargs="+", default=strata, choices=strata)
    p.add_argument("--intermediate", choices=["nonresistant", "missing"], default=None)
    p.add_argument("--max-upstream", type=int, default=4)
    p.add_argument("--min-sites", type=int, default=2, help="hospitals at which a pair must be linked, in each half")
    p.add_argument("--q", type=float, default=0.05)
    p.add_argument("--small-cell", type=int, default=None)
    p.set_defaults(run=_cascade_families)

    p = subparsers.add_parser("family-analysis", help="the six models for every family (or one, for an HPC array task)")
    p.add_argument("--families", type=Path, default=Path("reports/cascade_families/families.csv"))
    p.add_argument("--index", type=int, nargs="+", help="families by row of families.csv (default: SLURM_ARRAY_TASK_ID, else all)")
    p.add_argument("--all", action="store_true", help="every family even inside an array task")
    p.add_argument("--target", help="one family by hand, with --upstream")
    p.add_argument("--upstream", nargs="+")
    p.add_argument("--input", type=Path, help="the recovery input with every drug (default: [inputs] wide of the configuration)")
    AC.add_argument(p)
    p.add_argument("--out", type=Path, default=Path("reports/families"))
    p.add_argument("--tests", nargs="*", default=[], choices=["drafted", "covariates", "full"],
                   help="also test the models against the data under these revisions (minutes per hospital and revision)")
    p.add_argument("--min-test-episodes", type=int, default=200)
    p.add_argument("--test-half", choices=["confirmation", "all"],
                   help="patients the models are tested on (default: the confirmation half for families from the screen, "
                        "everyone for a family given by hand)")
    p.add_argument("--intermediate", choices=["nonresistant", "missing"], default=None)
    p.add_argument("--propensity", choices=["interactions", "main"], default=None)
    p.add_argument("--covariate-weights", choices=["history", "context"], default=None)
    p.add_argument("--small-cell", type=int, default=None)
    p.add_argument("--force", action="store_true")
    p.set_defaults(run=_family_analysis)

    p = subparsers.add_parser("measurement-design",
                              help="which measurements or laboratory statements would make the target identified, per hospital")
    p.add_argument("--target", help="downstream drug (default: the meropenem family)")
    p.add_argument("--upstream", nargs="+")
    p.add_argument("--site", nargs="+", default=["ecuh", "utsw", "stanford"], choices=["stanford", "ecuh", "utsw"])
    p.add_argument("--revision", nargs="+", default=["drafted", "covariates", "full"], choices=["drafted", "covariates", "full"])
    p.add_argument("--max-size", type=int, default=4, help="most strategies combined in one plan")
    p.add_argument("--cost", action="append", default=[], metavar="STRATEGY=COST", help="relative cost of a strategy; repeat")
    p.add_argument("--input", type=Path, help="recovery input, only to report how often nursing history is recorded "
                                               "(default: [inputs] recovery of the configuration)")
    AC.add_argument(p)
    p.add_argument("--engine", type=float, default=0.0, metavar="SECONDS",
                   help="also run the general engine on each cheapest plan, up to SECONDS per search (an HPC job)")
    p.add_argument("--engine-revision", nargs="+", default=["drafted"], choices=["drafted", "covariates", "full"],
                   help="revisions whose cheapest plans the engine checks (default: drafted; about one search per hospital and model)")
    p.add_argument("--out", type=Path)
    p.set_defaults(run=_measurement_design)

    p = subparsers.add_parser("nursing-check", help="does nursing-facility history matter where it is recorded? (Stanford)")
    p.add_argument("--input", type=Path, help="for the meropenem models (default: [inputs] recovery of the configuration)")
    AC.add_argument(p)
    p.add_argument("--families", type=Path, default=Path("reports/cascade_families/families.csv"),
                   help="also every family chosen by the screen (needs --wide-input)")
    p.add_argument("--wide-input", type=Path, help="default: [inputs] wide of the configuration")
    p.add_argument("--site", default="stanford", help="a hospital where nursing history is recorded for every episode")
    p.add_argument("--out", type=Path, default=Path("reports/nursing_history"))
    p.set_defaults(run=_nursing_check)

    p = subparsers.add_parser("family-combine", help="one overview across the finished families")
    p.add_argument("--out", type=Path, default=Path("reports/families"))
    p.add_argument("--models", nargs="+", default=["M_base", "M1"])
    p.add_argument("--periods", nargs="+", default=["routine", "all"], choices=["routine", "selective", "all"])
    p.add_argument("--input", type=Path, help="the input the families were made from, if not the configuration's [inputs] wide")
    p.add_argument("--families", type=Path, default=Path("reports/cascade_families/families.csv"),
                   help="only families listed here (a family no longer chosen is left out)")
    AC.add_argument(p)
    p.set_defaults(run=_family_combine)
