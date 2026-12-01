"""Data inspection and analysis-table commands."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _check_data(args: argparse.Namespace) -> int:
    from amr_identifiability import analysis_table
    from amr_identifiability.dagitty import load_dagitty
    from amr_identifiability.dagitty_bridge import dagitty_available
    from amr_identifiability.data_check import check, report
    from amr_identifiability.models import build_model

    if not dagitty_available():
        print("error: needs R with the dagitty and jsonlite packages (Rscript on the PATH, or set RSCRIPT)", file=sys.stderr)
        return 2
    graph = load_dagitty(args.file) if args.file else build_model(args.model, len(args.upstream_drugs))
    table = analysis_table.load(args.folder, args.upstream_drugs, args.downstream_drug, args.intermediate)
    result = check(graph, table, args.target, alpha=args.alpha, permutations=args.permutations,
                   bootstrap=args.bootstrap, one_per_patient=not args.all_orders, seed=args.seed)
    text = report(result, truth=args.truth, show_all=not args.brief)
    if args.out:
        args.out.write_text(text)
        print(f"wrote {args.out}")
    else:
        sys.stdout.write(text)
    return 0


def _observation_summary(args: argparse.Namespace) -> int:
    from amr_identifiability.amr.observation import roles_text

    workflow = _workflow(args)
    if args.out is None:
        import re
        slug = re.sub(r"[^a-z0-9]+", "_", workflow.pathogen.name.lower()).strip("_")
        suffix = "" if workflow.pathogen.name == "Escherichia coli" else "_" + slug
        args.out = Path("reports") / ("observation_summary" + suffix)
    summary = workflow.missingness(args.out, args.drugs, drop_share=args.drop_share,
                                   latent_share=args.latent_share, small_cell=args.small_cell,
                                   min_level=args.min_level)
    report_path = args.out / "summary.md"
    print(roles_text(summary, drugs=args.drugs))
    print("\nDecisions this raises:")
    for issue in summary.issues:
        print("-", issue.replace("**", ""))
    print(f"\nFull report: {report_path} (and its CSV tables in {args.out})")
    print("The CSV files hold exact small counts: keep them local and check the data-use agreements before sharing.")
    return 0


def _workflow(args):
    from amr_identifiability.amr.observation import SITES
    from amr_identifiability.amr.pathogens import Pathogen
    from amr_identifiability.amr.workflow import SurveillanceWorkflow

    return SurveillanceWorkflow(
        pathogen=Pathogen.parse(args.pathogen, args.pathogen_alias),
        cohort=args.cohort, outcomes=args.outcomes, raw_root=args.raw_root,
        sites=tuple(args.sites or SITES),
        prior_drugs=tuple(args.prior_drugs) if args.prior_drugs else None,
    )


def _generate_input(args):
    from amr_identifiability.amr.recovery_export import RecoveryExporter

    workflow = _workflow(args)
    if args.drugs == ["all"]:
        from amr_identifiability.amr.family import CODES

        args.drugs = list(CODES)
    if getattr(args, "episodes", None):
        if args.prior_drugs:
            raise ValueError("Changing the prior-drug panel requires rebuilding from --cohort and --outcomes")
        if not args.audit_dir:
            raise ValueError("--episodes needs its matching --audit-dir")
        RecoveryExporter(args.episodes, args.audit_dir, workflow.pathogen, tuple(args.drugs),
                         tuple(args.sites) if args.sites else None).write(args.out)
    else:
        workflow.generate(args.out, args.drugs, args.audit_dir, episodes_only=args.command == "episode-input")
    print(f"Wrote {args.out}")
    return 0


def _run_surveillance(args):
    import duckdb
    try:
        return _observation_summary(args) if args.command == "observation-summary" else _generate_input(args)
    except (ValueError, FileNotFoundError, duckdb.Error) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


def _missingness_report(args):
    from amr_identifiability.reporting.missingness import MissingnessReport

    report = MissingnessReport(args.input, pathogen=args.pathogen, drugs=args.drugs, target=args.target,
                               dictionary=args.dictionary, small_cell=args.small_cell)
    print(report.write(args.out, formats=args.formats))
    return 0


def _observed(args: argparse.Namespace) -> int:
    from amr_identifiability.variables import classify_columns, read_table, text_table

    frame = read_table(args.table, args.missing_values)
    if args.by and args.by not in frame:
        print(f"no column {args.by}", file=sys.stderr)
        return 2
    table = classify_columns(frame, by=args.by, columns=args.columns, drop_share=args.drop_share,
                             latent_share=args.latent_share)
    print(text_table(table, small_cell=args.small_cell))
    if args.csv:
        table.to_csv(args.csv, index=False)
        print(f"\nwrote {args.csv}")
    return 0


def _analysis_table(args: argparse.Namespace) -> int:
    from amr_identifiability import analysis_table

    frame = analysis_table.load(args.folder, args.upstream_drugs, args.downstream_drug, args.intermediate)
    for column in frame.columns:
        if column.endswith("_star"):
            frame[column] = frame[column].astype("Int64")
    frame.to_csv(args.out, index=False)
    print(f"wrote {args.out}: {len(frame)} rows, columns {', '.join(frame.columns)}")
    print("It holds record-level data: keep it local. Open it in the explorer's Data tab (it is not uploaded).")
    return 0


def _serve(args: argparse.Namespace) -> int:
    from amr_identifiability.server import serve

    tables = {}
    for item in args.data:
        name, separator, path = item.partition("=")
        if not separator:
            name, path = Path(item).stem, item
        tables[name.strip()] = Path(path.strip())
    serve(tables, port=args.port, open_browser=args.open)
    return 0


def _meropenem_analysis(args: argparse.Namespace) -> int:
    from amr_identifiability.amr import analysis_config as AC
    from amr_identifiability.amr import meropenem_estimation as E
    from amr_identifiability.amr.family import MEROPENEM

    cfg = AC.apply(args, {"input": "recovery"})          # also merges --routine-start into the configuration's years
    family = cfg.family(MEROPENEM)
    starts = dict(cfg.routine_start)
    table = E.load_table(args.input, columns=args.columns, family=family)
    audit = E.validate_contract(table, family)
    frame = E.prepare(table, intermediate=args.intermediate, family=family)
    analysis = E.analyse(frame, propensity=args.propensity, routine_starts=starts or None, covariate_weights=args.covariate_weights,
                         family=family)
    path = E.write_report(analysis, audit, args.out, small_cell=args.small_cell, stamp=cfg.stamp())
    print(f"wrote {path} (and its CSV tables in {args.out}); {cfg.fingerprint}")
    return 0


def _cascade_screen(args: argparse.Namespace) -> int:
    """Layer 1: both links for every ordered pair of antibiotics at each hospital."""
    import pandas as pd

    from amr_identifiability.amr import analysis_config as AC
    from amr_identifiability.amr import cascade_screen as C

    cfg = AC.apply(args, {"outcomes": "outcomes", "context": "recovery"})
    states = C.load_states(args.outcomes, args.context, sites=args.site, intermediate=args.intermediate, columns=dict(cfg.columns))
    print(f"{len(states[0].drugs)} antibiotics; " + ", ".join(f"{s.site}: {len(s.context):,} episodes" for s in states))
    results = pd.concat([C.screen(s, strata=args.strata, small_cell=args.small_cell) for s in states], ignore_index=True)
    path = C.write_report(results, args.out, stamp=cfg.stamp())
    print(f"wrote {path} (screen.csv and one matrix per hospital and link in {args.out})")
    return 0


def _meropenem_tests(args: argparse.Namespace) -> int:
    """Test every meropenem model against the data, one hospital and revision per call (an HPC array
    task), then combine. Writes claims and p-values only, never records."""
    import pandas as pd

    from amr_identifiability.amr import analysis_config as AC
    from amr_identifiability.amr import meropenem_estimation as E
    from amr_identifiability.amr.family import MEROPENEM

    cfg = AC.apply(args, {"input": "recovery"})
    family = cfg.family(MEROPENEM)
    parts = args.out / "graph_tests"
    if args.action == "identify":
        idir = args.out / "identification"
        idir.mkdir(parents=True, exist_ok=True)
        for site in args.site:
            path = idir / f"{site}_{args.revision}.csv"
            tag = f"search {args.time_limit:g} s"
            if AC.is_current(path, cfg, tag) and not args.force:
                print(f"exists, skipped: {path}")
                continue
            t = E.engine_identification(site, args.revision, models=args.model, time_limit=args.time_limit, family=family)
            AC.write_part(t, path, cfg, tag)
            print(f"wrote {path}: " + ", ".join(f"{r.model} {r.specification} {r.engine}" for r in t.itertuples()))
        return 0
    if args.action == "run":
        table = E.load_table(args.input, columns=args.columns, family=family)
        parts.mkdir(parents=True, exist_ok=True)
        for site in args.site:
            path = parts / f"{site}_{args.revision}.csv"
            if AC.is_current(path, cfg) and not args.force:
                print(f"exists, skipped: {path}")
                continue
            t = E.graph_tests(table, sites=[site], models=args.model, revision=args.revision, permutations=args.permutations, family=family,
                              intermediate=cfg.settings["intermediate"])
            AC.write_part(t, path, cfg)
            print(f"wrote {path}: {len(t)} claims, {int(t['rejected'].sum())} rejected")
        return 0
    files = [f for f in sorted(parts.glob("*.csv")) if AC.is_current(f, cfg)]
    stale = [f.name for f in sorted(parts.glob("*.csv")) if not AC.is_current(f, cfg)]
    if stale:
        print(f"left out, made under another configuration: {', '.join(stale)} (rerun them with this configuration)")
    if not files:
        raise SystemExit(f"no parts for {cfg.fingerprint} in {parts}; run `amr-mdag meropenem-tests run` first")
    tests = pd.concat([AC.read_part(f) for f in files], ignore_index=True)
    tests.to_csv(args.out / "graph_tests.csv", index=False)
    summary = E.tests_summary(tests)
    summary.to_csv(args.out / "tests_summary.csv")
    ident = E.identification_table(family=family)
    ident.to_csv(args.out / "identification.csv", index=False)
    engine_parts = [f for f in sorted((args.out / "identification").glob("*.csv")) if AC.is_current(f, cfg)]
    engine = pd.concat([AC.read_part(f) for f in engine_parts], ignore_index=True) if engine_parts else None
    if engine is not None:
        engine.to_csv(args.out / "identification_engine.csv", index=False)
    def md(frame):
        f = frame.reset_index()
        head = [str(c if not isinstance(c, tuple) else " ".join(map(str, c))).strip() for c in f.columns]
        rows = [[str(v) for v in r] for r in f.itertuples(index=False)]
        return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in rows])

    lines = ["# The meropenem models tested against the data", "",
             "Claims rejected (Holm, within a model and hospital) out of claims tested, by kind. Revisions add the "
             "arrows earlier tests asked for (meropenem_estimation.REVISIONS). No record-level data.", "", cfg.stamp(), ""]
    lines += E.drop_section(family)
    lines += [md(summary), "", "## Is the gated formula verified? (primary graph)", "",
             md(ident.pivot_table(index=["revision", "site"], columns="model", values="primary", aggfunc="first")), ""]
    if engine is not None:
        lines += ["## The general engine's verdict (any formula, not only the gated one)", "",
                  md(engine.pivot_table(index=["revision", "site", "specification"], columns="model", values="engine", aggfunc="first")), "",
                  "\"no verdict\" means the search ran out of time; it says nothing about identification.", ""]
    (args.out / "graph_tests.md").write_text("\n".join(lines))
    print(f"wrote {args.out / 'graph_tests.md'}, graph_tests.csv, tests_summary.csv, identification.csv")
    return 0


def _study(args: argparse.Namespace) -> int:
    from amr_identifiability.study import Study, StudyError

    try:
        study = Study.from_file(args.file)
        report = study.check()
        print(report)
        if not report.ok:
            return 1
        if args.action == "run":
            for path in study.run(args.out, bootstrap=args.bootstrap, test=not args.no_test, targets=args.target):
                print(f"wrote {path}")
        if args.action == "notebook":
            from amr_identifiability.workflow import write_notebook

            path = write_notebook(args.file, args.out / f"{Path(args.file).stem}.ipynb", targets=args.target, run=not args.no_run)
            print(f"wrote {path}")
    except StudyError as exc:
        print(f"error: {exc}")
        return 1
    return 0


def _recoverability(args: argparse.Namespace) -> int:
    """Graph only: the recoverability map and every criterion's verdict for each target."""
    from pathlib import Path as _P

    from amr_identifiability.adapters import as_mgraph
    from amr_identifiability.workflow import _md, recoverability_map, theorem_panel

    src = _P(args.graph)
    g = as_mgraph(src.read_text() if src.is_file() else args.graph)
    rmap = recoverability_map(g, time_limit=args.time_limit)
    lines = [f"# What is recoverable in {src.name if src.is_file() else 'this graph'}", "",
             f"Fully observed: {', '.join(sorted(g.fully_observed)) or 'none'}; partially observed: {', '.join(sorted(g.partially_observed)) or 'none'}; "
             f"latent: {', '.join(sorted(g.latent)) or 'none'}.", "", "## Recoverability map", "", _md(rmap), ""]
    panels = {}
    for t in args.target or sorted(g.partially_observed):
        panels[t] = theorem_panel(g, t, args.given, time_limit=min(args.time_limit, 60))
        q = f"P({t}" + (f" | {', '.join(args.given)})" if args.given else ")")
        lines += [f"## Every criterion for {q}", "", _md(panels[t]), ""]
    text = "\n".join(lines) + "\n"
    print(text)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "recoverability.md").write_text(text)
        rmap.to_csv(args.out / "recoverability.csv", index=False)
        for t, p in panels.items():
            p.to_csv(args.out / f"criteria_{t}.csv", index=False)
        print(f"wrote {args.out / 'recoverability.md'}")
    return 0


def register(subparsers) -> None:
    """Add data-related commands to the shared CLI parser."""
    from amr_identifiability.amr import analysis_config as AC
    from amr_identifiability.analysis_table import DOWNSTREAM, UPSTREAM
    from amr_identifiability.models import MODEL_NAMES

    p = subparsers.add_parser("study", help="check, run, or build a notebook for a study file: data, m-graph and column map (TOML or JSON)")
    p.add_argument("action", choices=["check", "run", "notebook"])
    p.add_argument("file", type=Path)
    p.add_argument("--out", type=Path, default=Path("reports/study"))
    p.add_argument("--bootstrap", type=int, default=None, help="bootstrap samples (default: [analysis] bootstrap, else 200)")
    p.add_argument("--target", nargs="+", help="targets (default: [analysis] targets, else [study] target)")
    p.add_argument("--no-test", action="store_true", help="skip the data tests of the graph's implications")
    p.add_argument("--no-run", action="store_true", help="notebook: write it without running it")
    p.set_defaults(run=_study)

    p = subparsers.add_parser("recoverability", help="from a graph alone: what is recoverable, by which theorem, and why (every criterion)")
    p.add_argument("graph", help="m-graph file (DAGitty, edge list, JSON or Graphviz) or graph text")
    p.add_argument("--target", nargs="+", help="variables to report every criterion for (default: every partially observed one)")
    p.add_argument("--given", nargs="*", default=[], help="condition on these (P(target | given))")
    p.add_argument("--time-limit", type=float, default=60.0, help="seconds per search")
    p.add_argument("--out", type=Path, help="also write recoverability.md and CSV tables here")
    p.set_defaults(run=_recoverability)

    p = subparsers.add_parser("meropenem-analysis",
                              help="gated meropenem prevalence: contract checks, verified formulas, bounds, sensitivity")
    p.add_argument("--input", type=Path, help="recovery input (default: [inputs] recovery of the configuration)")
    p.add_argument("--out", type=Path, default=Path("reports/meropenem_analysis"))
    p.add_argument("--intermediate", choices=["nonresistant", "missing"], default=None,
                   help="recorded I counts as not resistant, or as unavailable (strict S/R)")
    p.add_argument("--propensity", choices=["interactions", "main"], default=None)
    p.add_argument("--covariate-weights", choices=["history", "context"], default=None,
                   help="the complete-covariate propensity conditions on the context and the upstream history (default), or on the context only")
    p.add_argument("--small-cell", type=int, default=None)
    p.add_argument("--columns", type=Path, help="TOML or JSON file mapping standard names to this file's columns")
    AC.add_argument(p)
    p.add_argument("--routine-start", action="append", default=[], metavar="HOSPITAL=YEAR",
                   help="laboratory-confirmed first routine-testing year; repeat per hospital (default: derived from the data)")
    p.set_defaults(run=_meropenem_analysis)

    p = subparsers.add_parser("cascade-screen",
                              help="every ordered pair of antibiotics: does D's reporting go with U's reporting, and with U's result?")
    p.add_argument("--outcomes", type=Path, help="antibiotic outcomes (default: [inputs] outcomes of the configuration)")
    p.add_argument("--context", type=Path,
                   help="one row per episode with the fully observed context (default: [inputs] recovery)")
    AC.add_argument(p)
    p.add_argument("--out", type=Path, default=Path("reports/cascade_screen"))
    p.add_argument("--site", nargs="+", default=None, help="default: every hospital")
    p.add_argument("--strata", nargs="+", default=["T", "S", "G", "A", "H"], choices=["T", "S", "G", "A", "H"],
                   help="context to stratify on: year T, specimen S, age band G, prior antibiotics A, prior resistance H")
    p.add_argument("--intermediate", choices=["nonresistant", "missing"], default=None)
    p.add_argument("--small-cell", type=int, default=None)
    p.set_defaults(run=_cascade_screen)

    p = subparsers.add_parser("meropenem-tests",
                              help="test every meropenem model against the data (run), check identification under each revision (identify), combine")
    p.add_argument("action", choices=["run", "identify", "combine"])
    p.add_argument("--input", type=Path, help="recovery input (default: [inputs] recovery of the configuration)")
    AC.add_argument(p)
    p.add_argument("--time-limit", type=float, default=3600.0, help="identify: seconds per search (default 3600)")
    p.add_argument("--out", type=Path, default=Path("reports/meropenem_analysis"))
    p.add_argument("--site", nargs="+", default=["stanford", "ecuh", "utsw"])
    p.add_argument("--revision", choices=["drafted", "covariates", "full"], default="drafted")
    p.add_argument("--model", nargs="+", default=["M_base", "M0", "M1", "M2", "M3", "M4"])
    p.add_argument("--permutations", type=int, default=0, help="0: asymptotic p-values (default); more: permutation p-values")
    p.add_argument("--columns", type=Path, help="TOML or JSON file mapping standard names to this file's columns")
    p.add_argument("--force", action="store_true", help="recompute parts that already exist")
    p.set_defaults(run=_meropenem_tests)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--model", choices=MODEL_NAMES, default="M1")
    common.add_argument("--upstream", type=int, default=4, help="number of upstream antibiotics (default 4)")
    common.add_argument("--file", type=Path, help="read the graph from a DAGitty file instead")

    parser = subparsers.add_parser("check-data", parents=[common],
                                   help="test the graph against data with DAGitty, then recover a prevalence")
    parser.add_argument("folder", type=Path, help="processed folder with ecoli_analysis_candidate.parquet")
    parser.add_argument("--target", default="Yk")
    parser.add_argument("--upstream-drugs", nargs="+", default=list(UPSTREAM), help="in the order Yj1, Yj2, ...")
    parser.add_argument("--downstream-drug", default=DOWNSTREAM)
    parser.add_argument("--intermediate", choices=("nonresistant", "missing"), default="nonresistant",
                        help="count intermediate results as non-resistant (default) or as missing")
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--permutations", type=int, default=999, help="first permutations per test (more when p is small)")
    parser.add_argument("--bootstrap", type=int, default=200, help="bootstrap samples of patients for intervals")
    parser.add_argument("--all-orders", action="store_true", help="test on every order, not one per patient")
    parser.add_argument("--truth", type=float, help="the true prevalence, for synthetic data")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--brief", action="store_true", help="leave out the table of every test")
    parser.add_argument("--out", type=Path, help="write the report (Markdown) here")
    parser.set_defaults(run=_check_data)

    parser = subparsers.add_parser("observed", help="which columns of any table are fully observed, partially observed or mostly missing")
    parser.add_argument("table", type=Path, help="CSV, TSV or parquet")
    parser.add_argument("--by", help="a column to split by, for example the site")
    parser.add_argument("--columns", nargs="+", help="only these columns")
    parser.add_argument("--missing-values", nargs="*", default=["", "NA", "NaN", "nan", "null", "NULL"],
                        help="cell values that mean missing (default: empty, NA, NaN, null)")
    parser.add_argument("--drop-share", type=float, default=0.01)
    parser.add_argument("--latent-share", type=float, default=0.5)
    parser.add_argument("--small-cell", type=int, default=11, help="show counts below this as <N")
    parser.add_argument("--csv", type=Path, help="also write the table as CSV")
    parser.set_defaults(run=_observed)

    parser = subparsers.add_parser("missingness-report", help="create interactive and publication figures from a recovery CSV")
    parser.add_argument("--input", type=Path, required=True, help="single-pathogen recovery CSV")
    parser.add_argument("--out", type=Path, required=True, help="report directory")
    parser.add_argument("--pathogen", help="display name of the supplied cohort")
    parser.add_argument("--drugs", nargs="+", help="antibiotic column names (default: all eligible_* drugs)")
    parser.add_argument("--target", help="drug for year, subgroup and upstream-result figures")
    parser.add_argument("--dictionary", type=Path, help="diagnosis column dictionary for source labels")
    parser.add_argument("--small-cell", type=int, default=11)
    parser.add_argument("--formats", choices=["pdf","svg","png"], nargs="*", default=["svg","pdf"],
                        help="static formats; supply --formats with no values for interactive HTML only")
    parser.set_defaults(run=_missingness_report)

    selection = argparse.ArgumentParser(add_help=False)
    selection.add_argument("--pathogen", default="Escherichia coli", help="organism name, e.g. KP or Klebsiella pneumoniae")
    selection.add_argument("--prior-drugs", nargs="+", help="raw antibiotic name substrings for the prior-resistance history")
    selection.add_argument("--pathogen-alias", action="append", default=[], help="additional matching source label; repeatable")
    selection.add_argument("--cohort", type=Path, default=Path("reports/audit/step05c1_v1/integrated_clinical_cohort.csv"))
    selection.add_argument("--outcomes", type=Path, default=Path("reports/audit/step05c3d_v1/antibiotic_outcomes_provisional.csv"))
    selection.add_argument("--raw-root", type=Path, default=Path("../amr_cascade_platform/data/raw"),
                        help="folder with armd/, armd_ecuh/, armd_utsw/ (for specimen, record depth, prior resistance)")
    selection.add_argument("--sites", nargs="+", choices=["stanford", "ecuh", "utsw"])
    for command in ("recovery-input", "episode-input"):
        parser = subparsers.add_parser(command, parents=[selection], help="generate a pathogen-specific analysis CSV")
        parser.add_argument("--out", type=Path, required=True, help="destination CSV path")
        parser.add_argument("--drugs", nargs="+", default=["ceftriaxone","cefazolin","cefepime","ceftazidime","meropenem"],
                            help="antibiotics for the recovery CSV or detailed audit tables; `all` for the 42 antibiotics")
        parser.add_argument("--audit-dir", type=Path, help="retain the generated audit here, or read the audit matching --episodes")
        if command == "recovery-input":
            parser.add_argument("--episodes", type=Path, help="reuse an existing single-pathogen episode export and matching audit")
        parser.set_defaults(run=_run_surveillance)

    parser = subparsers.add_parser("observation-summary", parents=[selection],
                                    help="report missingness by site in the selected pathogen cohort")
    parser.add_argument("--drugs", nargs="+", default=["ceftriaxone", "cefepime", "meropenem"],
                        help="antibiotics whose reporting drivers are shown in the report (all are in the CSV)")
    parser.add_argument("--drop-share", type=float, default=0.01, help="flag low missingness at or below this share")
    parser.add_argument("--latent-share", type=float, default=0.5, help="flag high missingness above this share")
    parser.add_argument("--small-cell", type=int, default=11, help="suppress counts below this in the report")
    parser.add_argument("--min-level", type=int, default=50, help="levels smaller than this are left out of the ranges")
    parser.add_argument("--out", type=Path, help="report directory (defaults to a pathogen-specific directory under reports)")
    parser.set_defaults(run=_run_surveillance)

    parser = subparsers.add_parser("analysis-table", help="the m-graph's columns from a processed folder, as CSV for the Data tab")
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--upstream-drugs", nargs="+", default=list(UPSTREAM))
    parser.add_argument("--downstream-drug", default=DOWNSTREAM)
    parser.add_argument("--intermediate", choices=("nonresistant", "missing"), default="nonresistant")
    parser.set_defaults(run=_analysis_table)

    parser = subparsers.add_parser("serve", help="the explorer with a local server that runs the Data tab on large tables")
    parser.add_argument("--data", action="append", default=[], metavar="NAME=PATH",
                        help="a table: CSV, TSV, parquet or a processed folder (repeat for several)")
    parser.add_argument("--port", type=int, default=8800)
    parser.add_argument("--open", action="store_true", help="open the page in the browser")
    parser.set_defaults(run=_serve)
