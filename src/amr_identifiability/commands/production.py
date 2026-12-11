"""Production commands: the analysis configuration and the pre-flight check.

    amr-mdag config show|check|fingerprint|get KEY     read the configuration (config/analysis.toml)
    amr-mdag preflight                                 everything a production run needs, checked
                                                       before anything is queued
"""

from __future__ import annotations

import argparse
import importlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

PACKAGES = {"numpy": True, "pandas": True, "scipy": True, "duckdb": True, "networkx": True, "pyarrow": False,
            "nbformat": True, "nbclient": True, "ipykernel": True, "matplotlib": True, "statsmodels": False}
OUTCOME_COLUMNS = ("source_site", "anon_id", "pat_enc_csn_id_coded", "order_proc_id_coded", "antibiotic", "r_sir", "outcome_class",
                   "is_eligible")


def _config(args) -> int:
    from amr_identifiability.amr import analysis_config as AC

    try:
        cfg = AC.apply(args, {"input": "recovery", "wide_input": "wide", "outcomes": "outcomes"})
    except AC.ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.action == "write":
        if not args.out:
            print("error: write needs --out FILE", file=sys.stderr)
            return 2
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(AC.to_toml(cfg))
        print(cfg.fingerprint)
        return 0
    if args.action == "fingerprint":
        print(cfg.fingerprint)
    elif args.action == "get":
        if not args.key or "." not in args.key:
            print("error: get needs SECTION.KEY, for example inputs.recovery", file=sys.stderr)
            return 2
        section, key = args.key.split(".", 1)
        value = {"inputs": cfg.inputs, "settings": cfg.settings, "routine_start": cfg.routine_start, "columns": cfg.columns}.get(section, {})
        if key not in value:
            print(f"error: no {args.key} in the configuration", file=sys.stderr)
            return 2
        print(value[key])
    else:
        print(cfg.describe())
        if args.action == "check":
            print("configuration valid")
    return 0


class Report:
    def __init__(self):
        self.rows = []

    def add(self, status: str, what: str, detail: str = ""):
        self.rows.append((status, what, detail))
        print(f"{status:5} {what}" + (f": {detail}" if detail else ""), flush=True)

    @property
    def failed(self) -> bool:
        return any(s == "FAIL" for s, _, _ in self.rows)


def _readable_only_by_owner(path: Path) -> bool:
    return not (path.stat().st_mode & 0o077)


def _preflight(args) -> int:
    from amr_identifiability.amr import analysis_config as AC

    rep = Report()
    print("Pre-flight check for a production run\n")
    # 1. configuration
    try:
        cfg = AC.load(args.config)
        rep.add("OK", "configuration", f"{cfg.path or 'built-in defaults'} ({cfg.fingerprint})")
    except AC.ConfigError as exc:
        rep.add("FAIL", "configuration", str(exc))
        return 1
    for site, var, _ in cfg.drop:
        rep.add("INFO", f"{var} left out at {site}", "reason printed in every report")

    # 2. software
    rep.add("OK" if sys.version_info >= (3, 10) else "FAIL", "Python", sys.version.split()[0])
    for name, required in PACKAGES.items():
        try:
            mod = importlib.import_module(name)
            rep.add("OK", f"package {name}", getattr(mod, "__version__", ""))
        except ImportError:
            rep.add("FAIL" if required else "WARN", f"package {name}", "not installed" + ("" if required else " (optional)"))
    node = shutil.which("node")
    if node is None:
        rep.add("FAIL", "Node.js", "not on PATH: the identification engine and the graph tests need Node 18 or later (--node-module)")
    else:
        version = subprocess.run([node, "--version"], capture_output=True, text=True).stdout.strip()
        major = int(version.lstrip("v").split(".")[0]) if version.lstrip("v")[:1].isdigit() else 0
        rep.add("OK" if major >= 18 else "FAIL", "Node.js", version)
    if args.slurm:
        for tool in ("sbatch", "squeue", "sacct"):
            rep.add("OK" if shutil.which(tool) else "FAIL", f"SLURM {tool}", "" if shutil.which(tool) else "not on PATH")

    # 3. inputs
    from amr_identifiability.amr import meropenem_estimation as E
    from amr_identifiability.amr.family import CODES, MEROPENEM

    recovery = cfg.input("recovery")
    family = cfg.family(MEROPENEM)
    if args.skip_inputs:
        rep.add("INFO", "inputs", "not checked: the run builds them first")
    elif not recovery.exists():
        rep.add("FAIL", "recovery input", f"{recovery} not found")
    else:
        try:
            table = E.load_table(recovery, columns=dict(cfg.columns) or None, family=family)
            audit = E.validate_contract(table, family)
            sites = table["hospital"].value_counts().to_dict()
            rep.add("OK", "recovery input", f"{recovery}: {len(table):,} episodes ({', '.join(f'{k} {v:,}' for k, v in sorted(sites.items()))}); "
                                            f"contract holds for {len(audit)} drugs")
            for site in sorted(set(table["hospital"])):
                if site not in E.M.SITES:
                    rep.add("FAIL", "recovery input", f"unknown hospital {site!r}")
            column = {"N": "prior_nursing_365d", "B": "sex_code", "D": "adi", "W": "care_setting", "C": "any_prior_comorbidity"}
            for site, var, _ in cfg.drop:
                if var in column:
                    share = table.loc[table["hospital"] == site, column[var]].notna().mean()
                    rep.add("WARN" if share > 0.5 else "OK", f"{var} left out at {site}",
                            f"recorded for {100 * share:.1f}% of episodes there" + ("; it is well recorded: is leaving it out intended?" if share > 0.5 else ""))
            if not _readable_only_by_owner(recovery):
                rep.add("WARN", "recovery input permissions", f"{recovery} is readable by others (patient-level data; chmod 600)")
        except Exception as exc:                                     # noqa: BLE001 - every failure is reported, not raised
            rep.add("FAIL", "recovery input", f"{type(exc).__name__}: {exc}")
    wide = cfg.input("wide")
    if args.skip_inputs:
        pass
    elif args.skip_families:
        rep.add("INFO", "wide input", "families skipped")
    elif not wide.exists():
        rep.add("FAIL", "wide input", f"{wide} not found (copy it, pass --build-wide-input to the submit script, or --skip-families)")
    else:
        import duckdb

        from amr_identifiability.amr.family import field_name

        cols = {r[0] for r in duckdb.execute("DESCRIBE SELECT * FROM read_csv(?, all_varchar=true)", [str(wide)]).fetchall()}
        missing = [d for d in CODES if not {f"eligible_{field_name(d)}", field_name(d), f"R_{field_name(d)}"} <= cols]
        rep.add("FAIL" if missing else "OK", "wide input", f"{wide}: " + (f"no columns for {', '.join(missing[:6])}{' ...' if len(missing) > 6 else ''}"
                                                                       if missing else f"all {len(CODES)} antibiotics present"))
        if not _readable_only_by_owner(wide):
            rep.add("WARN", "wide input permissions", f"{wide} is readable by others (patient-level data; chmod 600)")
    outcomes = cfg.input("outcomes")
    if args.skip_inputs:
        pass
    elif args.skip_screen and args.skip_families:
        rep.add("INFO", "outcomes", "screen and families skipped")
    elif not outcomes.exists():
        rep.add("FAIL", "outcomes", f"{outcomes} not found (needed by the screen and the families)")
    else:
        import duckdb

        cols = {r[0] for r in duckdb.execute("DESCRIBE SELECT * FROM read_csv(?, all_varchar=true)", [str(outcomes)]).fetchall()}
        missing = [c for c in OUTCOME_COLUMNS if c not in cols]
        rep.add("FAIL" if missing else "OK", "outcomes", f"{outcomes}: " + (f"missing columns {missing}" if missing else "columns present"))

    # 4. space and outputs
    reports = Path(args.reports)
    reports.mkdir(parents=True, exist_ok=True)
    rep.add("OK" if os.access(reports, os.W_OK) else "FAIL", "reports folder writable", str(reports))
    free = shutil.disk_usage(reports).free / 2 ** 30
    rep.add("OK" if free >= args.min_free_gb else "FAIL", "free disk space", f"{free:.0f} GiB (need {args.min_free_gb:g})")
    outputs = {"analysis": reports / "meropenem_analysis/summary.md", "graph tests": reports / "meropenem_analysis/graph_tests.md",
               "design": reports / "meropenem_analysis/design/design.md", "screen": reports / "cascade_screen/summary.md",
               "families": reports / "cascade_families/summary.md", "family overview": reports / "families/overview.md",
               "nursing check": reports / "nursing_history/summary.md"}
    for item in args.output:
        name, _, path = item.partition("=")
        outputs[name] = Path(path)
    for name, path in outputs.items():
        state = "current" if AC.is_current(path, cfg) else ("made under another configuration: will be recomputed" if path.exists() else "missing")
        rep.add("INFO", f"output {name}", state)

    print()
    fails = sum(s == "FAIL" for s, _, _ in rep.rows)
    warns = sum(s == "WARN" for s, _, _ in rep.rows)
    print(f"{'NOT READY' if fails else 'READY'}: {fails} failure(s), {warns} warning(s)")
    return 1 if rep.failed else 0


def register(subparsers) -> None:
    from amr_identifiability.amr import analysis_config as AC

    p = subparsers.add_parser("config", help="show, check or read the analysis configuration (config/analysis.toml)")
    p.add_argument("action", choices=["show", "check", "fingerprint", "get", "write"])
    p.add_argument("key", nargs="?", help="get: SECTION.KEY, for example inputs.recovery")
    AC.add_argument(p)
    p.add_argument("--input", help="override [inputs] recovery")
    p.add_argument("--wide-input", help="override [inputs] wide")
    p.add_argument("--outcomes", help="override [inputs] outcomes")
    p.add_argument("--out", help="write: the effective configuration's file")
    p.set_defaults(run=_config)

    p = subparsers.add_parser("preflight", help="check everything a production run needs, before anything is queued")
    AC.add_argument(p)
    p.add_argument("--slurm", action="store_true", help="also require sbatch, squeue and sacct")
    p.add_argument("--reports", default="reports", help="the reports folder")
    p.add_argument("--min-free-gb", type=float, default=5.0)
    p.add_argument("--skip-families", action="store_true", help="the run leaves the families out")
    p.add_argument("--skip-screen", action="store_true", help="the run leaves the screen out")
    p.add_argument("--skip-inputs", action="store_true", help="do not check the inputs (the run builds them first)")
    p.add_argument("--output", action="append", default=[], metavar="NAME=PATH", help="an output whose state to report; repeat")
    p.set_defaults(run=_preflight)
