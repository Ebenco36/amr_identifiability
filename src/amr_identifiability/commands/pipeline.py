"""Multi-site pipeline commands."""

from __future__ import annotations

import argparse
from pathlib import Path


def _run(args: argparse.Namespace) -> int:
    from amr_identifiability import pipeline

    study = pipeline.load(args.config)
    if args.action == "plan":
        pipeline.plan(study)
    elif args.action == "site":
        if not args.site or not args.stage:
            raise ValueError("pipeline site needs --site and --stage")
        pipeline.site_stage(study, args.site, args.stage, chunk=args.chunk, memory=args.memory, threads=args.threads)
    elif args.action == "combine":
        pipeline.combine(study, args.bundles)
    elif args.action == "report":
        pipeline.report(study)
    elif args.action == "run":
        pipeline.run(study, memory=args.memory, threads=args.threads)
    elif args.action == "slurm":
        from amr_identifiability.pipeline import slurm

        if args.central:
            print(f"wrote {slurm.write_central(study, args.bundles)}")
        elif args.site:
            print(f"wrote {slurm.write_site(study, args.site)}")
        else:
            for site in study.sites:
                print(f"wrote {slurm.write_site(study, site.name)}")
            print(f"wrote {slurm.write_central(study, args.bundles)}")
    return 0


def register(subparsers) -> None:
    """Add the pipeline command to the shared CLI parser."""
    parser = subparsers.add_parser("pipeline", help="the end-to-end pipeline: plan, site stages, combine, report (local or Slurm)")
    parser.add_argument("action", choices=("plan", "site", "combine", "report", "run", "slurm"))
    parser.add_argument("config", type=Path, help="study configuration (TOML)")
    parser.add_argument("--site")
    parser.add_argument("--stage", choices=("ingest", "table", "counts", "bundle"))
    parser.add_argument("--chunk", type=int, help="counts: the bootstrap replicate chunk (a Slurm array index)")
    parser.add_argument("--bundles", nargs="*", help="combine: site bundle folders (default: those of this run)")
    parser.add_argument("--memory", default="8GB", help="ingest: DuckDB memory limit")
    parser.add_argument("--threads", type=int, default=4, help="ingest: DuckDB threads")
    parser.add_argument("--central", action="store_true", help="slurm: the coordinator's scripts")
    parser.set_defaults(run=_run)
