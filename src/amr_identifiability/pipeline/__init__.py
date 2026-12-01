"""The end-to-end pipeline: raw ARMD to a publication report, on a laptop or a Slurm cluster.

Coordinator (no patient data):
    amr-mdag pipeline plan study.toml            graphs, Mohan & Pearl's layers, the count queries
Each site, where its data are:
    amr-mdag pipeline site study.toml --site S --stage ingest|table|counts|bundle [--chunk k]
Coordinator, with the sites' bundles:
    amr-mdag pipeline combine study.toml --bundles a/bundle b/bundle ...
    amr-mdag pipeline report study.toml
Everything on one machine:
    amr-mdag pipeline run study.toml
Slurm scripts (each stage a job, counts a job array, inside an Apptainer image):
    amr-mdag pipeline slurm study.toml --site S | --central

Sites share bundles of counts only (see pipeline.site). The steps are deterministic given the
study settings and seed, and every output records the digests of the settings and the plan.
"""

from __future__ import annotations

import json
from pathlib import Path

from . import combining as combine_mod
from . import planning as plan_mod
from . import reporting as report_mod
from . import site as site_mod
from .config import Study, load

__all__ = ["Study", "load", "plan", "site_stage", "combine", "report", "run"]


def plan(study: Study, log=print) -> Path:
    p = plan_mod.make(study, progress=log)
    path = plan_mod.write(p, study.out)
    log(f"plan {p['digest']}: {len(p['models'])} models, {len(p['queries'])} count queries -> {path}")
    return path


def site_stage(study: Study, site: str, stage: str, chunk: int | None = None, memory: str = "8GB", threads: int = 4, log=print):
    if stage == "ingest":
        return site_mod.ingest(study, site, memory=memory, threads=threads, log=log)
    if stage == "table":
        return site_mod.table(study, site, log=log)
    if stage == "counts":
        return site_mod.counts(study, site, chunk=chunk, log=log)
    if stage == "bundle":
        return site_mod.bundle(study, site, log=log)
    raise ValueError("stage must be ingest, table, counts or bundle")


def combine(study: Study, bundles: list[str] | None = None, log=print) -> Path:
    bundles = bundles or [str(site_mod.site_dir(study, s.name) / "bundle") for s in study.sites]
    res = combine_mod.combine(study, bundles, progress=log)
    path = study.out / "results.json"
    path.write_text(json.dumps(res, indent=1, default=str))
    log(f"results -> {path}")
    return path


def report(study: Study, log=print) -> Path:
    path = study.out / "results.json"
    if not path.exists():
        raise FileNotFoundError(f"{path}: run `amr-mdag pipeline combine` first")
    out = report_mod.write(study, json.loads(path.read_text()))
    log(f"report -> {out}")
    return out


def run(study: Study, memory: str = "8GB", threads: int = 4, log=print) -> Path:
    plan(study, log)
    for s in study.sites:
        for stage in ("ingest", "table", "counts", "bundle"):
            site_stage(study, s.name, stage, memory=memory, threads=threads, log=log)
    combine(study, log=log)
    return report(study, log)
