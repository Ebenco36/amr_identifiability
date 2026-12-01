"""Site stages: run where the data are; only the bundle leaves the site.

    ingest   raw ARMD (or ECUH extracts) -> E. coli culture-order episodes (DuckDB)
    table    episodes -> the analysis table in the graph's naming (stays at the site)
    counts   the plan's count queries, one replicate chunk at a time (a Slurm array task each)
    bundle   point counts, test counts and replicate counts gathered into a bundle to share

A bundle holds, for each query of the plan, the combinations of its columns and their counts
(plus bootstrap replicate counts for estimation queries) and a manifest: site, sizes, the plan
and study digests, software versions and a hash of the analysis table. It holds no record, no
patient identifier and no date.
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

from amr_identifiability.counts import MISSING, cell_index

from . import planning as planmod


def site_dir(study, site: str) -> Path:
    return study.out / "sites" / site


def _builder_module():
    """The ARMD episode builder in data_merge/ (next to the package source, or on the path)."""
    import importlib
    import os

    here = Path(__file__).resolve()
    roots = [Path(os.environ["AMR_DATA_MERGE"]).parent] if os.environ.get("AMR_DATA_MERGE") else []
    for root in roots + [here.parents[3], here.parents[2], Path.cwd()]:
        cand = root / "data_merge"
        if (cand / "preprocess_armd_ecoli.py").exists():
            if str(cand) not in sys.path:
                sys.path.insert(0, str(cand))
            return importlib.import_module("preprocess_armd_ecoli")
    raise ImportError("data_merge/preprocess_armd_ecoli.py was not found; run from the repository or the container")


def ingest(study, site_name: str, memory: str = "8GB", threads: int = 4, log=print) -> Path:
    site = study.site(site_name)
    out = site_dir(study, site_name) / "processed"
    if site.processed:
        return Path(site.processed)
    if site.table:
        return Path(site.table)
    import logging

    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    mod = _builder_module()
    drugs = [study.alias(d) for d in study.upstream] + [study.alias(study.downstream)]
    cfg = mod.PreprocessConfig(input_dir=Path(site.raw), output_dir=out, memory_limit=memory, threads=threads,
                               antibiotics=drugs, relative_days=study.relative_days,
                               upstream=tuple(drugs[:-1]), downstream=drugs[-1])
    log(f"{site_name}: building episodes from {site.raw}")
    if out.exists() and any(out.iterdir()):
        import shutil

        shutil.rmtree(out)
    mod.ARMDPreprocessor(cfg).run()
    return out


def table(study, site_name: str, log=print) -> Path:
    import pandas as pd

    from amr_identifiability import analysis_table

    site = study.site(site_name)
    dest = site_dir(study, site_name) / "table.parquet"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if site.table:
        t = pd.read_parquet(site.table) if site.table.endswith(".parquet") else pd.read_csv(site.table, keep_default_na=True)
    else:
        folder = Path(site.processed) if site.processed else site_dir(study, site_name) / "processed"
        candidate = pd.read_parquet(folder / "ecoli_analysis_candidate.parquet")
        prefixes = {study.alias(k): v for k, v in analysis_table.drug_prefixes(folder).items()}
        t = analysis_table.build(candidate, prefixes, [study.alias(d) for d in study.upstream], study.alias(study.downstream),
                                 study.intermediate, age_cuts=study.age_cuts, adi_cuts=study.adi_cuts,
                                 period_breaks=study.period_breaks, specimens=study.specimens)
    t.to_parquet(dest, index=False)
    info = {k: (v.item() if hasattr(v, "item") else v) for k, v in t.attrs.items()}
    (dest.parent / "table_info.json").write_text(json.dumps(info, indent=1))
    log(f"{site_name}: analysis table with {len(t):,} records -> {dest}"
        + (f" ({info['excluded']:,} orders left out: {info['excluded_reason']})" if info.get("excluded") else ""))
    return dest


def _load_table(study, site_name: str):
    import pandas as pd

    path = site_dir(study, site_name) / "table.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path}: run the table stage first")
    return pd.read_parquet(path)


def _test_rows(frame, study):
    from amr_identifiability.analysis_table import one_per_patient

    return one_per_patient(frame, study.seed) if study.one_per_patient and "anon_id" in frame else frame


def _check_columns(frame, columns, qid):
    missing = [c for c in columns if c not in frame]
    if missing:
        raise KeyError(f"query {qid} needs columns the table does not have: {missing}")


def counts(study, site_name: str, chunk: int | None = None, log=print) -> None:
    """Count every query (chunk None or 0 also writes point and test counts); replicate chunk k
    covers replicates k*chunk .. (k+1)*chunk - 1."""
    from amr_identifiability.prevalence import poisson_replicates

    plan = planmod.read(study.out)
    frame = _load_table(study, site_name)
    work = site_dir(study, site_name) / "counts"
    work.mkdir(parents=True, exist_ok=True)
    chunks = range(n_chunks(study)) if chunk is None else [chunk]
    groups = frame["anon_id"].to_numpy() if "anon_id" in frame else np.arange(len(frame))
    tests = _test_rows(frame, study) if (chunk in (None, 0)) else None
    for qid, q in plan["queries"].items():
        src = tests if q["sample"] == "tests" else frame
        if src is None and not q["replicates"]:
            continue
        _check_columns(frame, q["columns"], qid)
        if chunk in (None, 0):
            idx, cells = cell_index(src, q["columns"])
            n = np.bincount(idx, minlength=len(cells)).astype(np.float64)
            np.savez_compressed(work / f"{qid}.point.npz", codes=_codes(cells), counts=n)
        if q["replicates"]:
            idx, cells = cell_index(frame, q["columns"])
            for k in chunks:
                start = k * study.replicate_chunk
                size = min(study.replicate_chunk, study.bootstrap - start)
                if size <= 0:
                    continue
                reps = poisson_replicates(groups, size, study.seed, start=start)
                R = np.stack([np.bincount(idx, weights=r, minlength=len(cells)) for r in reps]).astype(np.float32)
                np.save(work / f"{qid}.rep{k:04d}.npy", R)
    log(f"{site_name}: counted {len(plan['queries'])} queries" + ("" if chunk is None else f" (replicate chunk {chunk})"))


def n_chunks(study) -> int:
    return max(1, -(-study.bootstrap // study.replicate_chunk))


def _codes(cells) -> np.ndarray:
    a = cells.to_numpy(dtype=float)
    return np.where(np.isnan(a), MISSING, a).astype(np.int16)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def describe(frame, study, site_name: str | None = None) -> dict:
    """Site summary for the report's Table 1: sizes and, per drug, missing and resistant shares."""
    from amr_identifiability.models import upstream_names

    labels = upstream_names(len(study.upstream)) + ["Yk"]
    drugs = list(study.upstream) + [study.downstream]
    out = {"records": int(len(frame)), "patients": int(frame["anon_id"].nunique()) if "anon_id" in frame else None, "drugs": []}
    for lab, drug in zip(labels, drugs):
        r = frame.get(f"R_{lab}")
        y = frame.get(f"{lab}_star")
        if r is None or y is None:
            continue
        obs = r.to_numpy() == 0
        out["drugs"].append({"node": lab, "drug": drug, "missing": float(1 - obs.mean()),
                             "tested": int(obs.sum()), "resistant": int(np.nansum(y.to_numpy()[obs] == 1))})
    if "T" in frame:
        out["periods"] = {str(int(k)): int(v) for k, v in frame["T"].value_counts().sort_index().items()}
    info = site_dir(study, site_name).joinpath("table_info.json") if site_name else None
    if info is not None and info.exists():
        out["coding"] = json.loads(info.read_text())   # orders left out, comorbidity definition
    return out


def bundle(study, site_name: str, log=print) -> Path:
    import amr_identifiability

    plan = planmod.read(study.out)
    work = site_dir(study, site_name) / "counts"
    dest = site_dir(study, site_name) / "bundle"
    dest.mkdir(parents=True, exist_ok=True)
    frame = _load_table(study, site_name)
    small = 0
    for qid, q in plan["queries"].items():
        point = work / f"{qid}.point.npz"
        if not point.exists():
            raise FileNotFoundError(f"{point}: the counts stage has not run (chunk 0)")
        d = np.load(point)
        parts = {"codes": d["codes"], "counts": d["counts"], "columns": np.array(q["columns"])}
        small += int(((d["counts"] > 0) & (d["counts"] < 5)).sum())
        if q["replicates"]:
            reps = [np.load(work / f"{qid}.rep{k:04d}.npy") for k in range(n_chunks(study))
                    if (work / f"{qid}.rep{k:04d}.npy").exists()]
            R = np.concatenate(reps) if reps else np.zeros((0, len(d["counts"])), dtype=np.float32)
            if len(R) != study.bootstrap:
                raise ValueError(f"query {qid}: {len(R)} of {study.bootstrap} bootstrap replicates are counted; "
                                 f"run every counts chunk (0 .. {n_chunks(study) - 1})")
            parts["replicates"] = R
        np.savez_compressed(dest / f"{qid}.npz", **parts)
    import duckdb
    import pandas as pd

    manifest = {
        "site": site_name, "study": study.name, "study_digest": study.digest(), "plan_digest": plan["digest"],
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "table_sha256": _sha256(site_dir(study, site_name) / "table.parquet"),
        "summary": describe(frame, study, site_name),
        "bootstrap": study.bootstrap, "seed": study.seed, "one_per_patient": study.one_per_patient,
        "cells_below_5": small,
        "software": {"amr_identifiability": amr_identifiability.__version__, "python": platform.python_version(),
                     "numpy": np.__version__, "pandas": pd.__version__, "duckdb": duckdb.__version__},
        "files": {p.name: _sha256(p) for p in sorted(dest.glob("q*.npz"))},
        "contains": "counts of combinations of categorical values only; no records, identifiers or dates",
    }
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=1))
    log(f"{site_name}: bundle with {len(plan['queries'])} queries -> {dest} ({small} non-empty cells have fewer than 5 records)")
    return dest


def load_bundle(path: Path, plan: dict) -> dict:
    """A bundle as {site, manifest, queries: {qid: (cells DataFrame, counts, replicates|None)}}, checked."""
    import pandas as pd

    path = Path(path)
    manifest = json.loads((path / "manifest.json").read_text())
    if manifest["plan_digest"] != plan["digest"]:
        raise ValueError(f"{path}: made for plan {manifest['plan_digest']}, not this plan ({plan['digest']}); "
                         "re-run the site's counts with the current plan")
    queries = {}
    for qid in plan["queries"]:
        f = path / f"{qid}.npz"
        if manifest["files"].get(f.name) != _sha256(f):
            raise ValueError(f"{f}: its hash does not match the manifest")
        d = np.load(f)
        cols = [str(c) for c in d["columns"]]
        cells = pd.DataFrame(np.where(d["codes"] == MISSING, np.nan, d["codes"]).astype(float), columns=cols)
        queries[qid] = (cells, d["counts"].astype(float), d["replicates"].astype(float) if "replicates" in d else None)
    return {"site": manifest["site"], "manifest": manifest, "queries": queries}
