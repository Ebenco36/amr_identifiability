"""Slurm scripts for the pipeline, each stage a job (counts as an array), run in an Apptainer image.

    amr-mdag pipeline slurm study.toml --site Stanford    -> runs/<study>/slurm/site_Stanford/
    amr-mdag pipeline slurm study.toml --central          -> runs/<study>/slurm/central/

Each folder has one sbatch script per stage and submit.sh, which submits them with
--dependency=afterok so each stage starts only when the one before it succeeded. A site's
counts stage is a job array: one task per chunk of bootstrap replicates.

[slurm] settings: partition, account, qos, time, mem, cpus, container (path to the .sif image;
without one, `setup` lines run instead, e.g. "module load python/3.12" and "source .venv/bin/activate"),
bind (extra paths to bind into the container), mail.
"""

from __future__ import annotations

import shlex
from pathlib import Path

from .site import n_chunks

STAGES = {
    "ingest": {"mem": "32G", "cpus": 8, "time": "04:00:00"},
    "table": {"mem": "16G", "cpus": 2, "time": "01:00:00"},
    "counts": {"mem": "16G", "cpus": 2, "time": "02:00:00"},
    "bundle": {"mem": "8G", "cpus": 1, "time": "00:30:00"},
    "plan": {"mem": "8G", "cpus": 2, "time": "01:00:00"},
    "combine": {"mem": "32G", "cpus": 4, "time": "08:00:00"},
    "report": {"mem": "4G", "cpus": 1, "time": "00:20:00"},
}


def _header(study, stage: str, name: str, log_dir: Path, array: str | None = None) -> list[str]:
    cfg = study.slurm or {}
    res = _resources(study, stage)
    lines = ["#!/bin/bash", f"#SBATCH --job-name={name}", f"#SBATCH --output={log_dir}/%x_%A{'_%a' if array else ''}.out",
             f"#SBATCH --time={res.get('time', cfg.get('time', '02:00:00'))}", f"#SBATCH --mem={res.get('mem', cfg.get('mem', '8G'))}",
             f"#SBATCH --cpus-per-task={res.get('cpus', cfg.get('cpus', 1))}"]
    for key in ("partition", "account", "qos"):
        if cfg.get(key):
            lines.append(f"#SBATCH --{key}={cfg[key]}")
    if cfg.get("mail"):
        lines += [f"#SBATCH --mail-user={cfg['mail']}", "#SBATCH --mail-type=FAIL,END"]
    if array:
        lines.append(f"#SBATCH --array={array}")
    lines += ["set -euo pipefail", "export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-1}"]
    return lines


def _resources(study, stage: str) -> dict:
    cfg = study.slurm or {}
    return {**STAGES[stage], **(cfg.get(stage) or {})}


def _duckdb_memory(study) -> str:
    """DuckDB's limit for the ingest job: 80% of the job's memory, leaving room for Python."""
    mem = str(_resources(study, "ingest")["mem"]).upper().rstrip("B")
    unit = mem[-1] if mem[-1] in "KMGT" else "M"
    value = float(mem[:-1] if mem[-1] in "KMGT" else mem)
    gb = value * {"K": 1 / 1024 ** 2, "M": 1 / 1024, "G": 1, "T": 1024}[unit]
    return f"{max(1, int(gb * 0.8))}GB"


def _runner(study) -> str:
    cfg = study.slurm or {}
    if cfg.get("container"):
        binds = [str(Path(study.source).parent), str(study.out)] + [s.raw or s.processed or s.table for s in study.sites if (s.raw or s.processed or s.table)]
        binds += cfg.get("bind", [])
        bind = ",".join(sorted({str(Path(b).resolve()) for b in binds if b}))
        return f"apptainer exec --cleanenv --bind {shlex.quote(bind)} {shlex.quote(cfg['container'])} amr-mdag"
    return "amr-mdag"


def _setup(study) -> list[str]:
    cfg = study.slurm or {}
    return [] if cfg.get("container") else list(cfg.get("setup", []))


def write_site(study, site: str) -> Path:
    study.site(site)
    folder = study.out / "slurm" / f"site_{site}"
    logs = folder / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    run, cfg = _runner(study), shlex.quote(study.source)
    q = shlex.quote(site)
    scripts = {
        "1_ingest.sbatch": _header(study, "ingest", f"amr_{site}_ingest", logs) + _setup(study)
        + [f'{run} pipeline site {cfg} --site {q} --stage ingest --memory {_duckdb_memory(study)} --threads ${{SLURM_CPUS_PER_TASK}}'],
        "2_table.sbatch": _header(study, "table", f"amr_{site}_table", logs) + _setup(study)
        + [f"{run} pipeline site {cfg} --site {q} --stage table"],
        "3_counts.sbatch": _header(study, "counts", f"amr_{site}_counts", logs, array=f"0-{n_chunks(study) - 1}") + _setup(study)
        + [f"{run} pipeline site {cfg} --site {q} --stage counts --chunk ${{SLURM_ARRAY_TASK_ID}}"],
        "4_bundle.sbatch": _header(study, "bundle", f"amr_{site}_bundle", logs) + _setup(study)
        + [f"{run} pipeline site {cfg} --site {q} --stage bundle"],
    }
    for name, lines in scripts.items():
        (folder / name).write_text("\n".join(lines) + "\n")
    (folder / "submit.sh").write_text("\n".join([
        "#!/bin/bash", "# Submit the site stages in order; each starts only when the one before it succeeded.",
        f"# The plan must exist first: {study.out}/plan.json (copy it from the coordinator).", "set -euo pipefail",
        'cd "$(dirname "$0")"',
        "j1=$(sbatch --parsable 1_ingest.sbatch)",
        "j2=$(sbatch --parsable --dependency=afterok:$j1 2_table.sbatch)",
        "j3=$(sbatch --parsable --dependency=afterok:$j2 3_counts.sbatch)",
        "j4=$(sbatch --parsable --dependency=afterok:$j3 4_bundle.sbatch)",
        'echo "submitted: ingest $j1, table $j2, counts $j3 (array), bundle $j4"',
        f'echo "when done, send {study.out}/sites/{site}/bundle/ to the coordinator"', ""]))
    (folder / "submit.sh").chmod(0o755)
    return folder


def write_central(study, bundles: list[str] | None = None) -> Path:
    folder = study.out / "slurm" / "central"
    logs = folder / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    run, cfg = _runner(study), shlex.quote(study.source)
    bundle_args = " ".join(shlex.quote(b) for b in (bundles or [str(study.out / "sites" / s.name / "bundle") for s in study.sites]))
    scripts = {
        "1_plan.sbatch": _header(study, "plan", "amr_plan", logs) + _setup(study) + [f"{run} pipeline plan {cfg}"],
        "2_combine.sbatch": _header(study, "combine", "amr_combine", logs) + _setup(study) + [f"{run} pipeline combine {cfg} --bundles {bundle_args}"],
        "3_report.sbatch": _header(study, "report", "amr_report", logs) + _setup(study) + [f"{run} pipeline report {cfg}"],
    }
    for name, lines in scripts.items():
        (folder / name).write_text("\n".join(lines) + "\n")
    (folder / "submit_plan.sh").write_text("#!/bin/bash\nset -euo pipefail\ncd \"$(dirname \"$0\")\"\nsbatch 1_plan.sbatch\n"
                                           "echo 'when done, send plan.json to every site'\n")
    (folder / "submit_combine.sh").write_text("#!/bin/bash\nset -euo pipefail\ncd \"$(dirname \"$0\")\"\n"
                                              "j1=$(sbatch --parsable 2_combine.sbatch)\nj2=$(sbatch --parsable --dependency=afterok:$j1 3_report.sbatch)\n"
                                              "echo \"submitted: combine $j1, report $j2\"\n")
    for f in ("submit_plan.sh", "submit_combine.sh"):
        (folder / f).chmod(0o755)
    return folder
