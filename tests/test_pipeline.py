"""The end-to-end pipeline on two simulated sites: plan, site stages, bundles, combine, report, Slurm scripts."""

import json

import numpy as np
import pytest

from amr_identifiability.models import build_model
from mgraph_explorer.adapters.dagitty import dagitty_available
from mgraph_explorer.identification.engine import layers
from mgraph_explorer.estimation.prevalence import estimate_layers
from mgraph_explorer.simulation.models import RandomModel

from samples import sample

pd = pytest.importorskip("pandas")
pytestmark = pytest.mark.skipif(not dagitty_available(), reason="needs R with dagitty and jsonlite")

CONFIG = """
[study]
name = "pipeline test"
seed = 11
output = "run"

[cascade]
upstream = ["ampicillin"]
downstream = "meropenem"

[models]
use = ["M1", "M3"]

[analysis]
bootstrap = 20
replicate_chunk = 8
permutations = 99

[sensitivity]
lambdas = [-1, 0, 1]
prior = {{ normal = [0.0, 0.5] }}

[[sites]]
name = "North"
table = "{north}"

[[sites]]
name = "South"
table = "{south}"
"""


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    from amr_identifiability import pipeline

    tmp = tmp_path_factory.mktemp("pipeline")
    g = build_model("M1", 1)
    tables = {}
    for k, name in enumerate(("north", "south")):
        t = sample(RandomModel(g, seed=20 + k), 6000, seed=30 + k)
        t["anon_id"] = [f"P{name}{i // 2}" for i in range(len(t))]     # two orders per patient
        tables[name] = tmp / f"{name}.csv"
        t.to_csv(tables[name], index=False)
    cfg = tmp / "study.toml"
    cfg.write_text(CONFIG.format(north=tables["north"], south=tables["south"]))
    study = pipeline.load(cfg)
    log = []
    report = pipeline.run(study, log=log.append)
    return study, report, tables, g, log


def test_bundles_hold_counts_only(run):
    study, _, _, _, _ = run
    for site in ("North", "South"):
        folder = study.out / "sites" / site / "bundle"
        manifest = json.loads((folder / "manifest.json").read_text())
        assert manifest["contains"].startswith("counts")
        for f in folder.glob("q*.npz"):
            d = np.load(f)
            assert set(d.files) <= {"codes", "counts", "columns", "replicates"}
            assert "anon_id" not in [str(c) for c in d["columns"]]
            assert d["codes"].dtype == np.int16


def test_site_results_equal_the_direct_analysis_of_the_rows(run):
    study, _, tables, g, _ = run
    res = json.loads((study.out / "results.json").read_text())
    lay = layers(g, "Yk")
    for site, key in (("North", "north"), ("South", "south")):
        rows = pd.read_csv(tables[key])
        direct = estimate_layers(g, rows, "Yk", lay, bootstrap=0)
        got = res["models"]["M1"]["targets"]["Yk"]["scopes"][site]["estimates"]["estimates"]
        for k, v in direct["estimates"].items():
            if v["value"] is not None:
                assert got[k]["value"] == pytest.approx(v["value"], abs=1e-9), (site, k)


def test_combined_estimate_is_the_site_size_weighted_average(run):
    study, *_ = run
    res = json.loads((study.out / "results.json").read_text())
    sc = res["models"]["M1"]["targets"]["Yk"]["scopes"]
    n = {s: res["sites"][s]["summary"]["records"] for s in ("North", "South")}
    for k, v in sc["All sites"]["estimates"]["estimates"].items():
        if v["value"] is None:
            continue
        expect = sum(n[s] * sc[s]["estimates"]["estimates"][k]["value"] for s in n) / sum(n.values())
        assert v["value"] == pytest.approx(expect, abs=1e-12)
        assert v["interval"] is not None and v["interval"][0] <= v["value"] + 0.05


def test_m3_is_reported_as_not_recoverable_with_complete_cases_only(run):
    study, *_ = run
    res = json.loads((study.out / "results.json").read_text())
    t = res["models"]["M3"]["targets"]["Yk"]
    assert t["layers"]["theorem3"]["applies"]
    assert set(t["scopes"]["North"]["estimates"]["estimates"]) == {"complete_cases"}


def test_tests_run_per_site_and_pooled_with_holm(run):
    study, *_ = run
    res = json.loads((study.out / "results.json").read_text())
    t = res["models"]["M1"]["targets"]["Yk"]
    for scope in ("North", "South", "All sites"):
        results = [r for r in t["scopes"][scope]["tests"]["conditional"] if r and r.get("df")]
        assert results and all("pHolm" in r and r["pHolm"] >= r["pUsed"] for r in results)


def test_report_and_tables(run):
    study, report, *_ = run
    text = report.read_text()
    assert "Analysis decisions" in text and "Provenance" in text and "<svg" in text
    for name in ("estimates", "tests", "differences", "sensitivity", "sample", "decisions"):
        assert (report.parent / "tables" / f"{name}.csv").exists()


def test_a_bundle_from_another_plan_is_refused(run):
    from amr_identifiability.pipeline import combining as combine_mod
    from amr_identifiability.pipeline import planning as plan_mod
    from amr_identifiability.pipeline.site import load_bundle

    study, *_ = run
    plan = plan_mod.read(study.out)
    bundle = study.out / "sites" / "North" / "bundle"
    with pytest.raises(ValueError, match="plan"):
        load_bundle(bundle, {**plan, "digest": "0000"})
    f = next(bundle.glob("q*.npz"))
    original = f.read_bytes()
    try:
        f.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
        with pytest.raises(ValueError, match="hash"):
            load_bundle(bundle, plan)
    finally:
        f.write_bytes(original)
    assert combine_mod.ALL == "All sites"


def test_slurm_scripts_chain_the_stages(run):
    from amr_identifiability.pipeline import slurm

    study, *_ = run
    folder = slurm.write_site(study, "North")
    counts = (folder / "3_counts.sbatch").read_text()
    assert "#SBATCH --array=0-2" in counts and "--chunk ${SLURM_ARRAY_TASK_ID}" in counts
    submit = (folder / "submit.sh").read_text()
    assert "--dependency=afterok:$j1" in submit and "--dependency=afterok:$j3" in submit
    central = slurm.write_central(study)
    assert "pipeline combine" in (central / "2_combine.sbatch").read_text()


def test_the_plan_is_the_same_whatever_the_hash_seed(run, tmp_path):
    """Sites must be able to rebuild exactly the plan they were sent."""
    import os
    import subprocess
    import sys

    study, *_ = run
    digests = set()
    for seed in ("1", "2"):
        code = ("import sys; from amr_identifiability import pipeline; from amr_identifiability.pipeline import planning; "
                "s = pipeline.load(sys.argv[1]); print(planning.make(s, progress=lambda m: None)['digest'])")
        out = subprocess.run([sys.executable, "-c", code, study.source], capture_output=True, text=True,
                             env={**os.environ, "PYTHONHASHSEED": seed}, check=True)
        digests.add(out.stdout.strip())
    assert len(digests) == 1
