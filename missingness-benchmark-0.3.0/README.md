# Missingness Benchmark 0.3.0

Modular research implementation for comparing missing-data identification, estimation, diagnostics and partial identification. Replaces the large notebook with an installable package; it is a production-oriented development build, **not a fully validated publication release**.

## Quick start for Jupyter

Open `benchmark_validation.ipynb` in the extracted project root. Select your existing Python 3.12 kernel. Follow the notebook in order; restart after editable installation and after any upstream source change. The archive uses a hyphenated project directory to avoid shadowing the import name. Do not extract over the older release.

## Native shadow repair (explicit opt-in)

`missingness-benchmark shadow-check` inspects the upstream source without editing it. If it reports `patch_available`, review the proposed patch, then run `missingness-benchmark shadow-repair` only if you intend to modify that upstream installation. The repair refuses unknown source layouts, backs up the source and checks syntax. Restart the notebook and rerun the tests. The native source SHA-256 is recorded in new run manifests. This is not an upstream release or a substitute for testing.

## Installation (existing Python 3.12 environment)

Extract the archive, open a terminal in `missingness-benchmark-0.3.0`, then run:

```bash
python -m pip install -e '.[data,test]'
missingness-benchmark doctor
python -m pytest -q
```

Keep your existing mGraph Explorer 0.3.0 and PyAnanke 0.6.1 installations. If missing, install mGraph Explorer from your own checked-out `amr_identifiability` repository (`python -m pip install -e /path/to/amr_identifiability`) and Ananke with `python -m pip install 'pyananke==0.6.1'`. The core package does not reinstall either automatically. The R backend uses the `Rscript` on PATH. The previously installed R packages are `flexMissing`, `dosearch`, `midoc`, `mice`, `missForest`, `norm`, and `jsonlite` (plus their dependencies). Verify them using `doctor`; this command only inspects the environment.

## Run

```bash
missingness-benchmark pilot --max-cases 10 --scenarios G01 G03 G05 G19 G24
```

The pilot is explicitly exploratory. Run the same command again to resume. `--csv /path/to/reference.csv` uses a local complete dataset instead of downloading UCI 891. The `examples/run_benchmark.py` file provides the equivalent class-based workflow. In Jupyter, import the package instead of copying class definitions. `max_cases` limits pending cases in registry order, not the number of distinct graphs.

```python
from missingness_benchmark import *
config = BenchmarkConfig()
dataset = ReferenceDataset.from_uci(config.dataset_id, config.target)
registry = default_registry(config.target)
generator = MissingnessGenerator(dataset, registry)
environment = EnvironmentValidator()
print(environment.validate())
profile = ExecutionProfile(name="development_exploratory", sample_sizes=(5000,), repetitions=2, require_validation=False)
factory = BenchmarkFactory(config, dataset, registry, generator, environment)
engine = factory.create(profile)
engine.execute(max_cases=10)
results = BenchmarkResults(engine)
SoftwareCoverage(results).report()
tables = StatisticalEvaluator(results).evaluate()
report = StatisticalPerformanceReport(tables["estimation_performance"])
report.error_curve("G05", save=True)
```

Graph SVGs (requires the native mGraph Explorer visualization interface and its dependencies):

```python
viewer = GraphViewer(registry)
viewer.show("G05", save=True)
viewer.compare("G29")
```

## Structure

- `config.py`: immutable profiles, deterministic seeds, sharding.
- `data.py`: reference dataset, audit, integrity checks.
- `graphs.py`, `scenarios.py`: all 38 scenario identifiers, true versus analysis graphs, graph compiler, assumption inventory. Advanced reference verdicts intentionally marked UNKNOWN where not independently established.
- `simulation.py`: empirical and synthetic populations, calibrated Bernoulli missingness, latent causes, dependent indicators, shadow rank control, observed-only input.
- `adapters/`: ten class-based adapters for nine software/method families; separate R scripts. Native symbolic decisions are not treated as numerical estimates.
- `engine.py`: SQLite results, source-hashed manifest, deterministic checkpoints, explicit exploratory versus reviewed execution gate.
- `metrics.py`: method coverage, bias, MAE, RMSE, paired comparisons, identification scope, interval containment, diagnostic rejection rates, runtime.
- `validation.py`: independent basic recovery and simulation audits, native smoke-test harness and acceptance checks.
- `reporting.py`: SVG graphs/curves and CSV exports.
- `patches/`: proposed native shadow solver patch; not automatically applied.
- `tests/`: local core and optional native regression tests.

## Scientific and engineering limitations

This is a consolidated rewrite, not a byte-for-byte export of every notebook cell or class. The main pipeline is included; specialized sensitivity/measurement-design workflows, complete publication figures, full independent recovery formula bank, formal assumption-robustness rankings and native do-search expression evaluation/MIDOC imputation are not implemented. MIDOC diagnostic graph syntax and marginal analysis require local testing. FlexMissing and do-search graph translation require native validation. The adapter rank safeguard rejects rank-deficient shadow recovery before invoking the native solver; that is not proof the native library itself has been fixed. The proposed patch checks the normalized matrix in each stratum before optimization. Apply only after inspecting your local source, then run the native regression test. The tests do not establish mathematical correctness of every advanced graph reference.

The synthetic generator uses generic logistic structural models, not exact published parameterizations. The empirical reference prevalence is a finite-sample truth, not a national population estimate. All source clinical columns remain available in the separately masked clinical frame; extended-information analysis is not the same information regime as graph-only analysis. G27 is a duplicated-record algebraic control and is excluded from ordinary estimation profiles. G21 is a structural duplicate. Dedicated CI endpoints G37/G38 are explicitly unsupported until prespecified. Confidence interval containment against the realized complete sample is not automatically nominal superpopulation coverage. Method coverage denominators are dispatched cases, not all planned cases; inspect completeness separately. SQLite is recommended for local storage; use separate databases per HPC worker on network filesystems. No automatic worker launching or Python-process hard timeout is provided. R subprocesses have timeouts. Avoid treating exploratory rankings as scientific conclusions.

## Tests performed for this archive

Core tests run in Python 3.13 with synthetic reference data; native packages and R are not installed in the build environment. Local tests on Python 3.12 and all nine native families are required before publication. See `VALIDATION.md`.
