# Changelog

## 0.4.0 (December 2026)

**mGraph Explorer: the package's new name**
- Distribution `mgraph-explorer`, import `mgraph_explorer`, command `mgraph`. The former names keep
  working: `import amr_identifiability` (and every submodule) returns the very same modules, and the
  `amr-mdag` command remains, so existing notebooks, scripts and pickles run unchanged.
- The tool and the antimicrobial resistance application are now two packages in one repository.
  `mgraph-explorer` (the root `pyproject.toml`, the only one to be published) is general: its
  examples are textbook m-graphs (`mgraph_explorer.examples`), and it imports nothing of the
  application. `amr-identifiability` (`apps/amr`, for the companion paper) holds the M1-M3 and
  meropenem models, the ARMD pipeline and commands, the analysis table and the teaching scenarios, and
  provides `amr-mdag` (mgraph's commands on the AMR models plus the ARMD ones). Install both with
  `pip install -e ".[tool,pipeline]" -e apps/amr`; the HPC scripts and the container do.
- The application plugs into the tool through `mgraph_explorer.plugins` (the explorer's built-in
  graphs, node descriptions, a reader for processed folders), so `amr-mdag viz` and `amr-mdag serve`
  behave as before while `mgraph viz` shows the textbook examples.
- `amr_identifiability.amr.*`, `.pipeline`, `.models`, `.analysis_table` and `.teaching` keep their
  former import paths; every other `amr_identifiability.<module>` is still the same module as
  `mgraph_explorer.<module>`. Generic helpers moved out of the AMR code: `records.one_per_cluster` and
  `records.measured_nodes`. A graph given to `Explorer` is keyed by its name (`M2`, not `M2-2`).

**Benchmark: the identification graph bank**
- `benchmarks/graph_bank.py`: 45 graphs and targets (the nine ladder rungs, five textbook full-law
  cases, and the scenarios of the missingness-benchmark 0.3.0 registry without duplicates), with their
  reference verdicts and where each comes from.
- `benchmarks/bank_identify.py`: every identification tool on the bank, on shared scope only, with
  formula exactness and run times. The HPC script queues it, and the random-graph cross-checks against
  Ananke, dosearch and flexMissing (`--oracle-graphs`, default 1,000).


**Benchmark: the foundation-model arm (H6, "confident and wrong")**
- `benchmarks/fm_methods.py`: TabPFN v2 and TabICL as imputers of a missing target (fit on recorded
  rows, predict the rest; bootstrap-refit intervals) and single-fit multiple imputation, run in their
  own environment (`scripts/setup_fm.sh`, `requirements/fm-lock.txt`) on the main run's draws.
- `submit_benchmark_hpc.sh --fm` / `--fm-only` queues it on a GPU partition; PROTOCOL.md section 4a
  states the hypothesis and the grid before the run.

**Benchmark: bounds against autobounds (L5)**
- `benchmarks/bounds_compare.py`: on every single-target graph of the bank and exact observed laws of
  random binary models, sharp worst-case bounds, bounds under the graph's implied independences
  (bilinear; certified outer and attained inner intervals), and autobounds' bounds for the graph as a
  causal model (`benchmarks/ab_worker.py`, its own environment: `scripts/setup_bounds.sh`,
  `requirements/bounds-lock.txt`). The truth must lie in every certified interval. The HPC script
  queues it as an array, one task per graph (`--skip-bounds`, `--bounds-models`, `--bounds-seconds`).

## 0.3.0 (December 2026)

**Every recovery criterion, reported and estimated on its own**
- The engine returns each recovering criterion's own formula; `estimate("theorem2")`, `"fixing"`,
  `"fixing_schedule"` and the others evaluate it. `plan()` and `estimate("auto")` label every
  estimator with the criterion and paper it computes, and compare the criteria with one another.
- `estimate("auto")` prints a table: estimator, estimate, interval, the theorem it computes, route
  agreement, and the estimators that do not apply with the condition each fails.

**Shadow variables: relevance is checked, not assumed**
- `estimate("shadow")` now tests the condition shadow identification needs, that the shadow is
  associated with the target among recorded records in every stratum (a G test per stratum,
  combined as an intersection-union test). If the data cannot show it, the tool refuses the point
  estimate and points to bounds, instead of returning a number with a "weak shadow" note. Negative
  control (a claimed shadow unrelated to the target): refused in 60 of 60 draws, where before the
  estimate was off by 0.11-0.25. Positive control: estimated, intervals covering the truth.
  `model.shadow_relevance_alpha = None` restores the old behaviour.

**Shadow variables: intervals and fitting**
- Intervals are now profile-likelihood intervals (inverting the likelihood-ratio test) for unweighted
  records, instead of the percentile bootstrap; the bootstrap remains for survey weights or clusters
  (`interval="bootstrap"`). In simulation (CDC data, 60% missing, n = 2,000) the bootstrap gave no
  interval in 6 of 40 draws and covered 70%; the profile interval always exists and covered 80%.
- EM fix: it started from the moment solution, which can put a missingness odds at exactly zero, an
  absorbing value; EM then stayed on the boundary and missing records with nowhere to go were dropped
  (the `log(0)` warnings). EM now starts inside, and never drops a missing record.
- A `sparse` note when a target value is recorded fewer than 20 times in a stratum: there the
  interval rests on large-sample theory and may cover less often than stated (80% in the case above,
  with a median of 6 such records).

**Testing and assumptions**
- `testability()` lists every independence the graph implies, testable or not (shadow conditions and
  other claims needing a value where it is missing were silently missing before).
- `fragility()` tries arrows into every indicator, not only the target's.
- Clearer reason when the pattern-model estimators do not apply (a colluder, not self-censoring).

**General use**
- The nine-step `Workflow` handles conditional targets (one set of answers per level of the given
  variables), multi-category targets (every category) and the study's `max_levels`.

**Cross-checks and benchmark**
- `tools/oracle/flexmissing_check.py`: against flexMissing (Guo & Nabi 2026) on random m-graphs;
  `tools/oracle/flexmissing_census.py`: its estimates on the census levels.
- `benchmarks/`: the tool paper's pre-specified benchmark (seven public datasets, nine rungs of
  missingness; dosearch, Ananke, flexMissing, midoc, DAGitty, mice, Amelia, missForest), with
  `scripts/submit_benchmark_hpc.sh` to run it on a SLURM cluster.
