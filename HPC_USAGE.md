# Running the analysis on HPC

How to run the meropenem analysis, the tests of the six models, the same models for every
downstream antibiotic, and the step-by-step notebooks on a SLURM cluster. Follow it top to bottom.

## 1. Before you start

You need SSH access to a SLURM cluster and, on it:

```bash
which sbatch squeue sacct     # SLURM
python3.12 --version          # Python 3.12 (the lock file is for 3.12)
node --version                # Node.js 18 or later: the identification engine runs in Node
```

If `node` is missing, find a module (`module avail node`) and pass it with `--node-module`, or
install Node in your home directory and pass its `bin` folder with `--node-bin`.

## 2. Set up the project (one-time)

```bash
git clone <this repository> amr_identifiability
git clone https://github.com/Ebenco36/mgraph_explorer mgraph-explorer   # the tool, next to it (optional, see below)
cd amr_identifiability
```

The submit script creates `.venv` and installs the exact package versions the test suite passed
with (`requirements/hpc-lock.txt`, Linux, Python 3.12), then two packages: the tool,
`mgraph-explorer` (command `mgraph`), and the antimicrobial resistance application built on it,
`amr-identifiability`, this repository (command `amr-mdag`, which every step below uses). The tool
comes from a checkout next to this one when there is one, otherwise from GitHub (release v0.5.0);
`MGRAPH_EXPLORER=<path or pip requirement>` chooses another. It reinstalls only when
`pyproject.toml`, the tool's source or the lock file changed. Run it from the login node, which has internet
access. `--unpinned` installs from `pyproject.toml` instead.

## 3. The configuration

One file controls the analysis: `config/analysis.toml`. Every command and the submit script read
it.

| Section | What it sets |
|---|---|
| `[inputs]` | the input files (below) |
| `[columns]` | column names, for an export that uses other names (standard name = this file's column) |
| `[[drop]]` | context variables left out at some hospitals, with the reason; the reason is printed in every report |
| `[routine_start]` | laboratory-confirmed first routine-testing years (otherwise derived from the data) |
| `[settings]` | `covariate_weights`, `intermediate`, `propensity`, `small_cell` |

The production configuration leaves nursing-facility history (N) out at ECUH and UTSW, where it is
recorded for 9.6% and 1.9% of eligible episodes; the evidence is `reports/nursing_history`
(`amr-mdag nursing-check`). Stanford keeps it.

```bash
amr-mdag config show          # what the run will use
amr-mdag config check         # refuse a misspelt section, key or value
```

Every output carries the configuration's fingerprint (`amr-mdag config fingerprint`). A re-run skips
a stage only when its output exists **and** was made under the same configuration, so editing the
configuration recomputes exactly what it changes.

## 4. Place the input

```
data/analysis/ecoli_recovery_input.csv                            one row per eligible episode, five drugs
data/analysis/ecoli_recovery_input_all.csv                        the same, every antibiotic (families)
reports/audit/step05c3d_v1/antibiotic_outcomes_provisional.csv   every antibiotic's result per episode (screen)
```

They hold patient-level data: copy them only to storage your data-use agreements allow, readable by
you alone (`chmod 600`; the pre-flight check warns otherwise). Or build them on the cluster:
`--build-input` (`amr-mdag recovery-input`, needs the raw ARMD files) and `--build-wide-input`
(`amr-mdag recovery-input --drugs all`). Locally the wide input is built from the episode export:

```bash
amr-mdag recovery-input --episodes data/analysis/ecoli_episode_input.csv --audit-dir reports/observation_summary \
    --out data/analysis/ecoli_recovery_input_all.csv --drugs all
```

Its meropenem, ceftriaxone, cefazolin, cefepime and ceftazidime columns are identical to the
five-drug input's.

## 5. What runs where

Measured on the development Mac (Apple M4 Pro, 14 cores, 24 GB) on 1 December 2026:

| Stage | Cost | Where |
|---|---|---|
| everything except the engine searches | about 20 minutes, one core | the Mac is enough (`--local --skip-identify`) |
| engine searches, revisions *drafted* and *covariates* | 36 searches in 3 seconds | the Mac is enough |
| engine searches, revision *full*, models M_base, M0, M1, M4 | each still running at its 5-minute cap; one core and about 400 MB each | the HPC, with long searches |

Under the production configuration the engine agrees with the gated formula for drafted and covariates
(M_base, M0, M1, M4 identified at every hospital; M2 and M3 not). Only the full revision needs long searches:

```bash
bash scripts/submit_meropenem_hpc.sh --node-module nodejs/20 --account PROJECT \
    --revisions full --search-seconds 14400 --identify-time 24:00:00
```

Every other stage recomputes cheaply on the cluster. To bring the searches back, copy
`reports/meropenem_analysis/identification/*_full.csv` into the same folder here and run
`amr-mdag meropenem-tests combine`. The configuration's fingerprint is computed from the inputs'
*content*, so the parts count as current here as long as the cluster used identical copies of the data.

## 6. Check, rehearse, run

```bash
amr-mdag preflight --slurm                                   # everything checked; nothing queued
bash scripts/submit_meropenem_hpc.sh --local --skip-identify # optional: every stage here, in order
tmux new -s amr                                              # or: screen -S amr
bash scripts/submit_meropenem_hpc.sh --node-module nodejs/20 [--partition main] [--account PROJECT]
```

The pre-flight check covers the configuration, Python packages, Node, SLURM, every input against
the data contract, how often each left-out variable is recorded, file permissions, free disk space,
and which existing outputs are current. The submit script runs it first and stops on a failure.

Do **not** `sbatch` the submit script: it takes seconds and only queues jobs. It queues:

| Job | What it does | Typical time |
|---|---|---|
| screen | every ordered pair of the 42 antibiotics: reporting and result links | seconds |
| analysis | prevalence, bounds and sensitivity per hospital, period and model | minutes |
| tests (array, 9 tasks) | every testable claim of the six models, per hospital and revision | minutes per task |
| identify (array, 9 tasks) | the general engine on every model, per hospital and revision | up to hours per task |
| combine | merges the tests and the identification verdicts | minutes |
| design | the cheapest measurements and laboratory statements that identify the prevalence; the engine confirms each cheapest plan | up to hours |
| families | each downstream drug's upstream set, chosen on half the patients and confirmed on the other half | seconds |
| family (array, 42 tasks) | the six models for one downstream drug each; tasks beyond the number of families exit at once | minutes per task |
| fcombine | one overview across the families | seconds |
| nursing | does nursing history matter where it is recorded (Stanford) | minutes |
| notebooks | builds and runs the step-by-step notebooks (C1, C2, M1 ... M5) | minutes |

A job that needs another's results waits for its success (`afterok`). A job that only reads what
exists (combine, fcombine, notebooks) waits for the others to end, done or not (`afterany`), so a
timed-out engine search never blocks the reports. `--dry-run` prints the `sbatch` commands.

Each submission writes its job scripts, task lists, pre-flight report and a manifest (configuration
fingerprint, commit, lock file, inputs) to `logs/meropenem/run_<date_time>/`; job logs are in
`logs/meropenem/`. Watch with `squeue -u $USER`.

## 7. Results

```
reports/meropenem_analysis/summary.md           prevalence, bounds, sensitivity (disclosure-controlled)
reports/meropenem_analysis/graph_tests.md       the models tested against the data, and identification
reports/meropenem_analysis/*.csv                the tables behind both
reports/meropenem_analysis/design/design.md     what would make each hospital identified
reports/nursing_history/summary.md              does nursing history matter where it is recorded
reports/cascade_screen/summary.md               every pair of antibiotics
reports/cascade_families/summary.md             the upstream set of each downstream drug
reports/families/overview.md                    every family: prevalence, bounds, identification, tests
reports/families/<drug>/summary.md              one family, in the meropenem report's form
reports/meropenem_notebooks/C1, C2, M1 ... M5   the analysis step by step
```

Every report opens with its configuration fingerprint and, where variables are left out, a table of
what was left out at which hospital and why. Counts below 11 are withheld in every report and
notebook, and cells that would reveal them by subtraction are rounded. The notebooks read only
these results, never records. Check the data-use agreements before moving any of them off the
cluster.

## 8. Options worth knowing

| Option | Use |
|---|---|
| `--config PATH` | another configuration |
| `--sites stanford,ecuh` | some hospitals only |
| `--revisions drafted,covariates` | some graph revisions only (`full` adds every revision the tests ask for) |
| `--search-seconds 7200 --identify-time 48:00:00` | longer identification searches |
| `--mem 64 --time 08:00:00` | more memory or time per job |
| `--skip-identify`, `--skip-tests`, `--skip-notebooks`, `--skip-analysis`, `--skip-screen`, `--skip-families`, `--skip-design`, `--skip-nursing` | leave a stage out |
| `--family-tests drafted` | test the families under some revisions only |
| `--force` | recompute every stage |

## 9. The tool paper's benchmark

The benchmark of the methods paper (public data only) moved with the tool to the mgraph-explorer
repository: see `docs/HPC_BENCHMARK.md` and `scripts/submit_benchmark_hpc.sh` there.
