# scripts/

| Group | Files | What they are |
|---|---|---|
| **Run on a cluster** | `submit_meropenem_hpc.sh` | the ARMD meropenem analysis as a SLURM dependency graph (the tool paper's benchmark is in the mgraph-explorer repository) (`HPC_USAGE.md`) |
| **ARMD inputs** | `export_ecoli_analysis_input.py`, `export_ecoli_recovery_input.py`, `build_ecoli_opportunities.py`, `build_unified_antibiotic_registry.py`, `summarize_cohort.py`, `diagnose_ecoli_eligibility.py` | build and describe the episode-level inputs from the raw ARMD files (patient-level data: run only where the data-use agreements allow) |
| **ARMD analysis** | `build_meropenem_notebooks.py`, `validate_meropenem_pipeline.py`, `meropenem_benchmark.py` | the meropenem notebooks, the pipeline's validation checks, timing |
| **Audit trail** | `audit_*.py`, `build_stage*.py`, `verify_raw_history_zero_days_cascade_verify.py` | the staged audit of the ARMD cohort (eligibility, linkage, history semantics, provenance), kept so every derived variable can be traced to its source; numbered by stage |

Everything a user of the package needs is the `amr-mdag` command (`amr-mdag --help`) and the
Python API; these scripts are for the ARMD study and its reproducibility.
