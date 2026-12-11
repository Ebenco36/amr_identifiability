"""Compatibility entry point for the three-site E. coli recovery export."""

from pathlib import Path

from amr_identifiability.amr.pathogens import Pathogen
from amr_identifiability.amr.recovery_export import RecoveryExporter

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    data = root / "data/analysis"
    audit = root / "reports/observation_summary"
    exporter = RecoveryExporter(data / "ecoli_episode_input.csv", audit, Pathogen.parse("Escherichia coli"))
    print(exporter.write(data / "ecoli_recovery_input.csv", audit / "recovery_diagnosis_columns.csv"))
