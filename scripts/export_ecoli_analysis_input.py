"""Compatibility entry point for the audited three-site E. coli episode export."""

from pathlib import Path

from amr_identifiability.amr.episode_export import EpisodeExporter
from amr_identifiability.amr.observation import SITES
from amr_identifiability.amr.pathogens import Pathogen
from amr_identifiability.amr.workflow import DEFAULT_COHORT, DEFAULT_OUTCOMES, DEFAULT_RAW

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    exporter = EpisodeExporter(root / DEFAULT_COHORT, root / DEFAULT_OUTCOMES,
                               root / "reports/observation_summary", root / DEFAULT_RAW,
                               SITES, Pathogen.parse("Escherichia coli"))
    print(exporter.write(root / "data/analysis/ecoli_episode_input.csv"))
