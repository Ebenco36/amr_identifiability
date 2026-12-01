"""Pathogen-scoped ARMD missingness reports and analysis inputs."""

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

from .observation import SITES, observation_summary, write_report
from .pathogens import Pathogen

DEFAULT_COHORT = Path("reports/audit/step05c1_v1/integrated_clinical_cohort.csv")
DEFAULT_OUTCOMES = Path("reports/audit/step05c3d_v1/antibiotic_outcomes_provisional.csv")
DEFAULT_RAW = Path("../amr_cascade_platform/data/raw")


@dataclass(frozen=True)
class SurveillanceWorkflow:
    pathogen: Pathogen
    cohort: Path = DEFAULT_COHORT
    outcomes: Path = DEFAULT_OUTCOMES
    raw_root: Path = DEFAULT_RAW
    sites: tuple[str, ...] = SITES
    prior_drugs: tuple[str, ...] | None = None

    @contextmanager
    def selected_inputs(self):
        """Scope both tables independently before any join on an episode key."""
        with TemporaryDirectory() as temp, duckdb.connect() as db:
            paths = []
            for role, path in (("cohort", self.cohort), ("outcomes", self.outcomes)):
                src = db.read_csv(str(path), all_varchar=True, quotechar='"', escapechar='"')
                src.create_view("input_rows", replace=True)
                label = next((c for c in ("pathogen", "organism", "target_organism") if c in src.columns), None)
                if label is None and self.pathogen.name != "Escherichia coli":
                    raise ValueError(f"{role} needs a pathogen or organism column to select {self.pathogen.name}; "
                                     "the legacy unlabelled inputs are E. coli only")
                if label is None and tuple(self.sites) == tuple(SITES):
                    paths.append(path)
                    continue
                where = "source_site IN (SELECT unnest($1))"
                params = [list(self.sites)]
                if label:
                    where += f" AND regexp_matches(lower(trim({label})), $2)"
                    params.append(self.pathogen.pattern)
                output = Path(temp) / f"{role}.csv"
                db.execute(f"COPY (SELECT * FROM input_rows WHERE {where}) TO ${len(params)+1} (HEADER)",
                           [*params, str(output)])
                if not db.execute("SELECT EXISTS (FROM read_csv(?, all_varchar=true))", [str(output)]).fetchone()[0]:
                    raise ValueError(f"No {self.pathogen.name} rows in {role} for the selected sites")
                paths.append(output)
            yield tuple(paths)

    def _report(self, inputs, out, drugs, options):
        summary = observation_summary(*inputs, raw_root=self.raw_root, sites=self.sites,
                                      pathogen=self.pathogen, prior_drugs=self.prior_drugs, **options)
        summary.settings["source_cohort"] = str(self.cohort)
        summary.settings["source_outcomes"] = str(self.outcomes)
        write_report(summary, out, drugs=drugs)
        return summary

    def missingness(self, destination, drugs=("ceftriaxone", "cefepime", "meropenem"), **options):
        with self.selected_inputs() as inputs:
            return self._report(inputs, destination, drugs, options)

    def generate(self, destination, drugs, audit_dir=None, episodes_only=False):
        from .episode_export import EpisodeExporter
        from .recovery_export import RecoveryExporter

        destination = Path(destination)
        if destination.resolve() in (self.cohort.resolve(), self.outcomes.resolve()):
            raise ValueError("Choose an output path distinct from the cohort and outcomes")
        with TemporaryDirectory() as temp, self.selected_inputs() as inputs:
            scratch = Path(temp)
            audit = Path(audit_dir) if audit_dir else scratch / "audit"
            self._report(inputs, audit, drugs, {})
            episodes = Path(destination) if episodes_only else scratch / "episodes.csv"
            EpisodeExporter(*inputs, audit, self.raw_root, self.sites, self.pathogen, self.prior_drugs).write(episodes)
            if not episodes_only:
                RecoveryExporter(episodes, audit, self.pathogen, tuple(drugs)).write(destination)
        return destination
