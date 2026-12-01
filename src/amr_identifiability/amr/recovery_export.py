"""Export one row per culture for the four-upstream, meropenem recovery analysis."""

import csv
import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb

from .episode_export import identifier, literal
from .pathogens import Pathogen

DRUGS = ("ceftriaxone", "cefazolin", "cefepime", "ceftazidime", "meropenem")
COVARIATES = {
    "sex_code": "B",
    "adi": "source_adi_raw",
    "care_setting": "W",
    "prior_antibiotic_90d": "A_rec",
    "prior_resistance_365d": "PR_rec",
    "prior_nursing_365d": "N_rec",
    "any_prior_comorbidity": "C_rec",
}


def diagnosis_columns(labels):
    """Map source labels to unique ASCII identifiers of at most 63 characters."""
    stems = {}
    for label in labels:
        ascii_label = unicodedata.normalize("NFKD", label).encode("ascii", "ignore").decode()
        slug = re.sub(r"[^a-z0-9]+", "_", ascii_label.lower()).strip("_")
        stems[label] = "dx_prior_" + slug
    frequencies = Counter(stems.values())
    names = {}
    for label, stem in stems.items():
        if len(stem) > 63 or frequencies[stem] > 1 or stem == "dx_prior_":
            digest = hashlib.sha256(label.encode()).hexdigest()[:10]
            stem = stem[:52].rstrip("_") + "_" + digest
        names[label] = stem
    if len(set(names.values())) != len(names):
        raise ValueError("Diagnosis headers collide after normalization")
    return names


def check_diagnoses(db, names, reference):
    """Reconcile positives, documented negatives and unknowns for each site and label."""
    labels = list(names)
    for offset in range(0, len(labels), 40):
        batch = labels[offset:offset + 40]
        expressions = []
        for label in batch:
            column = names[label]
            expressions.extend([f"count(*) FILTER (WHERE {column}='1')",
                                f"count(*) FILTER (WHERE {column}='0')",
                                f"count(*) FILTER (WHERE {column} IS NULL)"])
        for site, *counts in db.sql(f"SELECT hospital,{','.join(expressions)} FROM saved GROUP BY hospital").fetchall():
            for i, label in enumerate(batch):
                if tuple(counts[3*i:3*i+3]) != reference[site, label]:
                    raise ValueError(f"Diagnosis values disagree at {site} for {label}")


@dataclass(frozen=True)
class RecoveryExporter:
    episodes: Path
    audit: Path
    pathogen: Pathogen
    drugs: tuple[str, ...] = DRUGS
    sites: tuple[str, ...] | None = None

    def write(self, destination, dictionary=None):
        destination = Path(destination)
        dictionary = Path(dictionary) if dictionary else destination.with_name(destination.stem + "_diagnosis_columns.csv")
        if len({destination.resolve(), dictionary.resolve(), self.episodes.resolve()}) != 3:
            raise ValueError("Episode input, recovery output and dictionary must have distinct paths")
        destination.parent.mkdir(parents=True, exist_ok=True)
        dictionary.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=destination.parent) as temp, duckdb.connect() as db:
            path = Path(temp) / "recovery.csv"
            names = self._export(db, path)
            with TemporaryDirectory(dir=dictionary.parent) as dictionary_temp:
                mapping = Path(dictionary_temp) / "columns.csv"
                with mapping.open("w", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(["source_diagnosis", "recovery_column"])
                    writer.writerows(names.items())
                path.chmod(0o600)
                mapping.replace(dictionary)
                path.replace(destination)
        return destination

    def _export(self, db, destination):
        manifest = self.audit / "cohort.json"
        if manifest.exists() and json.loads(manifest.read_text())["pathogen"].casefold() != self.pathogen.name.casefold():
            raise ValueError("Audit pathogen differs from the requested pathogen")
        source = db.read_csv(str(self.episodes), all_varchar=True, quotechar='"', escapechar='"')
        if self.sites:
            source = source.filter("source_site IN (" + ", ".join(literal(s) for s in self.sites) + ")")
        source.create_view("episodes")
        if self.sites:
            present = {row[0] for row in db.sql("SELECT DISTINCT source_site FROM episodes").fetchall()}
            if present != set(self.sites):
                raise ValueError(f"No episodes at requested sites: {sorted(set(self.sites) - present)}")
        observed = db.sql("SELECT DISTINCT lower(trim(pathogen)) FROM episodes").fetchall()
        if observed != [(self.pathogen.name.lower(),)]:
            raise ValueError(f"Episode file must contain only {self.pathogen.name}; found {observed}")
        drug_fields = {drug: re.sub(r"[^a-z0-9]+", "_", drug.lower()).strip("_") for drug in self.drugs}
        if (not drug_fields or len(set(drug_fields.values())) != len(self.drugs)
                or any(not re.fullmatch(r"[a-z][a-z0-9_]*", f) for f in drug_fields.values())):
            raise ValueError("Specify distinct antibiotics with unambiguous column names")
        for drug in drug_fields:
            if f"ast__{drug}" not in db.table("episodes").columns:
                raise ValueError(f"No eligibility data for {drug} in {self.pathogen.name} episodes")
        with (self.audit / "comorbidity_components.csv").open(newline="") as f:
            reference = {(r["source_site"], r["component"]):
                         tuple(int(r[c]) for c in ("recorded_prior", "no_documented_prior", "unknown_prior"))
                         for r in csv.DictReader(f)}
        names = diagnosis_columns(sorted({label for _, label in reference}))
        source_labels = {col.removeprefix("dx_prior__") for col in db.table("episodes").columns
                         if col.startswith("dx_prior__")}
        if set(names) != source_labels:
            raise ValueError("Diagnosis labels differ between the episode CSV and the component audit")
        db.read_csv(str(self.audit / "antibiotics.csv")).create_view("drug_audit")
        columns = [
            "source_site AS hospital", "anon_id AS patient_id",
            "pat_enc_csn_id_coded AS encounter_id", "order_proc_id_coded AS culture_order_id",
            "CAST(left(order_time_jittered,4) AS INTEGER) AS culture_year",
            "S AS specimen", "G AS age_band",
        ]
        for name, source in COVARIATES.items():
            value = source if name in ("care_setting", "sex_code") else f"CAST({source} AS INTEGER)"
            columns.extend([f"{value} AS {name}", f"CAST({source} IS NULL AS INTEGER) AS R_{name}"])
        columns.extend(["CAST(CAST(possible_unlabelled_prior AS BOOLEAN) AS INTEGER) AS possible_unnamed_prior",
                        "CAST(comorbidity_source_row_present AS INTEGER) AS has_comorbidity_record"])
        for drug, field in drug_fields.items():
            source = identifier(f"ast__{drug}")
            columns.extend([
                f"CAST({source} <> 'ineligible' AS INTEGER) AS eligible_{field}",
                f"CASE WHEN {source} IN ('s','i','r') THEN upper({source}) END AS {identifier(field)}",
                f"""CASE WHEN {source} IN ('s','i','r') THEN 0
                         WHEN {source} IN ('conflict','absent_sir') THEN 1 END AS R_{field}""",
            ])
        for label, name in names.items():
            source = '"dx_prior__' + label.replace('"', '""') + '"'
            columns.append(f"CAST({source} AS TINYINT) AS {name}")
        db.execute(f"CREATE TEMP TABLE recovery AS SELECT {', '.join(columns)} FROM episodes")
        db.execute("""COPY (SELECT * FROM recovery ORDER BY hospital,patient_id,encounter_id,culture_order_id)
                    TO ? (HEADER, FORMAT CSV)""", [str(destination)])

        self._validate(db, destination, drug_fields, names, reference)
        return names

    def _validate(self, db, destination, drug_fields, names, reference):
        # Check the saved CSV, including missing values and hospital-specific denominators.
        db.read_csv(str(destination), all_varchar=True).create_view("saved")
        key = "hospital,patient_id,encounter_id,culture_order_id"
        cohort = db.sql("SELECT source_site, count(*) FROM episodes GROUP BY 1 ORDER BY 1").fetchall()
        counts = db.sql(f"SELECT hospital,count(DISTINCT ({key})) FROM saved GROUP BY 1 ORDER BY 1").fetchall()
        if counts != cohort or db.sql("SELECT count(*) FROM saved").fetchone()[0] != sum(n for _, n in cohort):
            raise ValueError("Exported episode totals or unique keys differ from the source")
        for drug, field in drug_fields.items():
            # coalesce: a count over a hospital where the drug is never eligible (every value NULL) is NULL, not 0
            discrepancy = db.execute(f"""WITH summary AS (SELECT hospital, sum(eligible_{field}::INT) eligible,
                coalesce(count_if({identifier(field)}='R'), 0) resistant, coalesce(count_if({identifier(field)}='I'), 0) intermediate,
                coalesce(count_if({identifier(field)}='S'), 0) susceptible, coalesce(count_if(R_{field}='1'), 0) missing,
                count_if(R_{field} IS NULL) ineligible FROM saved GROUP BY hospital)
                SELECT EXISTS (FROM summary LEFT JOIN drug_audit ON hospital=site AND antibiotic=?
                    WHERE (summary.eligible, summary.resistant, summary.intermediate, summary.susceptible,
                         missing, summary.ineligible) IS DISTINCT FROM
                        (drug_audit.eligible,drug_audit.resistant,drug_audit.intermediate,
                         drug_audit.susceptible,absent_sir+conflicting,drug_audit.ineligible))""", [drug]).fetchone()[0]
            if discrepancy:
                raise ValueError(f"Hospital-level counts differ for {drug}")
        check_diagnoses(db, names, reference)
        print(counts, len(db.table("saved").columns), "columns")
