"""Build and verify the single, episode-level analysis CSV from the audited extracts."""

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import pandas as pd

from amr_identifiability.amr.data import KEY, armd_frame
from amr_identifiability.amr.observation import STATUS_KIND, comorbidity_status
from amr_identifiability.amr.opportunities import load_opportunities, validate_cohort

from .pathogens import Pathogen


def literal(s):
    return "'" + s.replace("'", "''") + "'"


def identifier(s):
    return '"' + s.replace('"', '""') + '"'


@dataclass(frozen=True)
class EpisodeExporter:
    cohort: Path
    outcomes: Path
    audit: Path
    raw_root: Path
    sites: tuple[str, ...]
    pathogen: Pathogen
    prior_drugs: tuple[str, ...] | None = None

    def write(self, destination):
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=destination.parent) as temp, duckdb.connect() as db:
            db.execute("SET threads=4")
            db.execute("SET memory_limit='2GB'")
            db.execute("SET preserve_insertion_order=false")
            path = Path(temp) / destination.name
            self._build(db, path)
            path.chmod(0o600)
            path.replace(destination)
        return destination

    def _clinical_frame(self):
        cohort = pd.read_csv(self.cohort, dtype=str, keep_default_na=False, na_values=[""])
        validate_cohort(cohort, self.sites)
        if set(cohort.source_site) != set(self.sites):
            raise ValueError("Unexpected site in the cohort")
        clean, _ = armd_frame(self.cohort, self.outcomes, raw_root=self.raw_root, unknown="keep",
                              pathogen=self.pathogen, prior_drugs=self.prior_drugs)
        clean = clean[KEY + ["T", "G", "B", "D", "W", "S", "K", "A_rec", "H_rec", "N_rec", "C_rec", "PR_rec"]]
        base = cohort.merge(clean, on=KEY, how="outer", validate="one_to_one", indicator=True)
        if not base["_merge"].eq("both").all():
            raise ValueError("Clinical frame and audited cohort differ")
        base = base.drop(columns="_merge")
        base["comorbidity_status"] = comorbidity_status(base)
        known = base.procedure_status.map(STATUS_KIND).isin(["value", "absent"])
        base["PC_rec"] = base.procedure_prior_90.where(known)
        base["pathogen"] = self.pathogen.name
        base = base.drop(columns="comorbidity_source_row_present")
        # Keep stored history values visibly separate from the nullable analysis variables.
        base = base.rename(columns={c: ("quarantined_" if c.startswith("historical_resistance_") else "source_") + c
                                    for c in cohort.columns if c in base and c not in KEY + ["order_time_jittered", "pathogen"]
                                    and not c.endswith("_status")})
        return base

    def _build(self, db, destination):
        keys = ", ".join(KEY)
        base = self._clinical_frame()
        db.register("base", base)
        load_opportunities(db, self.outcomes, base)
        drugs = [r[0] for r in db.sql("SELECT DISTINCT antibiotic FROM eligible ORDER BY 1").fetchall()]
        ast_expr = [f"max(outcome_class) FILTER (WHERE antibiotic={literal(d)}) AS {identifier('ast__'+d)}" for d in drugs]
        db.execute(f"CREATE TEMP TABLE ast AS SELECT {keys},{','.join(ast_expr)} FROM eligible GROUP BY ALL")
        db.read_parquet(str(self.audit / "comorbidity_episodes.parquet")).create_view("episodes")
        db.read_parquet(str(self.audit / "comorbidity_values.parquet")).create_view("components")
        if db.sql(f"""SELECT EXISTS (FROM episodes FULL JOIN base USING ({keys})
                      WHERE episodes.source_site IS NULL OR base.source_site IS NULL
                      OR episodes.recorded_prior_value IS DISTINCT FROM base.C_rec)""").fetchone()[0]:
            raise ValueError("Comorbidity episode coverage or prior value differs from clinical frame")
        db.execute(f"""CREATE TEMP TABLE evidence AS SELECT {keys},
            list(component ORDER BY component) AS all_names,
            list(component ORDER BY component) FILTER (WHERE recorded_prior_value=1) AS positive,
            list(component) FILTER (WHERE recorded_prior_value IS NULL) AS uncertain
            FROM components GROUP BY ALL""")
        labels = [r[0] for r in db.sql("SELECT DISTINCT component FROM components ORDER BY 1").fetchall()]
        dx_cols = []
        for label in labels:
            name = literal(label)
            dx_cols.append(f"""CASE WHEN list_contains(positive,{name}) THEN 1
                WHEN possible_unlabelled_prior OR list_contains(uncertain,{name}) THEN NULL
                ELSE 0 END::TINYINT AS {identifier('dx_prior__'+label)}""")
        ast_cols = [f"coalesce({identifier('ast__'+d)},'ineligible') AS {identifier('ast__'+d)}" for d in drugs]
        db.execute(f"""CREATE TEMP VIEW analysis_input AS SELECT {keys},
            to_json(coalesce(positive, [])) AS prior_comorbidity_names,
            to_json(coalesce(all_names, [])) AS all_linked_comorbidity_names,
            base.* EXCLUDE ({keys}), linked_rows AS comorbidity_linked_rows,
            comorbidity_source_row_present, possible_unlabelled_prior, {','.join(ast_cols+dx_cols)}
            FROM base JOIN episodes USING ({keys}) LEFT JOIN evidence USING ({keys}) LEFT JOIN ast USING ({keys})""")
        db.execute("COPY (SELECT * FROM analysis_input ORDER BY source_site,anon_id,pat_enc_csn_id_coded,order_proc_id_coded) TO ? (HEADER,FORMAT CSV)", [str(destination)])
        self._validate(db, destination, len(base), drugs, labels)

    def _validate(self, db, destination, episode_count, drugs, labels):
        keys = ", ".join(KEY)
        db.read_csv(str(destination), all_varchar=True, quotechar='"', escapechar='"').create_view("exported")
        if db.sql(f"SELECT count(*), count(DISTINCT ({keys})) FROM exported").fetchone() != (episode_count, episode_count):
            raise ValueError("Episode count or uniqueness failed after CSV readback")
        if db.sql(f"""SELECT EXISTS (FROM exported x LEFT JOIN evidence USING ({keys})
                      WHERE x.prior_comorbidity_names IS DISTINCT FROM to_json(coalesce(positive, []))::VARCHAR
                         OR x.all_linked_comorbidity_names IS DISTINCT FROM to_json(coalesce(all_names, []))::VARCHAR)""").fetchone()[0]:
            raise ValueError("Diagnosis names differ from the linked diagnosis evidence")
        # Compare the exported margins to the independently generated audit for every site and field.
        comp_ref = pd.read_csv(self.audit / "comorbidity_components.csv").set_index(["source_site", "component"])
        ast_ref = pd.read_csv(self.audit / "antibiotics.csv").set_index(["site", "antibiotic"])
        for start in range(0, len(labels), 50):
            subset = labels[start:start+50]
            exprs = []
            for label in subset:
                col = identifier("dx_prior__"+label)
                exprs.extend([f"count_if({col}='1')", f"count(*) FILTER (WHERE {col} IS NULL)", f"count_if({col}='0')"])
            for site, *counts in db.sql(f"SELECT source_site,{','.join(exprs)} FROM exported GROUP BY 1").fetchall():
                for i, label in enumerate(subset):
                    expected = comp_ref.loc[(site,label), ["recorded_prior","unknown_prior","no_documented_prior"]]
                    if [v or 0 for v in counts[3*i:3*i+3]] != expected.tolist():
                        raise ValueError(f"Diagnosis counts disagree: {site}, {label}")
        for drug in drugs:
            col = identifier("ast__"+drug)
            observed = dict()
            for site, state, n in db.sql(f"SELECT source_site,{col},count(*) FROM exported GROUP BY ALL").fetchall():
                observed[site,state] = n
            for site in self.sites:
                for state, field in {"s":"susceptible","i":"intermediate","r":"resistant","conflict":"conflicting",
                                     "absent_sir":"absent_sir","ineligible":"ineligible"}.items():
                    if observed.get((site,state),0) != ast_ref.loc[(site,drug),field]:
                        raise ValueError(f"Antibiotic counts disagree: {site}, {drug}, {state}")
        print(f"{episode_count:,} episodes, {len(drugs)} antibiotics, {len(labels)} diagnoses, {len(db.table('exported').columns)} columns")
