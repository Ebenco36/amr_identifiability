"""Validate the eligible-only outcome extract before pivoting or counting its rows."""

from .data import KEY

def validate_cohort(cohort, sites):
    if cohort[KEY].isna().any().any() or cohort.duplicated(KEY).any():
        raise ValueError("Missing or duplicate cohort episode key")
    absent = set(sites) - set(cohort["source_site"])
    if absent:
        raise ValueError(f"No cohort episodes for requested sites: {sorted(absent)}")


def load_opportunities(con, path, cohort, drugs=None):
    """The source contract is one row per eligible episode/drug, including absent_sir."""
    con.register("cohort_keys", cohort[KEY])
    source = con.read_csv(str(path), all_varchar=True)
    columns = KEY + ["antibiotic", "outcome_class"]
    if "is_eligible" in source.columns:
        columns.append("is_eligible")
    source.project(", ".join(columns)).create_view("source_opportunities")
    restriction = "AND antibiotic IN (SELECT unnest(?))" if drugs is not None else ""
    con.execute(f"""CREATE TEMP TABLE eligible AS SELECT * FROM source_opportunities
                    WHERE source_site IN (SELECT DISTINCT source_site FROM cohort_keys)
                    {restriction}""", [list(drugs)] if drugs is not None else [])
    key = ", ".join(KEY + ["antibiotic"])
    invalid = ["antibiotic IS NULL", "outcome_class IS NULL",
               "outcome_class NOT IN ('s','i','r','conflict','absent_sir')"]
    if "is_eligible" in columns:
        invalid.append("is_eligible IS DISTINCT FROM '1'")
    if con.execute(f"""SELECT count(*) != count(DISTINCT ({key}))
                       OR count_if({' OR '.join(invalid)}) > 0 FROM eligible""").fetchone()[0]:
        raise ValueError("Duplicate opportunity, ineligible row or invalid outcome in eligible-only extract")
    if con.execute(f"SELECT EXISTS (FROM eligible ANTI JOIN cohort_keys USING ({', '.join(KEY)}))").fetchone()[0]:
        raise ValueError("Outcome episode missing from cohort")
