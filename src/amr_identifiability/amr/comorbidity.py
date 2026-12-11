"""Export recorded diagnosis labels and their timing for every cohort episode."""

from pathlib import Path

import duckdb

from .data import KEY

RAW_FILES = {
    "stanford": "armd/microbiology_cultures_comorbidity.csv",
    "ecuh": "armd_ecuh/04_microbiology_cultures_comorbidity.csv",
    "utsw": "armd_utsw/microbiology_cultures_comorbidity.csv",
}

NULL_CODES = "('', 'na', 'n/a', 'none', 'null', 'nan', '<na>', '<null>')"


def _text(column):
    return f"CASE WHEN lower(trim({column})) IN {NULL_CODES} THEN NULL ELSE trim({column}) END"


def export_comorbidities(cohort, raw_root, sites, out):
    """Sparse episode-label facts plus a complete cohort and a site/label coverage table.

    A missing sparse row means no linked record for that label. A potentially
    prior unnamed record can still make a component's prior status unknown.
    """
    out = Path(out)
    keys = ", ".join(KEY)
    with duckdb.connect() as db:
        db.execute("SET threads=4")
        db.execute("SET preserve_insertion_order=false")
        db.execute("SET memory_limit='2GB'")
        db.execute("SET max_temp_directory_size='4GB'")
        db.execute("""CREATE TEMP TABLE episodes AS
            SELECT row_number() OVER () AS episode, * FROM read_csv(?, all_varchar=true)
            WHERE source_site IN (SELECT unnest(?))""", [str(cohort), list(sites)])
        db.execute("""CREATE TEMP TABLE facts (
            episode BIGINT, component VARCHAR, source_rows BIGINT, prior_rows BIGINT,
            day0_rows BIGINT, later_rows BIGINT, unresolved_rows BIGINT,
            missing_start_rows BIGINT, missing_end_rows BIGINT, invalid_interval_rows BIGINT)""")
        for site in sites:
            path = Path(raw_root) / RAW_FILES[site]
            records = out / f"comorbidity_records_{site}.parquet"
            db.execute("SET disabled_optimizers='join_order,build_side_probe_side'")
            # Stream the large source against a hash set of eligible episode keys.
            db.execute(f"""COPY (SELECT $1 AS source_site, r.*
                        FROM read_csv($2, all_varchar=true, quote='"', escape='"') r
                        SEMI JOIN (SELECT * FROM episodes WHERE source_site = $1) e
                        USING ({', '.join(KEY[1:])})) TO $3 (FORMAT parquet)""",
                       [site, str(path), str(records)])
            db.execute("SET disabled_optimizers=''")
            db.execute(f"""INSERT INTO facts
                WITH linked AS (
                    SELECT e.episode, {_text('comorbidity_component')} AS component,
                           {_text('comorbidity_component_start_days_culture')} AS a,
                           {_text('comorbidity_component_end_days_culture')} AS b
                    FROM read_parquet(?) r JOIN episodes e USING ({keys})),
                parsed AS (SELECT *, try_cast(a AS DOUBLE) AS start_day,
                                     try_cast(b AS DOUBLE) AS end_day FROM linked),
                classified AS (SELECT *,
                    (a IS NOT NULL AND (start_day IS NULL OR NOT isfinite(start_day) OR start_day != floor(start_day)))
                    OR (b IS NOT NULL AND (end_day IS NULL OR NOT isfinite(end_day) OR end_day != floor(end_day)))
                    OR coalesce(start_day < end_day, false) AS invalid FROM parsed)
                SELECT episode, component, count(*),
                    count(*) FILTER (WHERE NOT invalid AND start_day > 0), count(*) FILTER (WHERE NOT invalid AND start_day = 0),
                    count(*) FILTER (WHERE NOT invalid AND start_day < 0), count_if(invalid OR a IS NULL),
                    count_if(a IS NULL), count_if(b IS NULL), count_if(invalid)
                FROM classified GROUP BY episode, component""", [str(records)])
        db.execute("""CREATE TEMP TABLE evidence AS SELECT episode,
            sum(source_rows) AS linked_rows,
            bool_or(component IS NULL AND prior_rows + unresolved_rows > 0) AS ambiguous_label,
            bool_or(component IS NOT NULL AND prior_rows > 0) AS named_prior,
            bool_or(component IS NOT NULL AND unresolved_rows > 0) AS uncertain_prior
            FROM facts GROUP BY episode""")
        db.execute(f"""CREATE TEMP TABLE coverage AS SELECT {keys}, e.episode,
            e.comorbidity_source_row_present AS original_source_row_present,
            COLUMNS(c -> starts_with(c,'comorbidity_') AND c <> 'comorbidity_source_row_present'),
            coalesce(linked_rows, 0) AS linked_rows,
            cast(linked_rows IS NOT NULL AS INTEGER) AS comorbidity_source_row_present,
            coalesce(ambiguous_label, false) AS possible_unlabelled_prior,
            CASE WHEN named_prior THEN 1 WHEN uncertain_prior OR ambiguous_label THEN NULL
                 ELSE 0 END AS recorded_prior_value
            FROM episodes e LEFT JOIN evidence USING (episode)""")
        # Preserve the original source-presence flag for comparison. Historical
        # extracts assigned one to episodes without any linked comorbidity row.
        db.execute("""COPY (SELECT source_site, count(*) AS episodes, sum(linked_rows) AS linked_rows,
                    count_if(linked_rows=0) AS no_linked_record,
                    count_if(original_source_row_present IS DISTINCT FROM
                             cast(comorbidity_source_row_present AS VARCHAR)) AS corrected_link_flags,
                    count_if(recorded_prior_value=1) AS recorded_prior,
                    count_if(recorded_prior_value=0) AS no_documented_prior,
                    count_if(recorded_prior_value IS NULL) AS unknown_prior
                    FROM coverage GROUP BY source_site ORDER BY source_site) TO ? (HEADER)""",
                   [str(out / "comorbidity_coverage.csv")])
        db.execute("""COPY (WITH flags AS (SELECT * FROM coverage UNPIVOT INCLUDE NULLS
                      (value FOR field IN (COLUMNS(c -> starts_with(c,'comorbidity_') AND c <> 'comorbidity_source_row_present'))))
                    SELECT source_site,field,value,count(*) AS episodes FROM flags GROUP BY ALL
                    UNION ALL SELECT source_site,'comorbidity_source_row_present',
                        cast(comorbidity_source_row_present AS VARCHAR), count(*) FROM coverage GROUP BY ALL
                    ORDER BY 1,2,3) TO ? (HEADER)""", [str(out / "comorbidity_fields.csv")])
        db.execute("""COPY (SELECT * EXCLUDE(episode) FROM coverage)
                       TO ? (FORMAT parquet)""", [str(out / "comorbidity_episodes.parquet")])
        db.execute(f"""COPY (SELECT {keys}, f.* EXCLUDE(episode),
                    CASE WHEN prior_rows > 0 THEN 1
                         WHEN unresolved_rows > 0 OR possible_unlabelled_prior THEN NULL ELSE 0 END
                         AS recorded_prior_value
                    FROM facts f JOIN coverage USING(episode) WHERE component IS NOT NULL)
                    TO ? (FORMAT parquet)""", [str(out / "comorbidity_values.parquet")])
        db.execute(f"""COPY (SELECT {keys}, f.* EXCLUDE(episode, component)
                    FROM facts f JOIN coverage USING(episode) WHERE component IS NULL)
                    TO ? (FORMAT parquet)""", [str(out / "comorbidity_unlabelled.parquet")])
        # Expand only site-level margins. Avoid materializing episodes x hundreds of diagnoses.
        db.execute("""COPY (WITH totals AS (
                SELECT source_site, count(*) AS episodes, count_if(possible_unlabelled_prior) AS ambiguous,
                       count_if(linked_rows=0) AS no_source FROM coverage GROUP BY 1),
            counts AS (
                SELECT source_site, component, count(*) AS with_label,
                    count_if(prior_rows>0) AS positive,
                    count_if(unresolved_rows>0 AND prior_rows=0 AND NOT possible_unlabelled_prior) AS uncertain,
                    count_if(prior_rows>0 AND possible_unlabelled_prior) AS resolved_ambiguous
                FROM coverage JOIN facts USING(episode) WHERE component IS NOT NULL GROUP BY 1,2),
            margins AS (SELECT t.*, labels.component, coalesce(with_label,0) AS episodes_with_label,
                coalesce(positive,0) AS recorded_prior,
                ambiguous - coalesce(resolved_ambiguous,0) + coalesce(uncertain,0) AS unknown_prior
                FROM totals t CROSS JOIN (SELECT DISTINCT component FROM counts) labels
                LEFT JOIN counts USING (source_site,component))
            SELECT source_site,component,episodes,episodes_with_label,recorded_prior,
                   episodes-recorded_prior-unknown_prior AS no_documented_prior,unknown_prior,
                   no_source AS episodes_without_any_linked_row
            FROM margins ORDER BY source_site,component) TO ? (HEADER)""",
            [str(out / 'comorbidity_components.csv')])
