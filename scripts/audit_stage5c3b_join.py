"""Stage 5C.3B-0: audited raw AST label versus opportunity indicator join.

Descriptive diagnostic only; never creates binary resistance outcomes.
Uses SQLite temporary storage to avoid holding raw records in RAM.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import sqlite3
import tempfile
from collections import Counter
from pathlib import Path

SITES = {'stanford': ('microbiology_cultures_cohort.csv', 'order_time_jittered_utc'),
         'ecuh': ('00_microbiology_cultures_cohort.csv', 'order_time_jittered'),
         'utsw': ('microbiology_cultures_cohort.csv', 'order_time_jittered')}
KEY = ('anon_id', 'pat_enc_csn_id_coded', 'order_proc_id_coded')
TOTALS = {'opportunities': 4850020, 'observed_ast': 2475967, 'antibiotics': 42,
          'episodes': {'stanford': 61364, 'ecuh': 56136, 'utsw': 39294}}
NULL = {'', 'null', 'none', 'nan', 'na', 'n/a', '<na>', '<null>'}

def norm(value):
    return ' '.join(str(value or '').strip().casefold().split())

def category(value):
    value = norm(value)
    if value in NULL: return 'null'
    if value in ('s', 'susceptible'): return 'susceptible'
    if value in ('r', 'resistant'): return 'resistant'
    if value in ('i', 'intermediate'): return 'intermediate'
    if value == 'inconclusive': return 'inconclusive'
    return 'other:' + value

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''): h.update(block)
    return h.hexdigest()

def read_rows(path, required):
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        if len(fields) != len(set(fields)) or not set(required).issubset(fields):
            raise ValueError(f'{path}: missing/duplicate columns: {sorted(set(required)-set(fields))}')
        for line, row in enumerate(reader, 2):
            if None in row or any(v is None for v in row.values()):
                raise ValueError(f'{path}:{line}: malformed CSV row')
            yield line, row

def batch_insert(db, sql, records, size=20000):
    buf = []
    for record in records:
        buf.append(record)
        if len(buf) >= size:
            db.executemany(sql, buf)
            buf.clear()
    if buf: db.executemany(sql, buf)

def run(opportunities, roots, out, strict=True):
    out.mkdir(parents=True, exist_ok=True)
    report_path = out / 'ast_label_join_diagnostic.json'
    if report_path.exists(): raise FileExistsError(report_path)
    with tempfile.TemporaryDirectory(prefix='.stage5c3b_', dir=out) as working:
        db = sqlite3.connect(str(Path(working) / 'work.sqlite'))
        try:
            db.execute('PRAGMA journal_mode=OFF')
            db.execute('PRAGMA synchronous=OFF')
            db.execute('PRAGMA temp_store=FILE')
            db.execute('CREATE TABLE opp(site TEXT, p TEXT, e TEXT, c TEXT, drug TEXT, stamp TEXT, observed INT)')
            db.execute('CREATE TABLE raw(site TEXT, p TEXT, e TEXT, c TEXT, drug TEXT, stamp TEXT, label TEXT)')
            seen_ep = {s: set() for s in SITES}
            drug_names = set()
            opportunity_count = Counter()
            def opportunity_records():
                for line, r in read_rows(opportunities, ('source_site', *KEY, 'order_time_jittered', 'antibiotic','ast_observed','is_eligible')):
                    site = r['source_site'].strip()
                    if site not in SITES: raise ValueError(f'opportunity line {line}: unknown site {site!r}')
                    key = tuple(r[k].strip() for k in KEY)
                    drug = norm(r['antibiotic'])
                    if any(norm(x) in NULL for x in key) or drug in NULL: raise ValueError(f'opportunity line {line}: empty key or drug')
                    observed, eligible = r['ast_observed'].strip(), r['is_eligible'].strip()
                    if observed not in ('0','1') or eligible != '1': raise ValueError(f'line {line}: bad flags')
                    stamp = r['order_time_jittered'].strip()
                    if norm(stamp) in NULL: raise ValueError(f'line {line}: missing timestamp')
                    seen_ep[site].add(key)
                    drug_names.add(drug)
                    opportunity_count['opportunities'] += 1
                    opportunity_count['observed_ast'] += int(observed)
                    yield (site, *key, drug, stamp, int(observed))
            batch_insert(db, 'INSERT INTO opp VALUES (?,?,?,?,?,?,?)', opportunity_records())
            db.commit()
            print('Loaded eligible opportunities:', opportunity_count['opportunities'], flush=True)
            db.execute('CREATE UNIQUE INDEX opp_unique ON opp(site,p,e,c,drug)')
            # Source-row counts are NOT opportunity counts. Only E. coli source rows
            # with source drugs matching the episode-drug join are used below.
            source_scans = {}
            for site, (filename, time_col) in SITES.items():
                src = roots[site] / filename
                if not src.is_file(): raise FileNotFoundError(src)
                n = Counter()
                def source_records():
                    for line, r in read_rows(src, (*KEY, time_col, 'organism','antibiotic','susceptibility')):
                        n['source_rows'] += 1
                        org = norm(r['organism'])
                        if org not in ('escherichia coli', 'e. coli', 'e coli'):
                            continue
                        n['ecoli_rows'] += 1
                        key = tuple(r[k].strip() for k in KEY)
                        if any(norm(x) in NULL for x in key):
                            n['ecoli_rows_without_key'] += 1
                            continue
                        drug = norm(r['antibiotic'])
                        if drug in NULL:
                            n['ecoli_rows_without_antibiotic'] += 1
                            continue
                        yield (site, *key, drug, r[time_col].strip(), category(r['susceptibility']))
                batch_insert(db,'INSERT INTO raw VALUES (?,?,?,?,?,?,?)',source_records())
                source_scans[site] = {'file': str(src), 'sha256': digest(src), **n}
                print(site, 'raw source scanned:', n['source_rows'], 'E. coli rows:', n['ecoli_rows'], flush=True)
            db.commit()
            db.execute('CREATE INDEX raw_join ON raw(site,p,e,c,drug)')
            # SQL aggregates each opportunity exactly once, even when raw rows repeat.
            db.execute('''CREATE TABLE matched AS
                SELECT o.site,o.p,o.e,o.c,o.drug,o.observed,o.stamp,
                       COUNT(r.site) AS raw_count,
                       SUM(CASE WHEN r.label='susceptible' THEN 1 ELSE 0 END) AS n_s,
                       SUM(CASE WHEN r.label='resistant' THEN 1 ELSE 0 END) AS n_r,
                       SUM(CASE WHEN r.label='intermediate' THEN 1 ELSE 0 END) AS n_i,
                       SUM(CASE WHEN r.label='inconclusive' THEN 1 ELSE 0 END) AS n_inconclusive,
                       SUM(CASE WHEN r.label='null' THEN 1 ELSE 0 END) AS n_null,
                       SUM(CASE WHEN r.label LIKE 'other:%' THEN 1 ELSE 0 END) AS n_other,
                       SUM(CASE WHEN r.site IS NOT NULL AND r.stamp != o.stamp THEN 1 ELSE 0 END) AS raw_string_time_difference
                FROM opp o LEFT JOIN raw r ON
                    o.site=r.site AND o.p=r.p AND o.e=r.e AND o.c=r.c AND o.drug=r.drug
                GROUP BY o.site,o.p,o.e,o.c,o.drug,o.observed,o.stamp''')
            db.execute('CREATE INDEX matched_site_drug ON matched(site,drug,observed)')
            query = '''SELECT site,observed,COUNT(*) AS opportunities,
                       SUM(CASE WHEN raw_count=0 THEN 1 ELSE 0 END) AS no_source_rows,
                       SUM(CASE WHEN raw_count=1 THEN 1 ELSE 0 END) AS one_source_row,
                       SUM(CASE WHEN raw_count>1 THEN 1 ELSE 0 END) AS multiple_source_rows,
                       SUM(raw_count) AS matched_source_rows,
                       SUM(CASE WHEN n_s>0 THEN 1 ELSE 0 END) AS any_s,
                       SUM(CASE WHEN n_r>0 THEN 1 ELSE 0 END) AS any_r,
                       SUM(CASE WHEN n_i>0 THEN 1 ELSE 0 END) AS any_i,
                       SUM(CASE WHEN n_null>0 THEN 1 ELSE 0 END) AS any_null,
                       SUM(CASE WHEN n_inconclusive>0 THEN 1 ELSE 0 END) AS any_inconclusive,
                       SUM(CASE WHEN n_other>0 THEN 1 ELSE 0 END) AS any_other,
                       SUM(CASE WHEN n_s>0 AND n_r>0 THEN 1 ELSE 0 END) AS conflicting_s_r,
                       SUM(CASE WHEN raw_string_time_difference>0 THEN 1 ELSE 0 END) AS string_timestamp_differences,
                       SUM(CASE WHEN n_s+n_r+n_i+n_inconclusive+n_other=0 THEN 1 ELSE 0 END) AS no_nonnull_interpretation
                  FROM matched GROUP BY site,observed ORDER BY site,observed'''
            cols = [d[0] for d in db.execute(query).description]
            site_by_observation = [dict(zip(cols, row)) for row in db.execute(query)]
            # Mutually exclusive opportunity classes to avoid overlapping 'any' flags.
            classification = '''CASE
                WHEN raw_count=0 THEN 'no_source_match'
                WHEN n_other>0 THEN 'unrecognised_label_present'
                WHEN (CASE WHEN n_s>0 THEN 1 ELSE 0 END + CASE WHEN n_r>0 THEN 1 ELSE 0 END + CASE WHEN n_i>0 THEN 1 ELSE 0 END + CASE WHEN n_inconclusive>0 THEN 1 ELSE 0 END)>1 THEN 'multiple_distinct_interpretations'
                WHEN n_r>0 THEN 'resistant_present'
                WHEN n_s>0 THEN 'susceptible_present'
                WHEN n_i>0 THEN 'intermediate_present'
                WHEN n_inconclusive>0 THEN 'inconclusive_present'
                ELSE 'null_only' END'''
            def classified_table(group):
                q = (f'SELECT site, observed, {"drug," if group=="drug" else ""} {classification} AS category, COUNT(*) AS opportunities FROM matched '
                     f'GROUP BY site, observed, {"drug," if group=="drug" else ""} category ORDER BY site, observed, {"drug," if group=="drug" else ""} category')
                columns = [d[0] for d in db.execute(q).description]
                return [dict(zip(columns, row)) for row in db.execute(q)]
            labels = classified_table('site')
            per_drug = classified_table('drug')
            problems = db.execute('''SELECT site,p,e,c,drug,observed,raw_count,n_s,n_r,n_i,n_inconclusive,n_null,n_other,raw_string_time_difference
                FROM matched WHERE raw_count>1 OR n_other>0 OR (observed=1 AND n_s+n_r+n_i+n_inconclusive+n_other=0)
                ORDER BY site,drug LIMIT 30''').fetchall()
            example_cols = ['site','anon_id','encounter_id','order_id','antibiotic','ast_observed','source_rows','n_s','n_r','n_i','n_inconclusive','n_null','n_other','timestamp_string_differences']
            count_unique_drugs = db.execute('SELECT COUNT(DISTINCT drug) FROM opp').fetchone()[0]
            site_counts = dict(db.execute('SELECT site,COUNT(*) FROM matched GROUP BY site').fetchall())
            matched_total = sum(site_counts.values())
            if matched_total != opportunity_count['opportunities']: raise AssertionError('join multiplicity changed opportunity denominator')
            if strict:
                checks = {'opportunities': opportunity_count['opportunities'], 'observed_ast': opportunity_count['observed_ast'], 'antibiotics': count_unique_drugs,
                          'episodes': {s:len(seen_ep[s]) for s in SITES}}
                if checks != TOTALS: raise ValueError(f'Population contract mismatch: {checks} != {TOTALS}')
            result = {'stage':'5C.3B-diagnostic', 'status':'descriptive_no_binary_Y_star_constructed',
                      'opportunity_file_sha256':digest(opportunities),'source_scans':source_scans,
                      'population':{'opportunities':matched_total,'observed_ast':opportunity_count['observed_ast'],'unique_antibiotics':count_unique_drugs,
                                    'site_episodes':{s:len(seen_ep[s]) for s in SITES}},
                      'by_site_and_observation':site_by_observation,
                      'exclusive_opportunity_label_classes':labels,
                      'exclusive_opportunity_label_classes_by_drug':per_drug,
                      'diagnostic_examples_pseudonymised': [dict(zip(example_cols,r)) for r in problems],
                      'cautions':['Classification counts opportunities, not raw source rows.',
                                 'Source matching uses episode identifiers and normalized antibiotic names; timestamp string differences are audited, not excluded.',
                                 'A source with multiple interpretations is unresolved; no arbitrary first result is chosen.',
                                 'Null, intermediate, and inconclusive have not been mapped to binary resistance.',
                                 'Stanford implied susceptibility is intentionally excluded.',
                                 'An observed AST flag may not correspond to an R/S-interpretable result.']}
            report_path.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
            print('WROTE',report_path)
            for row in site_by_observation: print(row)
        finally:
            db.close()
    return result

def self_test():
    with tempfile.TemporaryDirectory() as td:
        root=Path(td)
        dirs={s:root/s for s in SITES}
        for d in dirs.values():d.mkdir()
        opp=root/'opportunities.csv'
        opp.write_text('source_site,anon_id,pat_enc_csn_id_coded,order_proc_id_coded,order_time_jittered,antibiotic,ast_observed,is_eligible\n'
                       'stanford,p,e,c,2020-01-01 10:00:00,ceftriaxone,1,1\n'
                       'stanford,p,e,c,2020-01-01 10:00:00,ampicillin,0,1\n',encoding='utf-8')
        for site,(filename,time_col) in SITES.items():
            lines=f'anon_id,pat_enc_csn_id_coded,order_proc_id_coded,{time_col},organism,antibiotic,susceptibility\n'
            if site=='stanford':
                lines+='p,e,c,2020-01-01 10:00:00,Escherichia coli,ceftriaxone,resistant\n'
                lines+='p,e,c,2020-01-01 10:00:00,Escherichia coli,ceftriaxone,susceptible\n'
                lines+='p,e,c,2020-01-01 10:00:00,Escherichia coli,ampicillin,Null\n'
            (dirs[site]/filename).write_text(lines,encoding='utf-8')
        output=run(opp,dirs,root/'report',strict=False)
        classes=[r for r in output['exclusive_opportunity_label_classes'] if r['site']=='stanford']
        assert {(r['observed'],r['category'],r['opportunities']) for r in classes}=={
            (1,'multiple_distinct_interpretations',1),(0,'null_only',1)}
        assert output['population']['opportunities']==2
    print('STAGE 5C.3B DIAGNOSTIC SELF-TESTS: PASSED')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test',action='store_true')
    p.add_argument('--opportunities',type=Path,default=Path('reports/audit/step02/eligible_opportunities.csv'))
    for site in SITES:p.add_argument('--'+site,type=Path)
    p.add_argument('--out',type=Path,default=Path('reports/audit/step05c3b_diag_v1'))
    p.add_argument('--no-population-gate',action='store_true',help='Synthetic tests only')
    args=p.parse_args()
    if args.self_test: return self_test()
    dirs={s:getattr(args,s) for s in SITES}
    if any(x is None or not x.is_dir() for x in dirs.values()):p.error('Pass all three source directories')
    run(args.opportunities,dirs,args.out,strict=not args.no_population_gate)

if __name__=='__main__':main()
