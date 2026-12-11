#!/usr/bin/env python3
"""Stage 6E.1: target-eligible, direction-labelled AST pair construction.

Source: provisional Stage 5C.3D opportunity outcomes. No missing outcomes are
imputed, no causal estimator is fitted, and the upstream drug is not assumed
eligible whenever the target drug is eligible. 1 means result observed.
Standard-library only, with disk-backed SQLite joins.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sqlite3
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

EPISODE = ('source_site','anon_id','pat_enc_csn_id_coded','order_proc_id_coded')
REQ = set(EPISODE) | {'order_time_jittered','antibiotic','is_eligible','r_sir','r_rs','y_star_rs','outcome_class','ast_conflict','raw_ast_rows','noninterpretable_rows'}
CLASSES = {'s','r','i','conflict','absent_sir'}
EXPECTED = {'rows':4_850_020,'sir':2_475_967,'rs':2_407_959,
            'classes':{'s':2_089_196,'r':318_763,'i':64_212,'conflict':3_796,'absent_sir':2_374_053}}

def norm(x: str) -> str:
    return ' '.join(x.strip().casefold().split())

def sha256(p: Path) -> str:
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''): h.update(chunk)
    return h.hexdigest()

def verify_outcome(row, line):
    c=row['outcome_class'].strip().casefold()
    if c not in CLASSES: raise ValueError(f'Line {line}: invalid outcome class {c}')
    if row['is_eligible'].strip()!='1': raise ValueError(f'Line {line}: ineligible row')
    sir=row['r_sir'].strip(); rs=row['r_rs'].strip(); y=row['y_star_rs'].strip()
    cf=row['ast_conflict'].strip()
    if cf not in ('0','1'): raise ValueError(f'Line {line}: invalid conflict flag')
    expected={'s':('1','1','0','0'),'r':('1','1','1','0'),
              'i':('1','0','','0'),'conflict':('1','0','','1'),
              'absent_sir':('0','0','','0')}[c]
    if (sir,rs,y,cf)!=expected:
        raise ValueError(f'Line {line}: inconsistent class / observation metadata: {c, sir, rs, y, cf}')
    try:
        raw=int(row['raw_ast_rows']); non=int(row['noninterpretable_rows'])
    except ValueError as e: raise ValueError(f'Line {line}: invalid source row counts') from e
    if not (0<=non<=raw) or (sir=='1' and raw==0):
        raise ValueError(f'Line {line}: inconsistent raw AST counts')
    return c,sir,rs,y

def setup(db):
    db.executescript('''
    CREATE TABLE upstream (
      site TEXT NOT NULL, patient TEXT NOT NULL, encounter TEXT NOT NULL,
      culture TEXT NOT NULL, order_time TEXT NOT NULL, r_sir INTEGER NOT NULL,
      r_rs INTEGER NOT NULL, y_rs TEXT NOT NULL, class TEXT NOT NULL,
      PRIMARY KEY(site,patient,encounter,culture)) WITHOUT ROWID;
    CREATE TABLE target (
      site TEXT NOT NULL, patient TEXT NOT NULL, encounter TEXT NOT NULL,
      culture TEXT NOT NULL, order_time TEXT NOT NULL, r_sir INTEGER NOT NULL,
      r_rs INTEGER NOT NULL, y_rs TEXT NOT NULL, class TEXT NOT NULL,
      clinical TEXT NOT NULL,
      PRIMARY KEY(site,patient,encounter,culture)) WITHOUT ROWID;
    ''')

def run(source:Path, out:Path, upstream:str, target:str, strict:bool=True):
    if not source.is_file(): raise FileNotFoundError(source)
    a=norm(upstream); k=norm(target)
    if not a or not k or a==k: raise ValueError('Distinct nonblank upstream/target drugs required')
    out.mkdir(parents=True,exist_ok=True)
    dest=out/'eligible_target_pair_episodes.csv'; audit_dest=out/'pair_observation_audit.json'
    if dest.exists() or audit_dest.exists(): raise FileExistsError('Output exists; choose new --out directory')
    temp_file=None
    with tempfile.TemporaryDirectory(prefix='.stage6e1_',dir=out) as td:
        db=sqlite3.connect(str(Path(td)/'join.sqlite'))
        try:
            setup(db)
            n=Counter(); classes=Counter(); drugs=set(); per_site=defaultdict(Counter)
            clinical_cols=None
            with source.open(encoding='utf-8-sig',newline='') as f:
                reader=csv.DictReader(f)
                fields=reader.fieldnames or []
                if len(fields)!=len(set(fields)): raise ValueError('Duplicate source headers')
                missing=REQ-set(fields)
                if missing: raise ValueError(f'Missing source fields: {sorted(missing)}')
                clinical_cols=[col for col in fields if col not in REQ and col not in {'antibiotic'}]
                # The source contains clinical variables repeated on drug rows.
                # Store them exclusively from target-eligible records; they are not reconstructed.
                for line,row in enumerate(reader,2):
                    if None in row or any(v is None for v in row.values()):
                        raise ValueError(f'Line {line}: malformed CSV row')
                    key=tuple(row[c].strip() for c in EPISODE)
                    if any(not x for x in key): raise ValueError(f'Line {line}: blank episode key')
                    drug=norm(row['antibiotic'])
                    if not drug: raise ValueError(f'Line {line}: blank antibiotic')
                    c,sir,rs,y=verify_outcome(row,line)
                    n['rows']+=1; n['sir']+=int(sir); n['rs']+=int(rs)
                    classes[c]+=1; drugs.add(drug)
                    per_site[key[0]]['eligible_opportunities']+=1
                    t=row['order_time_jittered'].strip()
                    if not t: raise ValueError(f'Line {line}: missing order timestamp')
                    if drug not in (a,k): continue
                    values=(*key,t,int(sir),int(rs),y,c)
                    if drug==k:
                        clinical=json.dumps({x:row[x] for x in clinical_cols},separators=(',',':'))
                        sql='INSERT INTO target VALUES (?,?,?,?,?,?,?,?,?,?)'
                        values=(*values,clinical)
                    else:
                        sql='INSERT INTO upstream VALUES (?,?,?,?,?,?,?,?,?)'
                    try: db.execute(sql,values)
                    except sqlite3.IntegrityError as exc:
                        raise ValueError(f'Line {line}: duplicate {drug} eligible episode key {key}') from exc
            db.commit()
            if strict:
                if any(n[key]!=EXPECTED[key] for key in ('rows','sir','rs')) or dict(classes)!=EXPECTED['classes'] or len(drugs)!=42:
                    raise ValueError(f'Source population contract failure: {dict(n)}, {dict(classes)}, drugs={len(drugs)}')
            # Only records eligible for K are the target population. Missing A
            # table rows mean A eligibility is absent, NOT an unobserved A AST.
            sql='''SELECT k.site,k.patient,k.encounter,k.culture,k.order_time,
                          k.r_sir,k.r_rs,k.y_rs,k.class,k.clinical,
                          a.order_time,a.r_sir,a.r_rs,a.y_rs,a.class
                   FROM target k LEFT JOIN upstream a
                   ON a.site=k.site AND a.patient=k.patient
                   AND a.encounter=k.encounter AND a.culture=k.culture
                   ORDER BY k.site,k.patient,k.encounter,k.culture'''
            out_fields=[*EPISODE,'order_time_jittered','upstream_antibiotic','target_antibiotic',
                        'e_a','e_k','r_a_sir','r_a_rs','y_a_star_rs','a_outcome_class',
                        'r_k_sir','r_k_rs','y_k_star_rs','k_outcome_class',*clinical_cols]
            site_counts=defaultdict(Counter); site_classes=defaultdict(lambda:defaultdict(Counter));
            pair_counts=defaultdict(Counter); site_patients=defaultdict(set)
            with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',newline='',dir=out,prefix='.stage6e1_',suffix='.csv',delete=False) as handle:
                temp_file=Path(handle.name)
                writer=csv.DictWriter(handle,fieldnames=out_fields);writer.writeheader()
                for (site,patient,enc,culture,t,ksir,krs,ky,kclass,clin,
                     at,asir,ars,ay,aclass) in db.execute(sql):
                    eligible_a=at is not None
                    if eligible_a and at!=t:
                        raise ValueError(f'Cross-drug episode timestamp disagreement: {site,patient,enc,culture}')
                    site_patients[site].add(patient)
                    cnt=site_counts[site];cnt['target_eligible']+=1
                    cnt['upstream_eligible']+=eligible_a
                    cnt['upstream_not_eligible']+=not eligible_a
                    cnt['target_sir_observed']+=ksir;cnt['target_rs_observed']+=krs
                    cnt['target_resistant']+=ky=='1'
                    cnt['joint_sir_observed']+=bool(eligible_a and asir==1 and ksir==1)
                    cnt['joint_rs_observed']+=bool(eligible_a and ars==1 and krs==1)
                    site_classes[site]['target'][kclass]+=1
                    if eligible_a: site_classes[site]['upstream'][aclass]+=1
                    else: site_classes[site]['upstream']['not_eligible']+=1
                    pair_counts[site][f'E_A={int(eligible_a)}|R_A_RS={ars if eligible_a else "NA"}|R_K_RS={krs}']+=1
                    writer.writerow({
                        'source_site':site,'anon_id':patient,'pat_enc_csn_id_coded':enc,
                        'order_proc_id_coded':culture,'order_time_jittered':t,
                        'upstream_antibiotic':a,'target_antibiotic':k,'e_a':int(eligible_a),'e_k':1,
                        'r_a_sir':asir if eligible_a else '', 'r_a_rs':ars if eligible_a else '',
                        'y_a_star_rs':ay if eligible_a else '', 'a_outcome_class':aclass if eligible_a else 'not_eligible',
                        'r_k_sir':ksir,'r_k_rs':krs,'y_k_star_rs':ky,'k_outcome_class':kclass,
                        **json.loads(clin)})
            if sum(v['target_eligible'] for v in site_counts.values())==0:
                raise ValueError(f'Target drug {k!r} has no eligible opportunities')
            report_sites={}
            for site,c in sorted(site_counts.items()):
                N=c['target_eligible'];R=c['target_resistant'];resolved=c['target_rs_observed']
                if not (0<=R<=resolved<=N): raise AssertionError('Bounds counts invalid')
                report_sites[site]={
                    **dict(c),
                    'unique_patient_ids':len(site_patients[site]),
                    'target_classes':dict(site_classes[site]['target']),
                    'upstream_classes':dict(site_classes[site]['upstream']),
                    'paired_observation_patterns':dict(pair_counts[site]),
                    'observed_case_resistance':R/resolved if resolved else None,
                    'lower_bound':R/N,'upper_bound':(R+N-resolved)/N,
                    'bound_width':(N-resolved)/N,
                }
            result={'stage':'6E.1','status':'provisional_descriptive_pair_not_causal_recovery',
                    'upstream_antibiotic':a,'target_antibiotic':k,
                    'target_population':'E_K=1; E_A is retained separately and is not required',
                    'source_sha256':sha256(source),'source_eligible_opportunities':n['rows'],
                    'source_sir_observed':n['sir'],'source_rs_observed':n['rs'],
                    'source_classes':dict(classes),'site_summaries':report_sites,
                    'definitions':{'r_a_rs':'1 only for uniquely resolved upstream S/R when E_A=1; blank if E_A=0',
                                   'r_k_rs':'1 only for uniquely resolved target S/R',
                                   'y_star':'binary result only for resolved S/R; otherwise blank',
                                   'bounds':'Worst-case under existence of a binary target and accurate resolved S/R measurement'},
                    'limitations':['No AST source-level reconciliation performed.',
                                   'No MAR/MNAR assumption tested and no recovered prevalence estimated.',
                                   'Clinical features remain imperfect documented proxies.',
                                   'Cross-drug direction is analytical; testing order is not established.']}
            with audit_dest.open('x',encoding='utf-8') as f: json.dump(result,f,indent=2);f.write('\n')
            os.replace(temp_file,dest);temp_file=None
            print('STAGE 6E.1 PAIR DATA AUDIT: PASSED')
            for site,v in report_sites.items():
                print(f'{site}: E_K={v["target_eligible"]:,} E_A={v["upstream_eligible"]:,} '+
                      f'R_K_RS={v["target_rs_observed"]:,} joint_RS={v["joint_rs_observed"]:,} '+
                      f'bounds=[{v["lower_bound"]:.6f}, {v["upper_bound"]:.6f}]')
            print('DATA:',dest);print('AUDIT:',audit_dest)
        finally:
            db.close()
            if temp_file is not None: temp_file.unlink(missing_ok=True)

def self_test():
    with tempfile.TemporaryDirectory() as temp:
        root=Path(temp);source=root/'src.csv'
        fields=list(EPISODE)+['order_time_jittered','antibiotic','is_eligible','r_sir','r_rs','y_star_rs','outcome_class','ast_conflict','raw_ast_rows','noninterpretable_rows','care_setting']
        def item(ep,drug,c,y='',care='inpatient'):
            sir,rs,yy,conf={'s':('1','1','0','0'),'r':('1','1','1','0'),'i':('1','0','','0'),'conflict':('1','0','','1'),'absent_sir':('0','0','','0')}[c]
            return dict(zip(EPISODE,('stanford','p'+str(ep),'e','c')))|{'order_time_jittered':'2020-01-01 10:00:00','antibiotic':drug,'is_eligible':'1','r_sir':sir,'r_rs':rs,'y_star_rs':yy,'outcome_class':c,'ast_conflict':conf,'raw_ast_rows':'1' if sir=='1' else '0','noninterpretable_rows':'0','care_setting':care}
        rows=[item(1,'meropenem','r'),item(1,'ceftriaxone','s'),item(2,'meropenem','absent_sir'),item(3,'meropenem','i'),item(3,'ceftriaxone','r')]
        with source.open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
        out=root/'out';run(source,out,'ceftriaxone','meropenem',strict=False)
        report=json.loads((out/'pair_observation_audit.json').read_text())['site_summaries']['stanford']
        assert report['target_eligible']==3 and report['upstream_eligible']==2
        assert report['target_rs_observed']==1 and report['joint_rs_observed']==1
        assert math.isclose(report['lower_bound'],1/3) and math.isclose(report['upper_bound'],1.0)
        with (out/'eligible_target_pair_episodes.csv').open(newline='') as f:
            pair=list(csv.DictReader(f))
        assert len(pair)==3
        assert next(r for r in pair if r['anon_id']=='p2')['r_a_rs']==''
        assert next(r for r in pair if r['anon_id']=='p2')['e_a']=='0'
        try: run(source,out,'ceftriaxone','meropenem',strict=False)
        except FileExistsError: pass
        else: raise AssertionError('Should refuse overwrite')
        duplicate=root/'dupe.csv'
        with duplicate.open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows+[rows[0]])
        try:run(duplicate,root/'dupeout','ceftriaxone','meropenem',strict=False)
        except ValueError as e: assert 'duplicate' in str(e).lower()
        else:raise AssertionError('Should reject duplicate target')
    print('STAGE 6E.1 SELF-TESTS: PASSED')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test',action='store_true')
    p.add_argument('--outcomes',type=Path,default=Path('reports/audit/step05c3d_v1/antibiotic_outcomes_provisional.csv'))
    p.add_argument('--upstream',default='ceftriaxone')
    p.add_argument('--target',default='meropenem')
    p.add_argument('--out',type=Path,default=Path('reports/audit/step06e1_v1'))
    p.add_argument('--no-strict',action='store_true',help='Synthetic debugging only, not production')
    args=p.parse_args()
    if args.self_test:self_test()
    else:run(args.outcomes,args.out,args.upstream,args.target,strict=not args.no_strict)
if __name__=='__main__':main()
