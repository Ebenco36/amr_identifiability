#!/usr/bin/env python3
"""Stage 6E.2: descriptive ceftriaxone-meropenem observation diagnostics.

No identification, MAR test, or prevalence correction is performed.
Uses target-eligible episode rows from Stage 6E.1. Standard library only.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import tempfile
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

REQUIRED = {'source_site','anon_id','pat_enc_csn_id_coded','order_proc_id_coded','order_time_jittered',
            'upstream_antibiotic','target_antibiotic','e_a','e_k','r_a_sir','r_a_rs',
            'r_k_sir','r_k_rs','y_a_star_rs','y_k_star_rs','a_outcome_class','k_outcome_class'}
SITE_N={'ecuh':56136,'stanford':61364,'utsw':39294}
SITE_JOINT={'ecuh':31072,'stanford':41332,'utsw':30782}
SITE_K={'ecuh':31200,'stanford':41775,'utsw':34324}
EPISODE=('source_site','anon_id','pat_enc_csn_id_coded','order_proc_id_coded')


def sha256(p):
    d=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''): d.update(block)
    return d.hexdigest()


def validate(row,line):
    site=row['source_site'].strip()
    if site not in SITE_N: raise ValueError(f'{line}: invalid site {site!r}')
    if any(not row[k].strip() for k in EPISODE): raise ValueError(f'{line}: blank episode ID')
    if row['e_k']!='1' or row['e_a'] not in ('0','1'): raise ValueError(f'{line}: invalid eligibility')
    if row['upstream_antibiotic'].strip().lower()!='ceftriaxone' or row['target_antibiotic'].strip().lower()!='meropenem':
        raise ValueError(f'{line}: unexpected antibiotic pair')
    if row['r_k_sir'] not in ('0','1') or row['r_k_rs'] not in ('0','1'): raise ValueError(f'{line}: invalid K status')
    if row['e_a']=='0':
        if any(row[x].strip() for x in ('r_a_sir','r_a_rs','y_a_star_rs')) or row['a_outcome_class']!='not_eligible':
            raise ValueError(f'{line}: ineligible A has availability')
    elif row['r_a_sir'] not in ('0','1') or row['r_a_rs'] not in ('0','1'):
        raise ValueError(f'{line}: invalid A status')
    for prefix in ('a','k'):
        if prefix=='a' and row['e_a']=='0': continue
        sir=row[f'r_{prefix}_sir']; rs=row[f'r_{prefix}_rs']; y=row[f'y_{prefix}_star_rs']; c=row[f'{prefix}_outcome_class']
        expected={'s':('1','1','0'),'r':('1','1','1'),'i':('1','0',''),
                  'conflict':('1','0',''),'absent_sir':('0','0','')}
        if c not in expected or (sir,rs,y)!=expected[c]: raise ValueError(f'{line}: inconsistent {prefix} outcome')
    try: year=datetime.fromisoformat(row['order_time_jittered'].strip().replace('Z','+00:00')).year
    except ValueError as ex: raise ValueError(f'{line}: bad timestamp') from ex
    return site,year


def pct(a,b): return a/b if b else None


def metrics(c):
    n=c['n']; na=c['a_eligible']; a=c['a_resolved']; k=c['k_resolved']; joint=c['joint']
    r=c['k_resistant']; high=(r+n-k)/n if n else None
    observed=c['k_resistant']/k if k else None
    return {'n_target_eligible':n,'n_upstream_eligible':na,'n_a_rs_observed':a,
            'n_k_rs_observed':k,'n_joint_rs_observed':joint,
            'n_k_resistant_observed':r,
            'p_a_eligible':pct(na,n),'p_a_rs_observed':pct(a,n),
            'p_k_rs_observed':pct(k,n),'p_joint_rs_observed':pct(joint,n),
            'p_k_rs_given_a_rs':pct(joint,a),
            'p_k_rs_given_a_not_rs':pct(k-joint,n-a),
            'observed_case_resistance':observed,'lower_bound':pct(r,n),
            'upper_bound':high,'bound_width':pct(n-k,n),
            'n_k_observed_without_a_rs':k-joint}


def analyse(path, strict=True, min_branch=5):
    groups=defaultdict(Counter); patterns=defaultdict(Counter); branches=defaultdict(Counter)
    patients=defaultdict(set); seen=set(); by_year=defaultdict(Counter)
    with path.open(encoding='utf-8-sig',newline='') as f:
        rd=csv.DictReader(f); cols=rd.fieldnames or []
        if len(cols)!=len(set(cols)):raise ValueError('Duplicate headers')
        missing=REQUIRED-set(cols)
        if missing:raise ValueError(f'Missing required fields: {sorted(missing)}')
        for line,row in enumerate(rd,2):
            if None in row or any(x is None for x in row.values()):raise ValueError(f'{line}: malformed row')
            site,year=validate(row,line)
            key=tuple(row[x].strip() for x in EPISODE)
            if key in seen:raise ValueError(f'{line}: duplicate target episode')
            seen.add(key);patients[site].add(row['anon_id'])
            ea=row['e_a']=='1'; ra=row['r_a_rs']=='1'; rk=row['r_k_rs']=='1'; y=row['y_a_star_rs']
            pattern=('not_eligible' if not ea else 'S' if ra and y=='0' else 'R' if ra and y=='1' else 'unresolved')
            kclass=row['k_outcome_class']
            for dst in (groups[site],by_year[(site,year)]):
                dst['n']+=1;dst['a_eligible']+=ea;dst['a_resolved']+=ra;dst['k_resolved']+=rk
                dst['joint']+=ra and rk;dst['k_resistant']+=row['y_k_star_rs']=='1'
                dst[f'k_class_{kclass}']+=1
            patterns[site][f'A_{pattern}|K_{kclass}']+=1
            branch=branches[(site,year,pattern)]
            branch['n']+=1;branch['k_resolved']+=rk
            branch['k_resistant']+=row['y_k_star_rs']=='1'
            branch['joint']+=ra and rk
    sites={s:metrics(groups[s])|{'unique_patient_ids':len(patients[s]),'k_classes':{k[8:]:v for k,v in groups[s].items() if k.startswith('k_class_')}} for s in sorted(groups)}
    if strict:
        if {s:groups[s]['n'] for s in SITE_N}!=SITE_N:raise ValueError('Site population mismatch')
        if {s:groups[s]['k_resolved'] for s in SITE_N}!=SITE_K:raise ValueError('K observed mismatch')
        if {s:groups[s]['joint'] for s in SITE_N}!=SITE_JOINT:raise ValueError('Joint observed mismatch')
    years=[{'source_site':s,'year':y,**metrics(c)} for (s,y),c in sorted(by_year.items())]
    strata=[]
    for (s,y,a),c in sorted(branches.items()):
        n=c['n']; observed=c['k_resolved'];
        strata.append({'source_site':s,'year':y,'upstream_stratum':a,'n':n,'k_rs_observed':observed,
                       'k_rs_availability':pct(observed,n),'k_resistant_among_observed':pct(c['k_resistant'],observed),
                       'support_warning':n<min_branch or observed<min_branch or n-observed<min_branch})
    # Site-level S and R comparison only among those with resolved upstream result.
    site_branches=defaultdict(Counter)
    for (s,y,a),c in branches.items():site_branches[(s,a)].update(c)
    comparisons=[]
    for s in sorted(groups):
        S=site_branches[(s,'S')];R=site_branches[(s,'R')]
        ps=pct(S['k_resolved'],S['n']);pr=pct(R['k_resolved'],R['n'])
        comparisons.append({'site':s,'upstream_s_n':S['n'],'upstream_r_n':R['n'],
                            'k_observed_among_s':S['k_resolved'],'k_observed_among_r':R['k_resolved'],
                            'p_k_observed_given_a_s':ps,'p_k_observed_given_a_r':pr,
                            'availability_risk_difference':pr-ps if ps is not None and pr is not None else None,
                            'availability_ratio_r_over_s':pr/ps if ps is not None and ps>0 and pr is not None else None,
                            'support_warning':min(S['n'],R['n'],S['k_resolved'],R['k_resolved'])<min_branch})
    return {'stage':'6E.2','status':'descriptive_only_not_mAR_or_identification_test',
            'input_sha256':sha256(path),'sites':sites,'site_upstream_comparisons':comparisons,
            'site_year':years,'site_year_upstream_strata':strata,
            'site_outcome_patterns':{s:dict(v) for s,v in patterns.items()},
            'min_branch_support':min_branch,
            'limitations':['Comparison conditional on recorded upstream S/R, not all eligible upstream states.',
                           'Observed associations cannot establish test sequence, laboratory policy, MAR or causal cascade.',
                           'Unknown histories are proxies; independent AST source reconciliation remains open.',
                           'Year is index culture order year, not necessarily laboratory decision year.']}


def self_test():
    with tempfile.TemporaryDirectory() as td:
        path=Path(td)/'test.csv'
        columns=sorted(REQUIRED)
        def mk(p,a,k):
            amap={'s':('1','1','0'),'r':('1','1','1'),'i':('1','0',''),'absent_sir':('0','0','')}
            ar,ars,ay=amap[a];kr,krs,ky=amap[k]
            return {'source_site':'stanford','anon_id':p,'pat_enc_csn_id_coded':'e',
                    'order_proc_id_coded':'c','order_time_jittered':'2020-01-01 12:00:00',
                    'upstream_antibiotic':'ceftriaxone','target_antibiotic':'meropenem','e_a':'1','e_k':'1',
                    'r_a_sir':ar,'r_a_rs':ars,'y_a_star_rs':ay,'a_outcome_class':a,
                    'r_k_sir':kr,'r_k_rs':krs,'y_k_star_rs':ky,'k_outcome_class':k}
        rows=[mk('p1','s','s'),mk('p2','r','r'),mk('p3','r','absent_sir'),mk('p4','i','r')]
        with path.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=columns);w.writeheader();w.writerows(rows)
        out=analyse(path,strict=False,min_branch=1)
        site=out['sites']['stanford'];assert (site['n_target_eligible'],site['n_joint_rs_observed'],site['n_k_rs_observed'])==(4,2,3)
        comp=out['site_upstream_comparisons'][0];assert comp['p_k_observed_given_a_s']==1 and comp['p_k_observed_given_a_r']==0.5
        with path.open('a',newline='') as f:csv.DictWriter(f,fieldnames=columns).writerow(rows[0])
        try:analyse(path,strict=False)
        except ValueError as e: assert 'duplicate' in str(e)
        else:raise AssertionError('Duplicate episode was accepted')
    print('STAGE 6E.2 SELF-TESTS: PASSED')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test',action='store_true');p.add_argument('--pairs',type=Path,default=Path('reports/audit/step06e1_v1/eligible_target_pair_episodes.csv'))
    p.add_argument('--out',type=Path,default=Path('reports/audit/step06e2_v1'))
    p.add_argument('--min-branch',type=int,default=5);p.add_argument('--no-strict',action='store_true')
    args=p.parse_args()
    if args.self_test:return self_test()
    if args.min_branch<1:p.error('--min-branch must be positive')
    if not args.pairs.is_file():p.error(f'File not found: {args.pairs}')
    args.out.mkdir(parents=True,exist_ok=True)
    dest=args.out/'pair_observation_diagnostics.json'
    if dest.exists():raise FileExistsError(f'Output exists: {dest}; use a new --out directory')
    report=analyse(args.pairs,strict=not args.no_strict,min_branch=args.min_branch)
    with dest.open('x',encoding='utf-8') as f:json.dump(report,f,indent=2);f.write('\n')
    print('STAGE 6E.2 DESCRIPTIVE OBSERVATION AUDIT: PASSED')
    for x in report['site_upstream_comparisons']:
        print(f"{x['site']}: upstream S n={x['upstream_s_n']:,}, upstream R n={x['upstream_r_n']:,}, P(K observed|A=S)={x['p_k_observed_given_a_s']}, P(K observed|A=R)={x['p_k_observed_given_a_r']}, ratio={x['availability_ratio_r_over_s']}")
    print('REPORT:',dest)

if __name__=='__main__': main()
