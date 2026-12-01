#!/usr/bin/env python3
"""Stage 6E.3: observational support and explicitly assumption-dependent sensitivity.

Input: Stage 6E.1 target-eligible ceftriaxone--meropenem episode table.
No estimation of MAR, causal cascade, or recovery from the complete m-DAG.
The pattern-mixture sensitivity model specifies odds of resistance among unresolved
K outcomes relative to *resolved K outcomes in the same recorded-A group*.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, math, tempfile
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

EPISODE=('source_site','anon_id','pat_enc_csn_id_coded','order_proc_id_coded')
REQ=set(EPISODE)|{'order_time_jittered','upstream_antibiotic','target_antibiotic','e_a','e_k',
                 'r_a_sir','r_a_rs','r_k_sir','r_k_rs','y_a_star_rs','y_k_star_rs',
                 'a_outcome_class','k_outcome_class'}
SITE_N={'stanford':61364,'ecuh':56136,'utsw':39294}
SITE_K={'stanford':41775,'ecuh':31200,'utsw':34324}
SITE_J={'stanford':41332,'ecuh':31072,'utsw':30782}
CLASSES={'s':('1','1','0'),'r':('1','1','1'),'i':('1','0',''),
         'conflict':('1','0',''),'absent_sir':('0','0','')}

def hash_file(path):
    d=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1<<20),b''):d.update(block)
    return d.hexdigest()

def validate(r,line):
    key=tuple(r[x].strip() for x in EPISODE)
    if any(not x for x in key) or key[0] not in SITE_N:raise ValueError(f'line {line}: episode key')
    if r['e_k']!='1' or r['e_a'] not in ('0','1'):raise ValueError(f'line {line}: eligibility')
    if r['upstream_antibiotic'].strip().lower()!='ceftriaxone' or r['target_antibiotic'].strip().lower()!='meropenem':
        raise ValueError(f'line {line}: antibiotic pair')
    for name in ('a','k'):
        if name=='a' and r['e_a']=='0':
            if r['a_outcome_class']!='not_eligible' or any(r[x].strip() for x in ('r_a_sir','r_a_rs','y_a_star_rs')):
                raise ValueError(f'line {line}: ineligible A fields')
            continue
        c=r[f'{name}_outcome_class']
        expected=CLASSES.get(c)
        actual=(r[f'r_{name}_sir'],r[f'r_{name}_rs'],r[f'y_{name}_star_rs'])
        if expected is None or actual!=expected:raise ValueError(f'line {line}: {name} class/availability mismatch')
    try:year=datetime.fromisoformat(r['order_time_jittered'].strip().replace('Z','+00:00')).year
    except ValueError as exc:raise ValueError(f'line {line}: bad time') from exc
    a_class=r['a_outcome_class']; group=('A_S' if a_class=='s' else 'A_R' if a_class=='r' else
                                        'A_not_eligible' if r['e_a']=='0' else 'A_unresolved')
    return key,year,group

def odds_shift(p,delta):
    """Preserve boundary probabilities; shift finite interior log-odds."""
    if p<=0:return 0.
    if p>=1:return 1.
    t=math.log(p/(1-p))+delta
    return 1/(1+math.exp(-t)) if t>=0 else math.exp(t)/(1+math.exp(t))

def bounds(c):
    n=c['n'];r=c['r']; k=c['k']
    return (r/n,(r+n-k)/n) if n else (None,None)

def analyze(path,delta_grid=(-2.,-1.,0.,1.,2.),min_cell=25,strict=True):
    counts=defaultdict(Counter);years=defaultdict(Counter);groups=defaultdict(Counter)
    seen=set(); patients=defaultdict(set)
    with path.open(encoding='utf-8-sig',newline='') as f:
        rd=csv.DictReader(f); headers=rd.fieldnames or []
        if len(headers)!=len(set(headers)) or REQ-set(headers):
            raise ValueError(f'bad schema: missing={sorted(REQ-set(headers))}')
        for line,row in enumerate(rd,2):
            if None in row or any(v is None for v in row.values()):raise ValueError(f'line {line}: malformed row')
            key,year,a=validate(row,line)
            if key in seen:raise ValueError(f'line {line}: duplicate episode')
            seen.add(key);site=key[0];patients[site].add(key[1]);k=row['r_k_rs']=='1';j=k and row['r_a_rs']=='1'; r=row['y_k_star_rs']=='1'
            for c in (counts[site],years[(site,year)],groups[(site,a)],groups[(site,f'{a}|{year}')]):
                c['n']+=1;c['k']+=k;c['r']+=r;c['j']+=j
                c['s']+=k and not r
                c['a_observed']+=row['r_a_rs']=='1'
    if strict:
        actual={s:counts[s]['n'] for s in SITE_N}
        if actual!=SITE_N:raise ValueError(f'population mismatch: {actual}')
        if {s:counts[s]['k'] for s in SITE_N}!=SITE_K:raise ValueError('target S/R gate failed')
        if {s:counts[s]['j'] for s in SITE_N}!=SITE_J:raise ValueError('joint S/R gate failed')
    site_rows=[];group_rows=[];year_rows=[];sensitivity=[]
    for site in sorted(counts):
        c=counts[site]; lo,hi=bounds(c)
        site_rows.append({'site':site,'eligible_n':c['n'],'resolved_k_n':c['k'],'resistant_k_n':c['r'],
                          'resolved_a_n':c['a_observed'],'joint_rs_n':c['j'],'unique_patients':len(patients[site]),
                          'observed_case_resistance':c['r']/c['k'] if c['k'] else None,
                          'lower_bound':lo,'upper_bound':hi,'bound_width':hi-lo})
        a_strata=['A_S','A_R','A_unresolved','A_not_eligible']
        by_a={a:groups[(site,a)] for a in a_strata}
        if sum(v['n'] for v in by_a.values())!=c['n']:raise AssertionError('A-group partition mismatch')
        for a,sc in by_a.items():
            n,k,r=sc['n'],sc['k'],sc['r'];gl,gh=bounds(sc)
            group_rows.append({'site':site,'a_group':a,'n':n,'k_resolved':k,'k_resistant':r,
                               'k_observed_probability':k/n if n else None,
                               'resistant_given_k_observed':r/k if k else None,
                               'lower_bound':gl,'upper_bound':gh,
                               'support_status':'no_eligible' if not n else 'no_resolved_k' if not k else
                                                'limited_resolved_k' if k<min_cell else 'observed_support',
                               'note':'A_unresolved includes missing, intermediate and conflicting upstream classifications.' if a=='A_unresolved' else ''})
        for delta in delta_grid:
            predicted=0.; nonidentified=[]
            for a,sc in by_a.items():
                n,k,r=sc['n'],sc['k'],sc['r']
                if not n:continue
                if k==0:
                    nonidentified.append(a)
                    continue
                p=r/k
                predicted+=r+(n-k)*odds_shift(p,delta)
            # If any group has zero observed K, produce an interval rather than invent a baseline.
            missing_full=sum(by_a[a]['n'] for a in nonidentified)
            sensitivity.append({'site':site,'delta_log_odds':delta,
                                'assumed_missing_vs_observed_odds_ratio':math.exp(delta),
                                'estimate':predicted/c['n'] if not nonidentified else None,
                                'lower_with_unsupported_groups':predicted/c['n'],
                                'upper_with_unsupported_groups':(predicted+missing_full)/c['n'],
                                'unsupported_a_groups':nonidentified,
                                'interpretation':'assumption-dependent pattern-mixture illustration, not identified recovery'})
    for (site,year),c in sorted(years.items()):
        lo,hi=bounds(c)
        year_rows.append({'site':site,'year':year,'n':c['n'],'k_resolved':c['k'],'joint_rs':c['j'],
                          'k_resistance_observed':c['r'],'p_k_resolved':c['k']/c['n'],
                          'lower_bound':lo,'upper_bound':hi,'support_warning':c['k']<min_cell or c['n']-c['k']<min_cell})
    support=[]
    for (site,key),c in sorted(groups.items()):
        if '|' not in key:continue
        a,year=key.split('|',1)
        if not c['n']:continue
        support.append({'site':site,'year':int(year),'a_group':a,'n':c['n'],'k_resolved':c['k'],
                        'k_unresolved':c['n']-c['k'],'p_k_resolved':c['k']/c['n'],
                        'zero_k_observations':c['k']==0,
                        'near_deterministic_observation':c['k']/c['n']>=0.99,
                        'small_resolved_support':c['k']<min_cell,
                        'small_unresolved_branch':c['n']-c['k']<min_cell})
    return {'stage':'6E.3','status':'support_and_assumption_dependent_sensitivity_only',
            'input_sha256':hash_file(path),'min_cell':min_cell,'delta_grid':list(delta_grid),
            'sites':site_rows,'site_upstream_groups':group_rows,'site_year':year_rows,
            'site_year_upstream_support':support,'pattern_mixture_sensitivity':sensitivity,
            'assumptions':['Each K-eligible episode has a well-defined latent binary outcome, including I/conflict/absent.',
                           'Observed resolved S/R outcome accurately reflects this latent binary state.',
                           'Within each recorded upstream group, odds(resistance | K unresolved) = exp(delta) * odds(resistance | K resolved).',
                           'Same delta is imposed across groups only as an illustrative sensitivity restriction.',
                           'This does not assert MAR, identify delta, or recover a causal effect.'],
            'limitations':['Recorded A=S/R conditions on A outcome availability; unknown A is a distinct group.',
                           'An empty K-resolved stratum cannot be extrapolated using an observed baseline; an interval is reported.',
                           'Year is culture-order year; no temporal causal ordering implied.',
                           'No patient-bootstrap inference; no source-level outcome reconciliation.']}

def self_test():
    assert odds_shift(.5,0)==.5 and abs(odds_shift(.5,math.log(3))-.75)<1e-12
    with tempfile.TemporaryDirectory() as td:
        p=Path(td)/'pairs.csv';cols=sorted(REQ)
        def make(pid,a,k,y):
            ar,ars,ay=CLASSES[a];kr,krs,ky=CLASSES[k]
            return {'source_site':'stanford','anon_id':pid,'pat_enc_csn_id_coded':'e','order_proc_id_coded':'c',
                    'order_time_jittered':'2020-01-01 12:00:00','upstream_antibiotic':'ceftriaxone',
                    'target_antibiotic':'meropenem','e_a':'1','e_k':'1','r_a_sir':ar,'r_a_rs':ars,
                    'y_a_star_rs':ay,'a_outcome_class':a,'r_k_sir':kr,'r_k_rs':krs,
                    'y_k_star_rs':ky,'k_outcome_class':k}
        rows=[make('1','s','r',1),make('2','s','s',0),make('3','s','absent_sir',None),
              make('4','r','s',0),make('5','r','absent_sir',None),make('6','i','absent_sir',None)]
        with p.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(rows)
        rep=analyze(p,strict=False,min_cell=1)
        assert rep['sites'][0]['eligible_n']==6 and rep['sites'][0]['resolved_k_n']==3
        assert abs(rep['sites'][0]['lower_bound']-1/6)<1e-12
        d0=[x for x in rep['pattern_mixture_sensitivity'] if x['delta_log_odds']==0][0]
        assert d0['estimate'] is None and d0['unsupported_a_groups']==['A_unresolved']
        assert abs(d0['lower_with_unsupported_groups']-(1+.5)/6)<1e-12
        assert abs(d0['upper_with_unsupported_groups']-(1+.5+1)/6)<1e-12
        with p.open('a',newline='') as f:csv.DictWriter(f,fieldnames=cols).writerow(rows[0])
        try:analyze(p,strict=False)
        except ValueError as exc:assert 'duplicate' in str(exc)
        else:raise AssertionError('duplicate not rejected')
    print('STAGE 6E.3 SELF-TESTS: PASSED')

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--self-test',action='store_true')
    ap.add_argument('--pairs',type=Path,default=Path('reports/audit/step06e1_v1/eligible_target_pair_episodes.csv'))
    ap.add_argument('--out',type=Path,default=Path('reports/audit/step06e3_v1'))
    ap.add_argument('--min-cell',type=int,default=25)
    ap.add_argument('--delta',type=float,nargs='+',default=[-2,-1,0,1,2])
    ap.add_argument('--no-strict',action='store_true',help='Synthetic troubleshooting only')
    args=ap.parse_args()
    if args.self_test:return self_test()
    if args.min_cell<1 or any(not math.isfinite(d) for d in args.delta):ap.error('invalid --min-cell or --delta')
    if not args.pairs.is_file():ap.error(f'pair input not found: {args.pairs}')
    args.out.mkdir(parents=True,exist_ok=True)
    out=args.out/'pair_support_sensitivity.json'
    if out.exists():raise FileExistsError(f'{out} exists; use a new --out directory')
    report=analyze(args.pairs,delta_grid=args.delta,min_cell=args.min_cell,strict=not args.no_strict)
    with out.open('x',encoding='utf-8') as f:json.dump(report,f,indent=2);f.write('\n')
    print('STAGE 6E.3 SUPPORT AND SENSITIVITY AUDIT: PASSED')
    for site in report['sites']:
        print(f"{site['site']}: eligible={site['eligible_n']:,}, K_RS={site['resolved_k_n']:,}, bounds=[{site['lower_bound']:.6f},{site['upper_bound']:.6f}]")
    for r in report['pattern_mixture_sensitivity']:
        if r['delta_log_odds'] in (-1.,0.,1.):
            val='unsupported' if r['estimate'] is None else f"{r['estimate']:.6f}"
            print(f"  {r['site']} delta={r['delta_log_odds']:+.1f} estimate={val} partial_interval=[{r['lower_with_unsupported_groups']:.6f},{r['upper_with_unsupported_groups']:.6f}]")
    print('REPORT:',out)

if __name__=='__main__':main()
