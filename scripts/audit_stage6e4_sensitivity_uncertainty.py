
#!/usr/bin/env python3
"""Stage 6E.4: patient-clustered uncertainty for explicitly assumed pattern-mixture scenarios.

All estimates are conditional on a chosen delta. Confidence intervals are
sampling intervals at fixed delta, NOT identification intervals or delta uncertainty.
No clinical ARMD recoverability assumption is certified by this script.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, math, random, statistics, tempfile
from collections import Counter, defaultdict
from pathlib import Path

SITES={'stanford':(61364,41775,41332),'ecuh':(56136,31200,31072),'utsw':(39294,34324,30782)}
GROUPS=('A_S','A_R','A_unresolved','A_not_eligible')
EPISODE=('source_site','anon_id','pat_enc_csn_id_coded','order_proc_id_coded')
REQ=set(EPISODE)|{'e_a','e_k','r_a_sir','r_a_rs','r_k_sir','r_k_rs','y_a_star_rs','y_k_star_rs','a_outcome_class','k_outcome_class','upstream_antibiotic','target_antibiotic'}
CLASSES={'s':('1','1','0'),'r':('1','1','1'),'i':('1','0',''),'conflict':('1','0',''),'absent_sir':('0','0','')}

def sha256(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda:f.read(1<<20),b''):h.update(part)
    return h.hexdigest()

def shift(p,d):
    if not 0 <= p <= 1 or not math.isfinite(d):raise ValueError('invalid probability or delta')
    if p in (0.,1.):return p
    t=math.log(p/(1-p))+d
    return 1/(1+math.exp(-t)) if t>=0 else math.exp(t)/(1+math.exp(t))

def check_row(r,line):
    key=tuple(r[k].strip() for k in EPISODE)
    if key[0] not in SITES or any(not t for t in key):raise ValueError(f'line {line}: key')
    if r['e_k']!='1' or r['e_a'] not in ('0','1'):raise ValueError(f'line {line}: eligibility')
    if r['upstream_antibiotic'].strip().lower()!='ceftriaxone' or r['target_antibiotic'].strip().lower()!='meropenem':raise ValueError(f'line {line}: pair')
    for tag in ('a','k'):
        if tag=='a' and r['e_a']=='0':
            if r['a_outcome_class']!='not_eligible' or any(r[x].strip() for x in ('r_a_sir','r_a_rs','y_a_star_rs')):raise ValueError(f'line {line}: ineligible A')
            continue
        cls=r[f'{tag}_outcome_class']
        if cls not in CLASSES or (r[f'r_{tag}_sir'],r[f'r_{tag}_rs'],r[f'y_{tag}_star_rs'])!=CLASSES.get(cls):raise ValueError(f'line {line}: inconsistent {tag}')
    a=r['a_outcome_class']
    group='A_S' if a=='s' else 'A_R' if a=='r' else 'A_not_eligible' if r['e_a']=='0' else 'A_unresolved'
    return key,group, int(r['r_k_rs']=='1'),int(r['y_k_star_rs']=='1')

def add(destination,values):
    for i,x in enumerate(values):destination[i]+=x

def estimate(c,delta,method='boundary'):
    """c: 4 x (n, resolved, resistant). Returns interval if baseline unsupported.

    Boundary plugin (0 or 1) yields a point only under extra fixed-boundary assumption.
    We report this transparently; group 0<r<k is regular.
    """
    total=sum(v[0] for v in c)
    if total<=0:return None
    known=sum(v[2] for v in c)
    lo=known;hi=known;unsupported=[];boundary=[]
    for g,(n,k,r) in enumerate(c):
        if n==0:continue
        if k==0:
            unsupported.append(GROUPS[g]);hi+=n;continue
        p=r/k
        if r in (0,k) and k<n:boundary.append(GROUPS[g])
        extrap=(n-k)*shift(p,delta)
        lo+=extrap;hi+=extrap
    return {'lower':lo/total,'upper':hi/total,'estimate':lo/total if not unsupported else None,
            'unsupported':unsupported,'boundary_plugin':boundary,
            'worst_case_lower':known/total,'worst_case_upper':(known+total-sum(v[1] for v in c))/total}

def quantile(a,p):
    x=sorted(a);t=(len(x)-1)*p;i=math.floor(t);j=math.ceil(t)
    return x[i]+(x[j]-x[i])*(t-i)

def audit(path,deltas,replicates,seed,strict=True):
    patients={s:defaultdict(lambda:[[0,0,0] for _ in GROUPS]) for s in SITES}
    counts={s:[[0,0,0] for _ in GROUPS] for s in SITES}; totals=defaultdict(Counter);seen=set()
    with path.open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f);fields=reader.fieldnames or []
        if len(fields)!=len(set(fields)) or REQ-set(fields):raise ValueError(f'invalid schema missing={sorted(REQ-set(fields))}')
        for line,row in enumerate(reader,2):
            if None in row or any(v is None for v in row.values()):raise ValueError(f'line {line}: malformed CSV')
            key,g,k,r=check_row(row,line)
            if key in seen:raise ValueError(f'line {line}: duplicate episode')
            seen.add(key);s=key[0];idx=GROUPS.index(g);v=(1,k,r)
            add(counts[s][idx],v);add(patients[s][key[1]][idx],v)
            totals[s]['n']+=1;totals[s]['k']+=k;totals[s]['joint']+=k and row['r_a_rs']=='1'
    if strict:
        for s,(n,k,j) in SITES.items():
            actual=(totals[s]['n'],totals[s]['k'],totals[s]['joint'])
            if actual!=(n,k,j):raise ValueError(f'{s} population gate failed: {actual} != {(n,k,j)}')
    randomgen=random.Random(seed);out=[];diagnostics=[]
    for s in SITES:
        people=list(patients[s].values());P=len(people)
        if not P:continue
        for idx,g in enumerate(GROUPS):
            n,k,r=counts[s][idx]
            diagnostics.append({'site':s,'group':g,'eligible_n':n,'resolved_n':k,'resistant_n':r,
                'unresolved_n':n-k,'resolved_fraction':k/n if n else None,
                'zero_resolved':n>0 and k==0,'boundary_r_zero':k>0 and r==0,
                'boundary_r_all':k>0 and r==k})
        draws={d:[] for d in deltas};unidentified={d:0 for d in deltas}
        for b in range(replicates):
            sample=[[0,0,0] for _ in GROUPS]
            for _ in range(P):
                subject=people[randomgen.randrange(P)]
                for i in range(4):add(sample[i],subject[i])
            for d in deltas:
                result=estimate(sample,d)
                if result is not None and result['estimate'] is not None:
                    draws[d].append(result['estimate'])
                else:unidentified[d]+=1
        for d in deltas:
            result=estimate(counts[s],d)
            values=draws[d]
            interval=[quantile(values,.025),quantile(values,.975)] if len(values)==replicates and replicates>=20 and result['estimate'] is not None else None
            out.append({'site':s,'delta':d,'missing_vs_observed_odds_ratio':math.exp(d),
                **result,'patient_n':P,'bootstrap_replicates':replicates,'valid_bootstrap_replicates':len(values),
                'bootstrap_unsupported_replicates':unidentified[d],
                'cluster_bootstrap_percentile_95':interval,
                'interval_status':'conditional_sampling_only' if interval else 'unavailable_unsupported_or_insufficient_replicates'})
    return {'stage':'6E.4','status':'conditional_pattern_mixture_bootstrap_not_identification',
      'input_sha256':sha256(path),'seed':seed,'bootstraps':replicates,'delta_grid':deltas,
      'site_group_support':diagnostics,'sensitivity':out,
      'cautions':['Bootstrap resamples patients within each institution, retaining all their culture episodes.',
                  'Percentile interval at fixed delta quantifies sampling variability, not uncertainty in delta, underlying missing outcomes, or source coding.',
                  'At zero/all observed resistance, plugin odds-shift fixes missing prevalence at boundary: strong unsupported extrapolation, not data confirmation.',
                  'If a group has zero resolved K observations, the conditional scenario is only partially determined and no point or bootstrap CI is provided.',
                  'Stage 5C.3D binary outcome still provisional; raw-source lineage unresolved.',
                  'Not a MAR test and not validation of full M1 m-DAG.']}

def self_test():
    assert abs(shift(.2,0)-.2)<1e-12
    assert abs(shift(.5,math.log(3))-.75)<1e-12
    assert estimate([[10,5,2],[0,0,0],[0,0,0],[0,0,0]],0)['estimate']==.4
    v=estimate([[10,0,0],[0,0,0],[0,0,0],[0,0,0]],0)
    assert v['estimate'] is None and v['lower']==0 and v['upper']==1
    with tempfile.TemporaryDirectory() as td:
        p=Path(td)/'pairs.csv'
        cols=sorted(REQ)
        def make(pid,ac,kc):
            a=CLASSES[ac];k=CLASSES[kc]
            return dict(source_site='stanford',anon_id=pid,pat_enc_csn_id_coded='e',order_proc_id_coded='c',e_a='1',e_k='1',
                upstream_antibiotic='ceftriaxone',target_antibiotic='meropenem',a_outcome_class=ac,k_outcome_class=kc,
                r_a_sir=a[0],r_a_rs=a[1],y_a_star_rs=a[2],r_k_sir=k[0],r_k_rs=k[1],y_k_star_rs=k[2])
        rows=[make(str(i),'s','r' if i%3==0 else 's' if i%3==1 else 'absent_sir') for i in range(36)]
        with p.open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(rows)
        res=audit(p,[-1.,0.,1.],25,41,False)
        assert len(res['sensitivity'])==3
        assert all(x['cluster_bootstrap_percentile_95'] is not None for x in res['sensitivity'])
        with p.open('a',newline='') as f:csv.DictWriter(f,fieldnames=cols).writerow(rows[0])
        try:audit(p,[0.],20,41,False)
        except ValueError as e:assert 'duplicate' in str(e)
        else:raise AssertionError('duplicate not rejected')
    print('STAGE 6E.4 SELF-TESTS: PASSED')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test',action='store_true')
    p.add_argument('--pairs',type=Path,default=Path('reports/audit/step06e1_v1/eligible_target_pair_episodes.csv'))
    p.add_argument('--out',type=Path,default=Path('reports/audit/step06e4_v1'))
    p.add_argument('--bootstraps',type=int,default=200)
    p.add_argument('--seed',type=int,default=20261102)
    p.add_argument('--delta',nargs='+',type=float,default=[-2.,-1.,0.,1.,2.])
    p.add_argument('--no-strict',action='store_true',help='Synthetic debugging only')
    args=p.parse_args()
    if args.self_test:return self_test()
    if args.bootstraps<20 or any(not math.isfinite(x) or abs(x)>100 for x in args.delta):p.error('Invalid bootstrap count/delta')
    out=args.out/'sensitivity_cluster_bootstrap.json'
    if out.exists():raise FileExistsError(f'{out} exists; select a new --out directory')
    result=audit(args.pairs,args.delta,args.bootstraps,args.seed,not args.no_strict)
    args.out.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf-8') as f:json.dump(result,f,indent=2);f.write('\n')
    print('STAGE 6E.4 CONDITIONAL SENSITIVITY AND CLUSTER BOOTSTRAP: PASSED')
    for x in result['sensitivity']:
        if x['delta'] in (-1.,0.,1.):
            print(f"{x['site']} delta={x['delta']:+g} estimate={x['estimate']} CI={x['cluster_bootstrap_percentile_95']} unsupported={x['unsupported']} boundary={x['boundary_plugin']}")
    print('REPORT:',out)
if __name__=='__main__':main()
