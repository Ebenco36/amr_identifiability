#!/usr/bin/env python3
"""Stage 6D: prespecified synthetic operating-characteristic experiments.

Reuses the exact Stage 6C.2 fit() and clustered_bootstrap() methods.
Results do not establish identification for real AST data. Standard errors
and coverage are evaluated against the population truth of the simulator.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path


def load_stage6c2(path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing Stage 6C.2 implementation: {path}")
    spec = importlib.util.spec_from_file_location('stage6c2_frozen', path)
    if spec is None or spec.loader is None:
        raise RuntimeError('Cannot import Stage 6C.2')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name in ('fit', 'clustered_bootstrap', 'population_truth', 'simulate', 'PK', 'PA', 'Z_PROB', 'YA_PROB', 'Y_K_RISK', 'logistic_shift'):
        if not hasattr(module, name):
            raise ValueError(f'Stage 6C.2 missing {name}')
    return module


def sha256(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()


def simulate_scenario(base, patients, episodes, shift, scale, seed):
    """Same DGP as 6C.2 except scale applies to baseline downstream reporting odds.

    scale=1 reproduces 6C.2; smaller scales reduce observation propensity.
    This is *not* structural zero positivity: all probabilities remain positive.
    """
    if scale == 1:
        return base.simulate(patients, episodes, shift, seed)
    rng=random.Random(seed)
    rows=[]
    for pid in range(patients):
        z=int(rng.random()<base.Z_PROB[1]); ya=int(rng.random()<base.YA_PROB[z])
        for _ in range(episodes):
            yk=int(rng.random()<base.Y_K_RISK[z,ya]); ra=int(rng.random()<base.PA[z])
            baseline=base.logistic_shift(base.PK[z,ya],math.log(scale))
            rk=int(rng.random()<base.logistic_shift(baseline,shift*yk))
            rows.append((pid,z,ra,ya if ra else None,rk,yk if rk else None,yk))
    return rows


def scenarios():
    return [
        dict(id='mar_baseline', patients=600, episodes=2, shift=0., scale=1.),
        dict(id='mar_larger', patients=2400, episodes=2, shift=0., scale=1.),
        dict(id='mnar_moderate', patients=1200, episodes=2, shift=.7, scale=1.),
        dict(id='mnar_strong', patients=1200, episodes=2, shift=1.3, scale=1.),
        dict(id='mar_weak_overlap', patients=1200, episodes=2, shift=0., scale=.18),
    ]


def percentile(xs,q):
    xs=sorted(xs)
    if not xs: return None
    p=q*(len(xs)-1); lo=int(p); hi=min(lo+1,len(xs)-1)
    return xs[lo]+(p-lo)*(xs[hi]-xs[lo])


def evaluate(base, plan, replicates, bootstraps, seed, min_cell, min_propensity):
    truth=base.population_truth()
    metrics={k:[] for k in ('observed_case','standardised','ipw_hajek','ipw_ht')}
    diag={k:[] for k in ('ipw_ess_fraction','max_weight','min_p_ra','min_p_rk')}
    coverage={k:0 for k in ('observed_case','standardised','ipw_hajek')}
    widths={k:[] for k in coverage}
    valid_intervals={k:0 for k in coverage}
    failure=defaultdict(int); bootstrap_failures=0
    for rep in range(replicates):
        sample=simulate_scenario(base,plan['patients'],plan['episodes'],plan['shift'],plan['scale'],seed+rep*7919)
        try:
            fitted=base.fit(sample,min_cell,min_propensity)
        except ValueError as exc:
            failure[f'fit: {str(exc).split(":")[0][:100]}']+=1
            continue
        for k in metrics: metrics[k].append(fitted[k])
        for k in diag: diag[k].append(fitted[k])
        if bootstraps:
            try:
                b=base.clustered_bootstrap(sample,bootstraps,seed+rep*7919+301,min_cell,min_propensity)
                bootstrap_failures+=b['failed']
                for k in coverage:
                    ci=b['intervals'][k]; lo=ci['lower']; hi=ci['upper']
                    valid_intervals[k]+=1
                    coverage[k]+=int(lo<=truth<=hi)
                    widths[k].append(hi-lo)
            except ValueError as exc:
                failure[f'bootstrap: {str(exc).split(":")[0][:100]}']+=1
    result={
        'scenario':plan['id'], 'parameters':plan,
        'population_truth':truth,'replicates_requested':replicates,
        'fit_successes':len(metrics['standardised']),
        'fit_failure_reasons':dict(failure),
        'bootstrap_resample_failures':bootstrap_failures,
        'estimates':{},'diagnostics':{},'intervals':{},
    }
    for name,values in metrics.items():
        if values:
            mean=statistics.mean(values)
            result['estimates'][name]={
                'mean':mean,'bias':mean-truth,
                'rmse':math.sqrt(statistics.mean([(x-truth)**2 for x in values])),
                'empirical_sd':statistics.stdev(values) if len(values)>1 else None,
                'monte_carlo_se_of_mean':(statistics.stdev(values)/math.sqrt(len(values))) if len(values)>1 else None,
            }
        else: result['estimates'][name]=None
    for name,values in diag.items():
        result['diagnostics'][name]={
            'min':min(values),'median':statistics.median(values),'max':max(values),
        } if values else None
    for name in coverage:
        n=valid_intervals[name]
        result['intervals'][name]={
            'valid':n,'coverage':coverage[name]/n if n else None,
            'coverage_monte_carlo_se':math.sqrt((coverage[name]/n)*(1-coverage[name]/n)/n) if n else None,
            'mean_width':statistics.mean(widths[name]) if n else None,
            'nominal':0.95,
        }
    return result


def self_test(base):
    assert abs(base.population_truth()-.301788)<.00001
    example=simulate_scenario(base,250,2,0.,1.,444)
    assert example==base.simulate(250,2,0.,444), 'Baseline DGP changed'
    a=simulate_scenario(base,250,2,0.,.2,444)
    assert sum(r[4] for r in a)<sum(r[4] for r in example), 'Weak overlap did not lower observed rate in test'
    truth_leak_test=base.fit(base.simulate(1200,2,0.,888))
    changed=[r[:-1]+(1-r[-1],) for r in base.simulate(1200,2,0.,888)]
    assert base.fit(changed)['standardised']==truth_leak_test['standardised']
    r=evaluate(base,dict(id='test',patients=150,episodes=2,shift=0.,scale=1.),4,12,33,3,.01)
    assert r['fit_successes']==4
    assert r['intervals']['standardised']['valid']==4
    assert r['estimates']['standardised']['rmse']>=0
    print('STAGE 6D SELF-TESTS: PASSED')


def run(args):
    base=load_stage6c2(args.base)
    if args.self_test:
        self_test(base); return
    if min(args.replicates,args.bootstraps,args.min_cell)>0 and 0<args.min_propensity<1:
        pass
    else: raise ValueError('Replicates, bootstraps, min-cell must be >0 and propensity threshold in (0,1)')
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError(f'Output directory must be empty: {args.out}')
    args.out.mkdir(parents=True,exist_ok=True)
    results=[]
    for i,plan in enumerate(scenarios()):
        outcome=evaluate(base,plan,args.replicates,args.bootstraps,args.seed+i*1000003,args.min_cell,args.min_propensity)
        results.append(outcome)
        e=outcome['estimates']['standardised']; c=outcome['intervals']['standardised']
        print(f"{plan['id']}: fit={outcome['fit_successes']}/{args.replicates} bias={e['bias']:+.4f} RMSE={e['rmse']:.4f} coverage={c['coverage']} ESSmedian={outcome['diagnostics']['ipw_ess_fraction']['median']:.3f}" if e else f"{plan['id']}: NO VALID FITS")
    report={'stage':'6D','status':'synthetic_operating_characteristics_not_ARMD',
        'base_source':str(args.base),'base_sha256':sha256(args.base),
        'seed':args.seed,'replicates':args.replicates,'bootstraps_per_replicate':args.bootstraps,
        'min_cell':args.min_cell,'min_propensity':args.min_propensity,
        'statistical_notes':[
            'Coverage targets true superpopulation prevalence, not the finite sample realized prevalence.',
            'Only one pre-specified saturated observed-data model is examined; no misspecified regression scenario is included.',
            'Near-positivity scenario reduces but does not eliminate support; structural positivity failure is not evaluated.',
            'Percentile bootstrap intervals exclude failed bootstrap resamples; failures are counted and must be scrutinized.',
            'Zero fit failures is not proof of practical positivity.',
            'Monte Carlo precision must be examined before claiming nominal coverage.'
        ],'scenarios':results}
    json_path=args.out/'simulation_operating_characteristics.json'
    csv_path=args.out/'simulation_summary.csv'
    json_path.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    with csv_path.open('x',newline='',encoding='utf-8') as handle:
        cols=['scenario','patients','episodes_per_patient','mnar_shift','downstream_odds_scale','replicates','valid_fits','method','truth','mean','bias','rmse','empirical_sd','mcse','coverage','coverage_mcse','mean_ci_width','valid_intervals','ess_median']
        w=csv.DictWriter(handle,fieldnames=cols); w.writeheader()
        for r in results:
            for method,est in r['estimates'].items():
                ci=r['intervals'].get(method,{})
                w.writerow(dict(scenario=r['scenario'],patients=r['parameters']['patients'],episodes_per_patient=r['parameters']['episodes'],mnar_shift=r['parameters']['shift'],downstream_odds_scale=r['parameters']['scale'],replicates=r['replicates_requested'],valid_fits=r['fit_successes'],method=method,truth=r['population_truth'],mean=est['mean'] if est else '',bias=est['bias'] if est else '',rmse=est['rmse'] if est else '',empirical_sd=est['empirical_sd'] if est else '',mcse=est['monte_carlo_se_of_mean'] if est else '',coverage=ci.get('coverage',''),coverage_mcse=ci.get('coverage_monte_carlo_se',''),mean_ci_width=ci.get('mean_width',''),valid_intervals=ci.get('valid',''),ess_median=r['diagnostics']['ipw_ess_fraction']['median'] if r['diagnostics']['ipw_ess_fraction'] else ''))
    print('STAGE 6D SIMULATION AUDIT WRITTEN:',json_path)
    print('SUMMARY:',csv_path)
    print('STATUS: SYNTHETIC VALIDATION ONLY')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test',action='store_true')
    p.add_argument('--base',type=Path,default=Path('scripts/build_stage6c2_estimators.py'))
    p.add_argument('--out',type=Path,default=Path('reports/audit/step06d_v1'))
    p.add_argument('--replicates',type=int,default=40)
    p.add_argument('--bootstraps',type=int,default=60)
    p.add_argument('--seed',type=int,default=20261102)
    p.add_argument('--min-cell',type=int,default=5)
    p.add_argument('--min-propensity',type=float,default=.02)
    run(p.parse_args())

if __name__=='__main__': main()
