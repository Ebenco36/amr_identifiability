#!/usr/bin/env python3
"""Stage 6C.2: fitted saturated observation models + clustered bootstrap.

Synthetic research benchmark only; never interprets ARMD resistance.
R_A and R_K use 1=observed. Y_A* and Y_K* are None if unobserved.
MAR identifying assumptions:
Y_A independent R_A | Z;
Y_K independent (R_A,R_K) | (Y_A,Z).
For the fitted joint IPW, P(R_A=1|Z) and
P(R_K=1|R_A=1,Y_A,Z) are learned from recorded outcomes.
No oracle propensities are used by the estimators.
"""
from __future__ import annotations
import argparse, csv, json, math, random, statistics
from collections import defaultdict, Counter
from pathlib import Path

Z_PROB = (0.58, 0.42)
YA_PROB = (0.22, 0.55)
Y_K_RISK = {(0,0): .09, (0,1): .42, (1,0): .23, (1,1): .71}
PA = (.72, .83)
PK = {(0,0): .28, (0,1): .81, (1,0): .38, (1,1): .89}


def logistic_shift(p, shift):
    odds = p / (1-p) * math.exp(shift)
    return odds / (1+odds)


def population_truth():
    return sum(Z_PROB[z] * (YA_PROB[z] if ya else 1-YA_PROB[z]) * Y_K_RISK[z,ya]
               for z in (0,1) for ya in (0,1))


def simulate(n_patients:int, episodes_per_patient:int, mnar_shift:float, seed:int):
    """Clustered sample: Z and Y_A shared by patient, episode Y_K varies.

    This is a deliberately simplified sampling hierarchy, not a claim
    about true patient-level ARMD mechanisms.
    """
    rng=random.Random(seed)
    rows=[]
    for patient in range(n_patients):
        z=int(rng.random()<Z_PROB[1])
        ya=int(rng.random()<YA_PROB[z])
        for episode in range(episodes_per_patient):
            yk=int(rng.random()<Y_K_RISK[z,ya])
            ra=int(rng.random()<PA[z])
            pk=logistic_shift(PK[z,ya],mnar_shift*yk)
            rk=int(rng.random()<pk)
            rows.append((patient,z,ra,ya if ra else None,rk,yk if rk else None,yk))
    return rows


def fit(rows, min_cell=5, min_propensity=.02):
    """Empirical saturated models; estimators rely on observable columns only.

    Last column (true Y_K) is NEVER read by the fitting routine.
    Identical rows from a resampled cluster count as repeated observations.
    """
    n=len(rows)
    if not n: raise ValueError('No rows')
    zcount=Counter(); ra_count=Counter(); ya_count=Counter(); joint=Counter(); resist=Counter()
    rk_count=Counter(); observed_yk=0; observed_rk=0
    for r in rows:
        pid,z,ra,ya,rk,yk,*_ = r
        if z not in (0,1) or ra not in (0,1) or rk not in (0,1): raise ValueError('Invalid flag')
        if (ra==0) != (ya is None) or (rk==0) != (yk is None): raise ValueError('Outcome observability mismatch')
        zcount[z]+=1; ra_count[z]+=ra
        if ra:
            if ya not in (0,1): raise ValueError('Invalid Y_A')
            ya_count[z,ya]+=1
            rk_count[z,ya]+=rk
            if rk:
                joint[z,ya]+=1
                resist[z,ya]+=yk
        if rk:
            observed_rk+=1; observed_yk+=yk
    diagnostics=[]; standard=0.; ipw_num=0.; ipw_den=0.; ipw_w2=0.
    for z in (0,1):
        if zcount[z]<min_cell or ra_count[z]<min_cell:
            raise ValueError(f'Positivity/support fail for Z={z}: n={zcount[z]}, RA={ra_count[z]}')
        p_ra=ra_count[z]/zcount[z]
        if p_ra < min_propensity: raise ValueError(f'Near-zero upstream propensity Z={z}')
        for ya in (0,1):
            if ya_count[z,ya]<min_cell or joint[z,ya]<min_cell:
                raise ValueError(f'Joint support fail Z={z}, Y_A={ya}: upstream={ya_count[z,ya]}, both={joint[z,ya]}')
            p_rk=rk_count[z,ya]/ya_count[z,ya]
            if p_rk < min_propensity: raise ValueError(f'Near-zero downstream propensity Z={z}, Y_A={ya}')
            risk=resist[z,ya]/joint[z,ya]
            p_ya=ya_count[z,ya]/ra_count[z]
            standard+=(zcount[z]/n)*p_ya*risk
            w=1/(p_ra*p_rk)
            ipw_num+=resist[z,ya]*w; ipw_den+=joint[z,ya]*w
            ipw_w2+=joint[z,ya]*w*w
            diagnostics.append(dict(z=z,ya=ya,n_z=zcount[z],n_ra_ya=ya_count[z,ya],n_joint=joint[z,ya],
                                    p_ra_hat=p_ra,p_rk_hat=p_rk,risk_hat=risk,weight=w))
    if observed_rk==0: raise ValueError('No observed outcomes')
    return dict(n_episodes=n, observed_case=observed_yk/observed_rk,
                standardised=standard,ipw_hajek=ipw_num/ipw_den,
                ipw_ht=ipw_num/n,
                ipw_ess=ipw_den**2/ipw_w2,
                ipw_ess_fraction=(ipw_den**2/ipw_w2)/n,
                max_weight=max(x['weight'] for x in diagnostics),
                min_p_ra=min(x['p_ra_hat'] for x in diagnostics),
                min_p_rk=min(x['p_rk_hat'] for x in diagnostics),
                diagnostics=diagnostics)


def clustered_bootstrap(rows, repetitions, seed, min_cell, min_propensity):
    groups=defaultdict(list)
    for row in rows: groups[row[0]].append(row)
    patients=list(groups)
    rng=random.Random(seed)
    estimates=[]; failures=0
    for _ in range(repetitions):
        selected=[rng.choice(patients) for _ in patients]
        sample=[row for pid in selected for row in groups[pid]]
        try:
            fitted=fit(sample,min_cell,min_propensity)
            estimates.append({k:fitted[k] for k in ('observed_case','standardised','ipw_hajek')})
        except ValueError: failures+=1
    if len(estimates)<max(10,repetitions//2):
        raise ValueError(f'Insufficient valid bootstrap replicates: {len(estimates)}/{repetitions}')
    def quantile(xs,q):
        xs=sorted(xs); ix=q*(len(xs)-1); lo=int(ix); hi=min(lo+1,len(xs)-1)
        return xs[lo]+(ix-lo)*(xs[hi]-xs[lo])
    return dict(valid=len(estimates),failed=failures,intervals={
        key:dict(lower=quantile([x[key] for x in estimates],.025),
                 upper=quantile([x[key] for x in estimates],.975))
        for key in ('observed_case','standardised','ipw_hajek')})


def benchmark(n_patients, episodes_per_patient, replicates, bootstraps, shift, seed, min_cell, min_propensity):
    truth=population_truth(); output=[]
    for scenario,mnar in [('MAR',0.),('MNAR',shift)]:
        records=[]; failure=0
        for rep in range(replicates):
            data=simulate(n_patients,episodes_per_patient,mnar,seed+rep*1171+(0 if scenario=='MAR' else 700000))
            empirical_truth=sum(r[-1] for r in data)/len(data)
            try:
                result=fit(data,min_cell,min_propensity)
            except ValueError: failure+=1; continue
            if bootstraps and rep==0:
                result['patient_cluster_bootstrap']=clustered_bootstrap(data,bootstraps,seed+1909,min_cell,min_propensity)
            records.append(dict(sample_truth=empirical_truth, fitted=result))
        if not records: raise ValueError(f'No valid replicates for {scenario}')
        stats={}
        for field in ('observed_case','standardised','ipw_hajek','ipw_ht','ipw_ess_fraction','max_weight'):
            vals=[r['fitted'][field] for r in records]
            stats[field]=dict(mean=statistics.mean(vals),sd=statistics.stdev(vals) if len(vals)>1 else 0.,
                              bias_vs_population_truth=statistics.mean(vals)-truth if field in ('observed_case','standardised','ipw_hajek','ipw_ht') else None)
        interval=records[0]['fitted'].get('patient_cluster_bootstrap')
        output.append(dict(scenario=scenario,log_odds_shift=mnar,truth=truth,
                           failed_replicates=failure,valid_replicates=len(records),
                           fitted_summary=stats,first_replicate=records[0],
                           first_replicate_cluster_intervals=interval))
    return dict(stage='6C.2',status='synthetic_fitted_estimator_benchmark_only',
                model='saturated stratum-specific observed-data propensities',
                assumptions=['Y_A independent of R_A conditional on Z',
                             'Y_K independent of (R_A,R_K) conditional on Y_A,Z',
                             'defined binary outcomes and positivity',
                             'patient bootstrap resamples patient IDs'],
                parameters=dict(n_patients=n_patients,episodes_per_patient=episodes_per_patient,
                                replicates=replicates,bootstraps=bootstraps,shift=shift,seed=seed,
                                min_cell=min_cell,min_propensity=min_propensity),scenarios=output)


def self_test():
    data=simulate(3000,2,0,12345)
    a=fit(data)
    assert 0<=a['standardised']<=1
    assert 0<a['ipw_ess_fraction']<=1+1e-10
    # Changing unobserved truth must not change any fitted result.
    changed=[r[:-1]+(1-r[-1],) for r in data]
    b=fit(changed)
    for key in ('standardised','ipw_hajek','observed_case'):
        assert a[key]==b[key], f'Truth leakage for {key}'
    try: fit([(0,0,1,0,1,0,0)],min_cell=1)
    except ValueError: pass
    else: raise AssertionError('Failed to reject zero-support strata')
    check=clustered_bootstrap(data,25,678,5,.02)
    assert check['valid']>=10
    # Empirical convergence under correct synthetic MAR for large samples.
    big=fit(simulate(40000,2,0,101))
    assert abs(big['standardised']-population_truth())<.015
    assert abs(big['ipw_hajek']-population_truth())<.015
    print('STAGE 6C.2 SELF-TESTS: PASSED')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test',action='store_true')
    p.add_argument('--out',type=Path,default=Path('reports/audit/step06c2_v1'))
    p.add_argument('--patients',type=int,default=2000)
    p.add_argument('--episodes-per-patient',type=int,default=2)
    p.add_argument('--replicates',type=int,default=30)
    p.add_argument('--bootstraps',type=int,default=100)
    p.add_argument('--mnar-shift',type=float,default=1.3)
    p.add_argument('--seed',type=int,default=20261102)
    p.add_argument('--min-cell',type=int,default=5)
    p.add_argument('--min-propensity',type=float,default=.02)
    args=p.parse_args()
    if args.self_test: self_test(); return
    if min(args.patients,args.episodes_per_patient,args.replicates,args.min_cell)<=0 or args.bootstraps<0:
        p.error('Positive patient/episode/replicate/min-cell counts required; bootstraps >=0')
    if not 0<args.min_propensity<1 or not math.isfinite(args.mnar_shift): p.error('Invalid propensity threshold or MNAR shift')
    report=benchmark(args.patients,args.episodes_per_patient,args.replicates,args.bootstraps,
                     args.mnar_shift,args.seed,args.min_cell,args.min_propensity)
    args.out.mkdir(parents=True,exist_ok=True)
    target=args.out/'fitted_estimator_benchmark.json'
    with target.open('x',encoding='utf-8') as f: json.dump(report,f,indent=2); f.write('\n')
    for scenario in report['scenarios']:
        s=scenario['fitted_summary']; print(scenario['scenario'],
            f"truth={scenario['truth']:.6f}",
            f"observed_case={s['observed_case']['mean']:.6f}",
            f"standardised={s['standardised']['mean']:.6f}",
            f"fitted_IPW={s['ipw_hajek']['mean']:.6f}",
            f"ESS_fraction={s['ipw_ess_fraction']['mean']:.3f}",
            f"failed={scenario['failed_replicates']}")
    print('STAGE 6C.2 SYNTHETIC BENCHMARK: PASSED')
    print('REPORT:',target)

if __name__=='__main__': main()
