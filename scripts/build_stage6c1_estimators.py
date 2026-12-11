#!/usr/bin/env python3
"""Stage 6C.1: synthetic-first AST recovery estimator benchmark.

Standard library only. No ARMD prevalence correction is performed.
R_A and R_K: 1 = observed. Synthetic binary Y_A, Y_K are always defined.
MAR is imposed as a data-generating assumption, not inferred from data.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path


def mechanism(z, ya, yk, mnar=0.0):
    pa = (0.72, 0.83)[z]
    pk0 = {(0, 0): 0.28, (0, 1): 0.81, (1, 0): 0.38, (1, 1): 0.89}[(z, ya)]
    # Multiplicative odds shift for downstream MNAR; zero means MAR.
    odds = pk0 / (1 - pk0) * math.exp(mnar * yk)
    return pa, odds / (1 + odds)


def full_law():
    out = []
    for z, pz in enumerate((0.58, 0.42)):
        pya = (0.22, 0.55)[z]
        for ya in (0, 1):
            py = pya if ya else 1 - pya
            risk = {(0, 0): .09, (0, 1): .42, (1, 0): .23, (1, 1): .71}[(z, ya)]
            for yk in (0, 1):
                out.append((z, ya, yk, pz * py * (risk if yk else 1 - risk)))
    assert abs(sum(r[3] for r in out) - 1) < 1e-12
    return out


def exact_observed_law(mnar=0):
    """Return distribution of observed (Z,R_A,Y_A*,R_K,Y_K*) and full truth."""
    observed = defaultdict(float)
    truth = 0.0
    for z, ya, yk, p in full_law():
        truth += p * yk
        pa, pk = mechanism(z, ya, yk, mnar)
        # R_K is generated even if R_A=0, but only the joint-observed
        # branch uses the upstream-dependent reporting propensity.
        for ra in (0, 1):
            pra = pa if ra else 1 - pa
            for rk in (0, 1):
                prk = pk if rk else 1 - pk
                observed[(z, ra, ya if ra else None, rk,
                          yk if rk else None)] += p * pra * prk
    assert abs(sum(observed.values()) - 1) < 1e-12
    return dict(observed), truth


def estimate_from_observed(data):
    """Identification plug-ins computed from an observed probability mass table.

    Each row key: (Z, R_A, Y_A* or None, R_K, Y_K* or None).
    The sequential functional requires MAR for Y_A and conditional
    MAR for Y_K given Y_A,Z, plus positivity of both observation stages.
    """
    pz = defaultdict(float)
    upstream = defaultdict(float)
    joint = defaultdict(float)
    resistant_joint = defaultdict(float)
    observed_rk = observed_r = 0.0
    for (z, ra, ya, rk, yk), mass in data.items():
        if mass < 0:
            raise ValueError('Negative mass')
        pz[z] += mass
        if ra:
            upstream[(z, ya)] += mass
        if ra and rk:
            joint[(z, ya)] += mass
            resistant_joint[(z, ya)] += mass * yk
        if rk:
            observed_rk += mass
            observed_r += mass * yk
    if abs(sum(pz.values()) - 1) > 1e-8:
        raise ValueError('Observed probability masses must sum to 1')
    numerator = 0.0
    diagnostics = []
    for z in sorted(pz):
        upstream_z = sum(upstream[(z, y)] for y in (0, 1))
        if upstream_z <= 0:
            raise ValueError(f'No upstream observed support in Z={z}')
        for y in (0, 1):
            p_a = upstream[(z, y)] / upstream_z
            if p_a > 0 and joint[(z, y)] <= 0:
                raise ValueError(f'No jointly observed support in Z={z},Y_A={y}')
            risk = resistant_joint[(z, y)] / joint[(z, y)] if joint[(z, y)] else 0
            numerator += pz[z] * p_a * risk
            diagnostics.append({'z': z, 'ya': y, 'upstream_mass': upstream[(z, y)],
                                'joint_mass': joint[(z, y)], 'conditional_risk': risk,
                                'joint_fraction_among_upstream': (
                                    joint[(z, y)] / upstream[(z, y)]
                                    if upstream[(z, y)] else None)})
    return {'complete_case': observed_r / observed_rk if observed_rk else None,
            'sequential': numerator, 'joint_cells': diagnostics}


def exact_oracle_ipw(mnar=0, assumed_mnar=0):
    """Complete-case joint IPW using correctly specified MAR propensities.

    In a realistic application propensities must be estimated from observed
    data, with assumptions about missing upstream outcomes; this is only an
    oracle benchmark. Assumed MNAR=0 illustrates misspecification.
    """
    numerator = denominator = sum_w2 = 0.
    for z, ya, yk, mass in full_law():
        pa, pk_actual = mechanism(z, ya, yk, mnar)
        _, pk_assumed = mechanism(z, ya, yk, assumed_mnar)
        inclusion_mass = mass * pa * pk_actual
        weight = 1 / (pa * pk_assumed)
        numerator += inclusion_mass * weight * yk
        denominator += inclusion_mass * weight
        sum_w2 += inclusion_mass * weight * weight
    return {'hajek': numerator / denominator,
            'horvitz_thompson': numerator,
            'weight_second_moment': sum_w2,
            'normalized_ess_fraction': denominator**2 / sum_w2}


def sample_observed(n, mnar, seed):
    """Independent synthetic episodes (one episode per patient for this benchmark)."""
    rng = random.Random(seed)
    law = full_law()
    population = []
    for z, ya, yk, p in law:
        population.extend([(z, ya, yk, p)])
    cumulative = []
    c = 0
    for row in population:
        c += row[3]
        cumulative.append(c)
    counts = defaultdict(float)
    true_resistant = 0
    for _ in range(n):
        draw = rng.random()
        idx = next(i for i, bound in enumerate(cumulative) if draw <= bound)
        z, ya, yk, _ = population[idx]
        true_resistant += yk
        pa, pk = mechanism(z, ya, yk, mnar)
        ra = int(rng.random() < pa)
        rk = int(rng.random() < pk)
        counts[(z, ra, ya if ra else None, rk, yk if rk else None)] += 1/n
    return dict(counts), true_resistant/n


def benchmark(n, seed, reps, mnar):
    results = []
    for label, shift in [('MAR', 0.0), ('MNAR', mnar)]:
        observed, truth = exact_observed_law(shift)
        plugin = estimate_from_observed(observed)
        ipw = exact_oracle_ipw(shift, 0.0)
        replicates = []
        failures = 0
        for r in range(reps):
            sample, sample_truth = sample_observed(n, shift, seed + 100000*r + (0 if not shift else 1))
            try:
                e = estimate_from_observed(sample)
                replicates.append({'sample_truth': sample_truth,
                                   'complete_case': e['complete_case'],
                                   'sequential': e['sequential']})
            except ValueError:
                failures += 1
        def replicate_summary(field):
            values = [r[field] for r in replicates]
            return {'mean': sum(values)/len(values),
                    'min': min(values), 'max': max(values)} if values else None
        results.append({'scenario': label, 'log_odds_mnar_shift': shift,
                        'true_prevalence': truth,
                        'exact_complete_case': plugin['complete_case'],
                        'exact_sequential': plugin['sequential'],
                        'sequential_bias': plugin['sequential'] - truth,
                        'oracle_joint_ipw': ipw,
                        'stratum_diagnostics': plugin['joint_cells'],
                        'simulation': {'episodes_per_replicate': n, 'replicates': reps,
                                       'failed_positivity_replicates': failures,
                                       'complete_case': replicate_summary('complete_case'),
                                       'sequential': replicate_summary('sequential'),
                                       'sample_truth': replicate_summary('sample_truth')}})
    return results


def self_test():
    observed, truth = exact_observed_law()
    result = estimate_from_observed(observed)
    oracle = exact_oracle_ipw()
    assert abs(result['sequential'] - truth) < 1e-12
    assert abs(oracle['hajek'] - truth) < 1e-12
    assert abs(oracle['horvitz_thompson'] - truth) < 1e-12
    assert oracle['normalized_ess_fraction'] < 1
    broken, truth2 = exact_observed_law(1.3)
    violation = estimate_from_observed(broken)
    assert abs(violation['sequential'] - truth2) > 0.01
    assert abs(exact_oracle_ipw(1.3, 1.3)['hajek'] - truth2) < 1e-12
    assert abs(exact_oracle_ipw(1.3, 0)['hajek'] - truth2) > 0.01
    sample, sampled_truth = sample_observed(30000, 0, 19)
    assert 0 <= sampled_truth <= 1
    assert abs(estimate_from_observed(sample)['sequential'] - truth) < 0.035
    print('STAGE 6C.1 SELF-TESTS: PASSED')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--self-test', action='store_true')
    ap.add_argument('--out', type=Path, default=Path('reports/audit/step06c1_v1'))
    ap.add_argument('--episodes', type=int, default=20000)
    ap.add_argument('--replicates', type=int, default=30)
    ap.add_argument('--seed', type=int, default=20261102)
    ap.add_argument('--mnar-shift', type=float, default=1.3)
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    if args.episodes < 100 or args.replicates < 1 or not math.isfinite(args.mnar_shift) or args.mnar_shift <= 0:
        ap.error('Require episodes >= 100, replicates >= 1, positive finite MNAR shift')
    report = {'stage': '6C.1', 'status': 'synthetic_benchmark_only',
              'binary_target': 'Y_K', 'observation_convention': '1=observed',
              'assumptions': ['Upstream MAR conditional on Z',
                              'Downstream MAR conditional on (Y_A,Z) for sequential recovery',
                              'Correct binary measurement and strictly positive observation probabilities'],
              'warning': 'Oracle joint-IPW uses true simulation mechanisms, not an estimator available from ARMD.',
              'scenarios': benchmark(args.episodes, args.seed, args.replicates, args.mnar_shift)}
    args.out.mkdir(parents=True, exist_ok=True)
    target = args.out/'estimator_benchmark.json'
    if target.exists():
        raise FileExistsError(f'Refusing to overwrite {target}')
    with target.open('x', encoding='utf-8') as f:
        json.dump(report, f, indent=2)
        f.write('\n')
    for r in report['scenarios']:
        print(f"{r['scenario']}: true={r['true_prevalence']:.6f} "
              f"complete_case={r['exact_complete_case']:.6f} "
              f"sequential={r['exact_sequential']:.6f} "
              f"oracle_IPW={r['oracle_joint_ipw']['hajek']:.6f} "
              f"bias={r['sequential_bias']:+.6f}")
    print('STAGE 6C.1 SYNTHETIC BENCHMARK: PASSED')
    print('REPORT:', target)

if __name__ == '__main__':
    main()
