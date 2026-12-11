#!/usr/bin/env python3
"""Stage 6B.3: identification proofs, counterexamples, and descriptive bounds.

Standard library only. Every result is conditional on its stated target and
measurement assumptions. No causal or statistical inference is made from a DAG
alone, and this script never imputes individual unobserved outcomes.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

SITES = ('stanford', 'ecuh', 'utsw')
EXPECTED_N = 4_850_020
EXPECTED_SIR = 2_475_967
EXPECTED_RS = 2_407_959
EXPECTED_CLASSES = {'s': 2_089_196, 'r': 318_763, 'i': 64_212,
                    'conflict': 3_796, 'absent_sir': 2_374_053}
REQUIRED = {'source_site', 'antibiotic', 'is_eligible', 'r_sir', 'r_rs',
            'y_star_rs', 'outcome_class'}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def toy_counterexample():
    """Exact, two-world observed-data equivalence under nonrestricted missingness.

    R_A=1 and Y_A*=0 for everyone. R_K=1 for half, among which
    P(Y_K=1|R_K=1)=.2. R_K=0 for the other half, in which outcome
    probability varies between worlds. Distinct full-data laws agree on
    the complete observed (R_A,Y_A*,R_K,Y_K*) distribution.
    """
    worlds = {}
    for name, missing_risk in [('low_missing_resistance', 0.0),
                               ('high_missing_resistance', 1.0)]:
        # Full probability over (YA, YK, RA, RK)
        full = defaultdict(float)
        for yk, p in [(0, 0.8), (1, 0.2)]:
            full[(0, yk, 1, 1)] += 0.5 * p
        for yk, p in [(0, 1-missing_risk), (1, missing_risk)]:
            full[(0, yk, 1, 0)] += 0.5 * p
        observed = defaultdict(float)
        for (ya, yk, ra, rk), prob in full.items():
            observed[(ra, ya if ra else None, rk, yk if rk else None)] += prob
        prevalence = sum(prob for (_, yk, _, _), prob in full.items() if yk)
        worlds[name] = {'full': full, 'observed': dict(observed),
                        'target_prevalence': prevalence}
    a, b = worlds.values()
    assert a['observed'] == b['observed']
    assert not math.isclose(a['target_prevalence'], b['target_prevalence'])
    return {
        'claim': 'non_identification_under_unrestricted_outcome_missingness',
        'scope': 'Illustrative observed-data model, not proof for a specific full m-DAG',
        'observed_distribution_identical': True,
        'observed_distribution': [
            {'r_a': k[0], 'y_a_star': k[1], 'r_k': k[2], 'y_k_star': k[3], 'p': p}
            for k, p in sorted(a['observed'].items(), key=lambda kv: str(kv[0]))
        ],
        'worlds': {name: {'true_prevalence': v['target_prevalence']}
                   for name, v in worlds.items()},
    }


def full_distribution(mnar: bool):
    """Create exact finite population law with observed variables Z, RA/RK.

    Conditions for restricted MAR world:
      YA independent of RA given Z;
      YK independent of (RA,RK) given YA,Z.
    In the violation world RK additionally depends on YK.
    """
    data = defaultdict(float)
    for z, pz, pya in [(0, 0.6, 0.25), (1, 0.4, 0.65)]:
        for ya in (0, 1):
            p_y_a = pya if ya else 1-pya
            pyk = { (0,0):0.08, (0,1):0.48,
                    (1,0):0.20, (1,1):0.78 }[(z,ya)]
            for yk in (0, 1):
                p_y_k = pyk if yk else 1-pyk
                pra = 0.75 if z == 0 else 0.55
                for ra in (0, 1):
                    p_r_a = pra if ra else 1-pra
                    # Under both laws RK depends on YA, Z, RA.
                    prk = 0.18 + 0.25*ya + 0.15*z + 0.18*ra
                    if mnar:
                        prk = min(0.95, prk + 0.27*yk)
                    for rk in (0, 1):
                        p_r_k = prk if rk else 1-prk
                        data[(z, ya, yk, ra, rk)] += (
                            pz*p_y_a*p_y_k*p_r_a*p_r_k)
    assert math.isclose(sum(data.values()), 1.0, abs_tol=1e-12)
    return data


def sequential_recovery(data):
    """Compute exact observed-data sequential functional.

    p(YK=1 | YA=y,Z=z,RA=RK=1) * p(YA=y | Z=z,RA=1) * p(Z=z).
    """
    estimates = []
    for z in (0, 1):
        pz = sum(p for (zz,_,_,_,_), p in data.items() if zz == z)
        pra = sum(p for (zz,_,_,ra,_), p in data.items() if zz == z and ra == 1)
        if pra <= 0:
            raise ValueError(f'Upstream positivity failed at Z={z}')
        for ya in (0, 1):
            p_ya_ra = sum(p for (zz,a,_,ra,_), p in data.items()
                            if zz == z and a == ya and ra == 1)
            complete = sum(p for (zz,a,_,ra,rk), p in data.items()
                           if zz == z and a == ya and ra == 1 and rk == 1)
            if complete <= 0:
                raise ValueError(f'Joint observation positivity failed at Z={z}, YA={ya}')
            resistant_complete = sum(p for (zz,a,yk,ra,rk), p in data.items()
                                     if zz == z and a == ya and yk == 1
                                     and ra == 1 and rk == 1)
            estimates.append(pz * (p_ya_ra/pra) * (resistant_complete/complete))
    truth = sum(p for (_,_,yk,_,_), p in data.items() if yk == 1)
    return {'true_prevalence': truth,
            'sequential_functional': sum(estimates),
            'difference': sum(estimates)-truth}


def theoretical_checks():
    mar = sequential_recovery(full_distribution(mnar=False))
    mnar = sequential_recovery(full_distribution(mnar=True))
    assert abs(mar['difference']) < 1e-12
    assert abs(mnar['difference']) > 1e-4
    return {
        'identifying_assumptions': [
            'YA independent of RA conditional on observed Z',
            'YK independent of (RA,RK) conditional on YA and observed Z',
            'Recorded Y_A*, Y_K* equal defined underlying states when available',
            'Positive P(RA=1|Z) and P(RA=1,RK=1|YA,Z)',
            'Z observed on every eligible opportunity and target binary state defined'
        ],
        'restricted_mar_world': mar,
        'outcome_dependent_observation_world': mnar,
        'scope': 'Exact discrete-distribution calculation, not a fitted ARMD model',
    }


def validate_row(row, line):
    if row['source_site'] not in SITES:
        raise ValueError(f'line {line}: invalid site')
    if row['is_eligible'] != '1':
        raise ValueError(f'line {line}: eligibility not 1')
    ra, rb = row['r_sir'], row['r_rs']
    if ra not in ('0','1') or rb not in ('0','1'):
        raise ValueError(f'line {line}: invalid observation flags')
    outcome = row['outcome_class'].strip().lower()
    y = row['y_star_rs'].strip()
    expected = {
        's': ('1','1','0'), 'r': ('1','1','1'),
        'i': ('1','0',''), 'conflict': ('1','0',''),
        'absent_sir': ('0','0','')
    }
    if outcome not in expected or (ra,rb,y) != expected[outcome]:
        raise ValueError(f'line {line}: inconsistent outcome contract {outcome!r}')
    drug = row['antibiotic'].strip()
    if not drug:
        raise ValueError(f'line {line}: blank antibiotic')
    return row['source_site'], drug, outcome


def bound_table(path, strict=True):
    # Note: these bounds require a binary underlying state for every opportunity.
    groups = defaultdict(Counter)
    overall = Counter()
    with path.open('r', newline='', encoding='utf-8-sig') as handle:
        reader = csv.DictReader(handle)
        cols = reader.fieldnames or []
        if len(cols) != len(set(cols)) or REQUIRED - set(cols):
            raise ValueError(f'Invalid input schema: {sorted(REQUIRED-set(cols))}')
        for line, row in enumerate(reader, 2):
            if None in row or any(v is None for v in row.values()):
                raise ValueError(f'line {line}: malformed CSV')
            site, drug, outcome = validate_row(row, line)
            groups[(site, drug)][outcome] += 1
            overall[outcome] += 1
    n = sum(overall.values())
    if strict and (n != EXPECTED_N or
                   overall['s']+overall['r']+overall['i']+overall['conflict'] != EXPECTED_SIR or
                   overall['s']+overall['r'] != EXPECTED_RS or
                   dict(overall) != EXPECTED_CLASSES or
                   len({drug for _,drug in groups}) != 42):
        raise ValueError(f'Stage 5C.3D population contract mismatch: {dict(overall)}')
    rows = []
    for (site, drug), c in sorted(groups.items()):
        n = sum(c.values())
        observed = c['s'] + c['r']
        unknown = n - observed
        rows.append({
            'source_site': site, 'antibiotic': drug,
            'eligible_n': n, 's_n': c['s'], 'r_n': c['r'],
            'i_n': c['i'], 'conflict_n': c['conflict'],
            'absent_sir_n': c['absent_sir'],
            'resolved_rs_n': observed, 'binary_unresolved_n': unknown,
            'resolved_rs_availability': observed/n,
            'observed_case_resistance': c['r']/observed if observed else None,
            'lower_bound': c['r']/n,
            'upper_bound': (c['r']+unknown)/n,
            'bound_width': unknown/n,
        })
    return rows, overall


def write_report(args):
    counterexample = toy_counterexample()
    theory = theoretical_checks()
    rows, totals = bound_table(args.outcomes, strict=not args.no_strict)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    target_json = out/'identification_audit.json'
    target_csv = out/'site_drug_worst_case_bounds.csv'
    if target_json.exists() or target_csv.exists():
        raise FileExistsError('Refusing to overwrite stage output; use a new --out')
    summary = {
        'stage': '6B.3',
        'status': 'theoretical_checks_and_descriptive_bounds_not_empirical_identification',
        'input': str(args.outcomes), 'input_sha256': sha256(args.outcomes),
        'population_classes': dict(totals),
        'constructive_counterexample': counterexample,
        'restricted_m1_theorem_numerical_check': theory,
        'number_of_site_antibiotic_strata': len(rows),
        'bound_assumptions': [
            'There is a well-defined binary target state for each eligible culture-drug opportunity',
            'A uniquely resolved S/R result measures that binary target without error',
            'All missing strict-binary values may otherwise be 0 or 1, with no MAR/MNAR restriction',
            'Bounds are opportunity-weighted within site and antibiotic, not patient-weighted',
            'Intermediate and conflicts remain unresolved; no recoding or imputation performed',
            'Source-row-to-gold validation remains provisional',
        ],
        'limitations': [
            'Observed-data counterexample does not establish non-identification under every full specified DAG',
            'Finite numerical examples verify formulas but do not substitute for an analytical identification proof',
            'Bounds do not identify a clinical resistance prevalence if an underlying binary outcome is ill-defined',
            'No causal assumption is confirmed empirically by this script',
        ]
    }
    columns = list(rows[0]) if rows else []
    with target_csv.open('x', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    with target_json.open('x', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, allow_nan=False)
        f.write('\n')
    print('STAGE 6B.3 THEORETICAL AND BOUND AUDITS: PASSED')
    print('Toy worlds:', counterexample['worlds'])
    print('Restricted MAR:', theory['restricted_mar_world'])
    print('MNAR violation:', theory['outcome_dependent_observation_world'])
    print('Site–antibiotic rows:', len(rows))
    print('OUTPUT:', target_json)
    print('BOUNDS:', target_csv)


def self_test():
    assert toy_counterexample()['observed_distribution_identical']
    t = theoretical_checks()
    assert abs(t['restricted_mar_world']['difference']) < 1e-12
    assert abs(t['outcome_dependent_observation_world']['difference']) > 1e-4
    import tempfile
    with tempfile.TemporaryDirectory() as directory:
        p = Path(directory)/'x.csv'
        with p.open('w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=sorted(REQUIRED))
            w.writeheader()
            for outcome, flags in [('r',('1','1','1')),
                                   ('s',('1','1','0')),
                                   ('i',('1','0','')),
                                   ('conflict',('1','0','')),
                                   ('absent_sir',('0','0',''))]:
                w.writerow({'source_site':'stanford', 'antibiotic':'ampicillin',
                            'is_eligible':'1', 'outcome_class':outcome,
                            'r_sir':flags[0], 'r_rs':flags[1], 'y_star_rs':flags[2]})
        rows, counts = bound_table(p, strict=False)
        assert len(rows)==1 and rows[0]['eligible_n']==5
        assert rows[0]['r_n']==1 and rows[0]['binary_unresolved_n']==3
        assert math.isclose(rows[0]['lower_bound'], .2)
        assert math.isclose(rows[0]['upper_bound'], .8)
        assert sum(counts.values()) == 5
        try:
            validate_row({'source_site':'stanford', 'antibiotic':'a',
                          'is_eligible':'1', 'outcome_class':'i',
                          'r_sir':'1', 'r_rs':'1', 'y_star_rs':'0'}, 2)
        except ValueError:
            pass
        else:
            raise AssertionError('Inconsistent I/R-S contract accepted')
    print('STAGE 6B.3 SELF-TESTS: PASSED')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test', action='store_true')
    p.add_argument('--outcomes', type=Path, default=Path(
        'reports/audit/step05c3d_v1/antibiotic_outcomes_provisional.csv'))
    p.add_argument('--out', type=Path, default=Path('reports/audit/step06b3_v1'))
    p.add_argument('--no-strict', action='store_true',
                   help='Synthetic troubleshooting only; never approve real-data results with this flag')
    args = p.parse_args()
    if args.self_test:
        self_test()
    else:
        write_report(args)


if __name__ == '__main__':
    main()
