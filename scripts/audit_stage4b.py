
"""Stage 4B: nursing-home timing and historical-resistance index-pair screen.

Read-only input; aggregate output only. Does NOT prove event identity or lack of leakage.
Standalone: no dependency on audit_stage4a.py.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

KEY = ('anon_id', 'pat_enc_csn_id_coded', 'order_proc_id_coded')
EXPECTED = {'stanford': 61364, 'ecuh': 56136, 'utsw': 39294}
NULL = frozenset({'', 'null', 'none', 'nan', 'na', 'n/a', '<na>', '<null>'})
TIME_COLUMNS = ('order_time_jittered_utc', 'order_time_jittered')


def norm(value):
    return ' '.join(str(value).strip().casefold().split())


def offsets(series):
    raw = series.astype(str).str.strip().str.casefold()
    missing = raw.isin(NULL).to_numpy(dtype=bool)
    values = pd.to_numeric(raw, errors='coerce').to_numpy(dtype=float)
    finite = np.isfinite(values)
    integer = finite & (values == np.floor(np.where(finite, values, 0)))
    groups = {
        'missing': missing,
        'invalid': ~missing & ~integer,
        'pre': integer & (values > 0),
        'same_day': integer & (values == 0),
        'post': integer & (values < 0),
    }
    assert np.all(sum(g.astype(int) for g in groups.values()) == 1)
    return values, groups


def timestamp_equal(source, target):
    exact = np.asarray(source == target, dtype=bool).copy()
    mismatch = np.flatnonzero(~exact)
    if len(mismatch):
        a = pd.to_datetime(source[mismatch], utc=True, errors='coerce', format='mixed')
        b = pd.to_datetime(target[mismatch], utc=True, errors='coerce', format='mixed')
        exact[mismatch] = np.asarray(a.notna() & b.notna() & (a == b), dtype=bool)
    return exact


def source_path(root, suffix):
    paths = sorted(p for p in root.rglob(f'*microbiology_cultures_{suffix}.csv') if p.is_file())
    if len(paths) != 1:
        raise ValueError(f'Expected one source *microbiology_cultures_{suffix}.csv under {root}, got {paths}')
    return paths[0]


def source_schema(path, columns):
    available = list(pd.read_csv(path, nrows=0).columns)
    ts = next((x for x in TIME_COLUMNS if x in available), None)
    if ts is None or not (set(KEY) | set(columns)).issubset(available):
        raise ValueError(f'Invalid schema: {path}; required={columns}; available={available}')
    return ts, list(KEY) + [ts] + list(columns)


def load_population(path, chunksize):
    wanted = ['source_site', *KEY, 'order_time_jittered', 'antibiotic', 'ast_observed', 'is_eligible']
    episodes = {site: {} for site in EXPECTED}
    n_rows = n_observed = 0
    drugs = set()
    for chunk in pd.read_csv(path, usecols=wanted, dtype=str, keep_default_na=False,
                             na_filter=False, chunksize=chunksize):
        n_rows += len(chunk)
        if not chunk['is_eligible'].eq('1').all() or not chunk['ast_observed'].isin(['0', '1']).all():
            raise ValueError('Invalid eligibility or observation flags')
        n_observed += int(chunk['ast_observed'].eq('1').sum())
        drugs.update(chunk['antibiotic'].map(norm).unique())
        for site, group in chunk.groupby('source_site', sort=False):
            if site not in episodes:
                raise ValueError(f'Unknown source_site: {site}')
            for row in group[[*KEY, 'order_time_jittered']].drop_duplicates().itertuples(index=False, name=None):
                key = tuple(str(x).strip() for x in row[:3])
                stamp = str(row[3]).strip()
                if any(norm(x) in NULL for x in (*key, stamp)):
                    raise ValueError(f'Null episode key/time: {site}')
                old = episodes[site].setdefault(key, stamp)
                if old != stamp:
                    raise ValueError(f'Conflicting episode timestamp: {site}')
    if (n_rows, n_observed, len(drugs)) != (4850020, 2475967, 42):
        raise ValueError(f'Baseline opportunity mismatch: {n_rows}, {n_observed}, {len(drugs)}')
    counts = {site: len(d) for site, d in episodes.items()}
    if counts != EXPECTED:
        raise ValueError(f'Baseline episode mismatch: {counts}')
    return episodes


def linked_chunks(path, lookup, times, fields, chunksize):
    ts, columns = source_schema(path, fields)
    for chunk in pd.read_csv(path, usecols=columns, dtype=str, keep_default_na=False,
                             na_filter=False, chunksize=chunksize):
        for col in KEY:
            chunk[col] = chunk[col].str.strip()
        indices = lookup.get_indexer(pd.MultiIndex.from_frame(chunk[list(KEY)]))
        valid = indices >= 0
        if not valid.any():
            continue
        part = chunk.loc[valid].copy()
        ids = indices[valid]
        if not timestamp_equal(part[ts].str.strip().to_numpy(), times[ids]).all():
            raise ValueError(f'Culture timestamp mismatch in {path}')
        yield part, ids


def scan_history(site, root, episodes, chunksize):
    keys = list(episodes)
    lookup = pd.MultiIndex.from_tuples(keys, names=KEY)
    if not lookup.is_unique:
        raise ValueError(f'Nonunique eligible culture keys: {site}')
    times = np.array([episodes[k] for k in keys], dtype=object)
    n = len(keys)

    def bits(names):
        return {x: np.zeros(n, dtype=bool) for x in names}

    nursing = bits(('linked', 'prior', 'prior_90', 'prior_365', 'same_day', 'post',
                    'missing', 'invalid', 'multiple_distinct_offsets'))
    resistance = bits(('linked', 'complete_prior', 'complete_90', 'complete_365',
                       'complete_same_day', 'complete_post', 'incomplete_pair',
                       'complete_missing_offset', 'complete_invalid_offset'))
    nc, rc = Counter(), Counter()
    first_valid_offset = np.full(n, np.nan)
    same_day_pairs = defaultdict(set)

    for part, ids in linked_chunks(source_path(root, 'nursing_home_visits'), lookup,
                                   times, ['nursing_home_visit_culture'], chunksize):
        nursing['linked'][ids] = True
        vals, g = offsets(part['nursing_home_visit_culture'])
        for col, source in [('prior', 'pre'), ('same_day', 'same_day'), ('post', 'post'),
                            ('missing', 'missing'), ('invalid', 'invalid')]:
            nursing[col][ids[g[source]]] = True
            nc[f'rows_{col}'] += int(g[source].sum())
        for w in (90, 365):
            mask = g['pre'] & (vals <= w)
            nursing[f'prior_{w}'][ids[mask]] = True
        valid = g['pre'] | g['same_day'] | g['post']
        for eid, val in zip(ids[valid], vals[valid]):
            if np.isnan(first_valid_offset[eid]):
                first_valid_offset[eid] = val
            elif first_valid_offset[eid] != val:
                nursing['multiple_distinct_offsets'][eid] = True
        nc['linked_rows'] += len(ids)

    for part, ids in linked_chunks(source_path(root, 'microbial_resistance'), lookup,
                                   times, ['organism', 'antibiotic', 'resistant_time_to_culturetime'],
                                   chunksize):
        resistance['linked'][ids] = True
        orgs = part['organism'].map(norm).to_numpy()
        drugs = part['antibiotic'].map(norm).to_numpy()
        complete = np.array([o not in NULL and d not in NULL
                             for o, d in zip(orgs, drugs)], dtype=bool)
        vals, g = offsets(part['resistant_time_to_culturetime'])
        resistance['incomplete_pair'][ids[~complete]] = True
        for col, source in [('complete_prior', 'pre'), ('complete_same_day', 'same_day'),
                            ('complete_post', 'post'), ('complete_missing_offset', 'missing'),
                            ('complete_invalid_offset', 'invalid')]:
            chosen = complete & g[source]
            resistance[col][ids[chosen]] = True
            rc[f'rows_{col}'] += int(chosen.sum())
        for w in (90, 365):
            chosen = complete & g['pre'] & (vals <= w)
            resistance[f'complete_{w}'][ids[chosen]] = True
        selected = complete & g['same_day']
        for eid, org, drug in zip(ids[selected], orgs[selected], drugs[selected]):
            same_day_pairs[int(eid)].add((org, drug))
        rc['linked_rows'] += len(ids)

    report = {
        'site': site, 'eligible_episodes': n,
        **{f'nursing_{k}': int(v.sum()) for k, v in nursing.items()},
        **{f'resistance_{k}': int(v.sum()) for k, v in resistance.items()},
        **{f'nursing_{k}': v for k, v in nc.items()},
        **{f'resistance_{k}': v for k, v in rc.items()},
    }
    return lookup, times, report, same_day_pairs


def screen_index(site, root, lookup, times, candidates, chunksize):
    path = source_path(root, 'cohort')
    matched = defaultdict(set)
    resistant = defaultdict(set)
    nonresistant = defaultdict(set)
    unknown = defaultdict(set)
    counts = Counter()
    for part, ids in linked_chunks(path, lookup, times,
                                   ['organism', 'antibiotic', 'susceptibility'], chunksize):
        for eid, org, drug, sir in zip(ids, part['organism'].map(norm),
                                       part['antibiotic'].map(norm), part['susceptibility'].map(norm)):
            eid = int(eid)
            pair = (org, drug)
            if pair not in candidates.get(eid, ()):
                continue
            matched[eid].add(pair)
            counts['matching_index_source_rows'] += 1
            if sir == 'resistant':
                resistant[eid].add(pair)
            elif sir in {'susceptible', 'intermediate'}:
                nonresistant[eid].add(pair)
            else:
                unknown[eid].add(pair)
    return {
        'site': site,
        'episodes_with_complete_same_day_history': len(candidates),
        'episodes_with_exact_index_pair_match': len(matched),
        'episodes_with_resistant_index_pair_match': len(resistant),
        'episodes_with_other_interpretable_index_pair_match': len(nonresistant),
        'episodes_with_uninterpretable_index_pair_match': len(unknown),
        'unique_same_day_history_pairs': sum(map(len, candidates.values())),
        'unique_exact_index_matched_pairs': sum(map(len, matched.values())),
        'unique_resistant_index_matched_pairs': sum(map(len, resistant.values())),
        **dict(counts),
    }


def self_test():
    vals, g = offsets(pd.Series(['NULL', '0', '30', '91', '365', '-1', '1.5', 'bad', '3.0']))
    assert [int(g[k].sum()) for k in ('missing', 'same_day', 'pre', 'post', 'invalid')] == [1, 1, 4, 1, 2]
    assert int((g['pre'] & (vals <= 90)).sum()) == 2
    assert timestamp_equal(np.array(['2020-01-01T00:00:00Z']),
                           np.array(['2020-01-01 00:00:00+00:00'])).all()
    assert not timestamp_equal(np.array(['bad']), np.array(['bad2'])).all()
    assert norm('  ESCHERICHIA  COLI  ') == 'escherichia coli'
    print('STAGE 4B PARSER TESTS: PASSED')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test', action='store_true')
    parser.add_argument('--opportunities', type=Path, default=Path('reports/audit/step02/eligible_opportunities.csv'))
    for site in EXPECTED:
        parser.add_argument(f'--{site}', type=Path)
    parser.add_argument('--out', type=Path, default=Path('reports/audit/step04b'))
    parser.add_argument('--chunk-size', type=int, default=100000)
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.chunk_size < 1:
        parser.error('--chunk-size must be positive')
    if any(getattr(args, site) is None for site in EXPECTED):
        parser.error('All three source roots are required')

    populations = load_population(args.opportunities, args.chunk_size)
    reports, matches = [], []
    for site in EXPECTED:
        root = getattr(args, site)
        lookup, times, report, pairs = scan_history(
            site, root, populations[site], args.chunk_size
        )
        assert report['eligible_episodes'] == EXPECTED[site]
        match = screen_index(site, root, lookup, times, pairs, args.chunk_size)
        reports.append(report)
        matches.append(match)
        print(f"{site}: nursing prior={report['nursing_prior']:,}, "
              f"90-day={report['nursing_prior_90']:,}, "
              f"missing={report['nursing_missing']:,}; "
              f"same-day complete resistance={report['resistance_complete_same_day']:,}, "
              f"exact index-pair matches={match['episodes_with_exact_index_pair_match']:,}",
              flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(reports).to_csv(args.out / 'temporal_audit.csv', index=False)
    pd.DataFrame(matches).to_csv(args.out / 'index_pair_match_screen.csv', index=False)
    (args.out / 'manifest.json').write_text(json.dumps({
        'eligible_episodes_by_site': EXPECTED,
        'eligible_opportunities': 4850020,
        'observed_ast_results': 2475967,
        'eligible_antibiotics': 42,
        'notes': [
            'Nursing home values are day offsets, not counts of visits.',
            'Same-day historical resistance is excluded from pre-culture candidates.',
            'Index-pair matching uses literal casefolded names only; synonyms can be missed.',
            'A matching index organism-drug pair is not proof of shared event identity.',
            'No linked row and NULL do not establish clinical absence.',
        ],
    }, indent=2) + '\n', encoding='utf-8')
    print(f'STAGE 4B COMPLETE: {args.out}')


if __name__ == '__main__':
    main()
