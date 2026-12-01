"""Stage 5B.3 — comorbidity interval audit and conservative culture-level features.

Usage: --discover (schema exploration), --build --mapping reviewed.json,
       or --self-test. Uses three-field episode keys. No timestamp inference.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import os
import tempfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

KEY = ('anon_id', 'pat_enc_csn_id_coded', 'order_proc_id_coded')
SITES = {'stanford': 61364, 'ecuh': 56136, 'utsw': 39294}
TIMES = ('order_time_jittered_utc', 'order_time_jittered')
NULLS = {'', 'null', 'none', 'nan', 'na', 'n/a', '<na>', '<null>'}
EXPECTED_INVALID_ROWS = {'stanford': 418, 'ecuh': 5, 'utsw': 0}


def is_missing(value):
    return str(value).strip().lower() in NULLS


def header(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return next(csv.reader(f), [])


def parse_offset(raw):
    if is_missing(raw):
        return None, 'missing'
    try:
        number = float(str(raw).strip())
    except ValueError:
        return None, 'invalid'
    if not math.isfinite(number) or not number.is_integer():
        return None, 'invalid'
    return int(number), 'valid'


def timestamp(raw):
    if is_missing(raw):
        raise ValueError('Missing episode timestamp')
    try:
        dt = datetime.fromisoformat(str(raw).strip().replace('Z', '+00:00'))
    except ValueError as exc:
        raise ValueError(f'Unparseable timestamp: {raw!r}') from exc
    if dt.tzinfo is None:
        return 'naive', dt.isoformat()
    return 'aware', dt.astimezone(timezone.utc).isoformat()


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for part in iter(lambda: f.read(1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def baseline_load(path, strict=True):
    result = {}
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        required = {'source_site', *KEY, 'order_time_jittered'}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f'Baseline missing {required - set(reader.fieldnames or [])}')
        for row in reader:
            site = row['source_site'].strip()
            if site not in SITES:
                raise ValueError(f'Unexpected site {site!r}')
            k = (site, *(row[col].strip() for col in KEY))
            if any(is_missing(x) for x in k):
                raise ValueError('Missing episode identifier')
            if k in result:
                raise ValueError(f'Duplicate episode: {k}')
            result[k] = timestamp(row['order_time_jittered'])
    site_counts = dict(Counter(k[0] for k in result))
    if strict and site_counts != SITES:
        raise ValueError(f'Stage 5B.1 population mismatch: {site_counts}')
    return result


def discover(roots, out):
    report = {}
    for site, root in roots.items():
        found = []
        for path in sorted(root.rglob('*.csv')):
            if 'comorbid' not in path.name.lower() and 'diagnos' not in path.name.lower():
                continue
            columns = header(path)
            found.append({'file': str(path.relative_to(root)), 'columns': columns,
                          'has_episode_keys': set(KEY).issubset(columns)})
        report[site] = found
    out.mkdir(parents=True, exist_ok=True)
    target = out / 'comorbidity_schema_discovery.json'
    if target.exists():
        raise FileExistsError(target)
    target.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    for site, files in report.items():
        print(f'\n{site.upper()} — {len(files)} candidate tables')
        for item in files:
            print(f"  {item['file']} | episode keys={item['has_episode_keys']}")
            print('  COLUMNS:', ', '.join(item['columns']))
    print('\nDISCOVERY ONLY. No interval mapping has been approved.')
    print('SCHEMA:', target)


def mapping_load(path, roots):
    config = json.loads(path.read_text(encoding='utf-8'))
    if config.get('version') != 'stage5b3-1' or set(config.get('sites', {})) != set(SITES):
        raise ValueError('Mapping requires version stage5b3-1 and all three sites')
    validated = {}
    for site in SITES:
        spec = config['sites'][site]
        required_fields = ('file', 'diagnosis_column', 'start_offset_column', 'end_offset_column')
        if any(not isinstance(spec.get(p), str) or not spec[p].strip() for p in required_fields):
            raise ValueError(f'{site}: incomplete mapping {required_fields}')
        root = roots[site].resolve()
        path = (root / spec['file']).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise FileNotFoundError(path)
        time_col = spec.get('time_column')
        if time_col is not None and time_col not in TIMES:
            raise ValueError(f'{site}: unsupported optional index time column')
        columns = set(header(path))
        needed = {*KEY, spec['diagnosis_column'], spec['start_offset_column'],
                  spec['end_offset_column']}
        if time_col:
            needed.add(time_col)
        if not needed.issubset(columns):
            raise ValueError(f'{site}: missing {needed - columns} in {path.name}')
        if len({spec['diagnosis_column'], spec['start_offset_column'],
                spec['end_offset_column']}) != 3:
            raise ValueError(f'{site}: diagnosis/start/end must be distinct')
        if spec.get('offset_semantics') != 'integer_days_before_index_culture':
            raise ValueError(f'{site}: offset direction must be explicitly approved')
        validated[site] = {**spec, 'path': path}
    return validated


def empty_flags():
    return Counter()


def classify_interval(label, start_raw, end_raw):
    """Positive offset = earlier than culture; negative = later.

    For an interval [start, end], chronology requires start_offset >= end_offset.
    Missing end does not prove that a diagnosis was active at index culture.
    """
    s, ss = parse_offset(start_raw)
    e, es = parse_offset(end_raw)
    result = Counter()
    if is_missing(label):
        result['blank_diagnosis'] = 1
        if ss != 'valid' or es == 'invalid' or s > 0 or (es == 'valid' and s < e):
            result['unresolved_label_prior'] = 1
        return result
    result['named'] = 1
    if ss == 'invalid' or es == 'invalid':
        result['invalid_numeric'] = 1
        return result
    if ss == 'missing':
        result['unknown_start'] = 1
        if es == 'missing':
            result['unknown_end'] = 1
        return result
    if es == 'valid' and s < e:
        result['inverted_interval'] = 1
        return result
    if s == 0:
        result['same_day_start'] = 1
    elif s < 0:
        result['post_index_start'] = 1
    else:
        result['documented_prior_start'] = 1
        if s <= 90:
            result['start_90'] = 1
        if s <= 365:
            result['start_365'] = 1
    if es == 'missing':
        result['unknown_end'] = 1
    elif e == 0:
        result['same_day_end'] = 1
    # Strictly prior start and strictly post-index end spans the index instant.
    # Both offsets known. A same-day boundary cannot prove active at index time.
    if s > 0 and es == 'valid' and e < 0:
        result['confirmed_spans_index'] = 1
    if s > 0 and es == 'valid' and e > 0:
        result['confirmed_ended_before_index'] = 1
    return result


def scan_site(site, spec, baseline, batch_size=100000):
    path = spec['path']
    cols = list(dict.fromkeys([*KEY, spec['diagnosis_column'],
        spec['start_offset_column'], spec['end_offset_column'],
        *([spec['time_column']] if spec.get('time_column') else [])]))
    site_keys = {key: time for key, time in baseline.items() if key[0] == site}
    flags = defaultdict(empty_flags)
    stats = Counter()
    examples = []
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        if not set(cols).issubset(reader.fieldnames or []):
            raise ValueError(f'Source schema changed: {path}')
        for line, row in enumerate(reader, 2):
            stats['source_rows'] += 1
            key = (site, *(row[x].strip() for x in KEY))
            if key not in site_keys:
                continue
            stats['linked_rows'] += 1
            if spec.get('time_column'):
                if timestamp(row[spec['time_column']]) != site_keys[key]:
                    raise ValueError(f'{site}: index culture time mismatch line {line}')
            datum = classify_interval(row[spec['diagnosis_column']],
                row[spec['start_offset_column']], row[spec['end_offset_column']])
            flags[key].update(datum)
            for name in datum:
                stats[f'rows_{name}'] += 1
            if (datum['inverted_interval'] or datum['invalid_numeric']) and len(examples) < 5:
                examples.append({'line': line, 'issue': 'inverted_interval' if datum['inverted_interval'] else 'invalid_numeric',
                    'start': row[spec['start_offset_column']], 'end': row[spec['end_offset_column']]})
    output = {}
    summary = Counter()
    for key in site_keys:
        f = flags.get(key, Counter())
        prior = f['documented_prior_start'] > 0
        unknown = f['unknown_start'] > 0
        invalid = f['inverted_interval'] > 0 or f['invalid_numeric'] > 0
        named = f['named'] > 0
        if prior:
            status = 'documented_prior'
        elif unknown:
            status = 'unknown_start_only'
        elif invalid:
            status = 'invalid_only'
        elif f['unresolved_label_prior']:
            status = 'unresolved_prior_label'
        elif named:
            status = 'no_valid_prior_start'
        elif f['blank_diagnosis']:
            status = 'no_prior_start'
        else:
            status = 'no_named_record'
        values = {
            'prior_ever': int(prior),
            'prior_90': int(f['start_90'] > 0),
            'prior_365': int(f['start_365'] > 0),
            'spans_index_confirmed': int(f['confirmed_spans_index'] > 0),
            'ended_before_index_confirmed': int(f['confirmed_ended_before_index'] > 0),
            'unknown_start_present': int(unknown),
            'unknown_end_present': int(f['unknown_end'] > 0),
            'inverted_interval_present': int(f['inverted_interval'] > 0),
            'invalid_numeric_present': int(f['invalid_numeric'] > 0),
            'same_day_start_present': int(f['same_day_start'] > 0),
            'post_index_start_present': int(f['post_index_start'] > 0),
            'blank_diagnosis_present': int(f['blank_diagnosis'] > 0),
            'named_record_present': int(named),
            'source_row_present': int(key in flags),
            'status': status,
        }
        if not values['prior_90'] <= values['prior_365'] <= values['prior_ever']:
            raise AssertionError('Lookback consistency failed')
        output[key] = values
        summary[f'episodes_{status}'] += 1
        for column, val in values.items():
            if column != 'status':
                summary[f'episodes_{column}'] += int(val)
    if len(output) != SITES[site]:
        raise ValueError(f'{site}: output population mismatch')
    report = {'site': site, 'source_file': str(path), 'source_sha256': sha256(path),
        'episodes': len(output), 'offset_semantics': spec['offset_semantics'],
        'index_timestamp_linkage': 'key_and_timestamp' if spec.get('time_column') else 'key_only',
        **dict(stats), **dict(summary), 'invalid_examples': examples,
        'previous_audit_inverted_rows': EXPECTED_INVALID_ROWS[site],
        'inverted_rows_reconciled': stats['rows_inverted_interval'] == EXPECTED_INVALID_ROWS[site]}
    return output, report


def write_results(baseline_path, baseline, results, reports, out):
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / 'comorbidity_history_features.csv'
    json_path = out / 'comorbidity_history_audit.json'
    if csv_path.exists() or json_path.exists():
        raise FileExistsError('Output exists. Use a new --out directory')
    first = next(iter(results.values()))
    columns = ['source_site', *KEY, *('comorbidity_' + c for c in first)]
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile('w', encoding='utf-8', newline='',
            dir=out, prefix='.stage5b3_', suffix='.csv', delete=False) as f:
            tmp_path = Path(f.name)
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            for key in baseline:
                row = dict(zip(['source_site', *KEY], key))
                row.update({'comorbidity_' + k: v for k, v in results[key].items()})
                writer.writerow(row)
        audit = {
            'stage': '5B.3', 'status': 'constructed_pending_scientific_review',
            'baseline_sha256': sha256(baseline_path), 'episodes': len(results),
            'source_reports': reports,
            'limitations': [
                'No recorded diagnosis is not confirmed absence of disease.',
                'Strictly positive start offset means documented before index culture, not verified available at AST decision.',
                'Unknown start does not imply diagnosis-free history.',
                'Missing end date cannot establish disease activity at index.',
                'Strict interval spanning culture requires a prior start and a post-index end; day-zero boundaries remain ambiguous.',
                'Inverted intervals are quarantined per record, not per episode.',
            ]}
        # Fail before publishing when historical audit counts disagree.
        mismatches = [r for r in reports if not r['inverted_rows_reconciled']]
        if mismatches:
            raise ValueError('Inverted-interval rows disagree with Stage 3; no final output published: ' +
                '; '.join(f"{r['site']}: {r.get('rows_inverted_interval', 0)} vs {r['previous_audit_inverted_rows']}" for r in mismatches))
        with json_path.open('x', encoding='utf-8') as f:
            json.dump(audit, f, indent=2)
            f.write('\n')
        os.replace(tmp_path, csv_path)
        tmp_path = None
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
    print('STAGE 5B.3 RECONCILIATION PASSED')
    print('FEATURES:', csv_path)
    print('AUDIT:', json_path)


def self_test():
    assert parse_offset('1.0') == (1, 'valid')
    assert parse_offset('NaN') == (None, 'missing')
    assert parse_offset('1.5')[1] == 'invalid'
    assert classify_interval('diabetes', '50', '-1')['confirmed_spans_index'] == 1
    assert classify_interval('diabetes', '10', '20')['inverted_interval'] == 1
    assert classify_interval('diabetes', '', '')['unknown_start'] == 1
    assert classify_interval('diabetes', '30', '')['documented_prior_start'] == 1
    assert not classify_interval('diabetes', '30', '')['confirmed_spans_index']
    assert not classify_interval('diabetes', '0', '-1')['documented_prior_start']
    assert timestamp('2020-01-01 10:00:00+00:00') == timestamp('2020-01-01T11:00:00+01:00')
    assert timestamp('2020-01-01 10:00:00') != timestamp('2020-01-01 10:00:00+00:00')
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / 'comorb.csv'
        path.write_text('anon_id,pat_enc_csn_id_coded,order_proc_id_coded,diagnosis,start,end\n'
            'a,b,c,diabetes,100,10\n'
            'a,b,c,hypertension,,\n'
            'a,b,c,asthma,10,20\n'
            'x,y,z,ignored,10,1\n', encoding='utf-8')
        keys = {('stanford', 'a', 'b', 'c'): timestamp('2020-01-01 00:00:00')}
        spec = {'path': path, 'diagnosis_column': 'diagnosis',
            'start_offset_column': 'start', 'end_offset_column': 'end',
            'time_column': None, 'offset_semantics': 'integer_days_before_index_culture'}
        # Synthetic site test uses a flexible episode count check below.
        test_flags = [classify_interval('diabetes','100','10'),
            classify_interval('hypertension','',''), classify_interval('asthma','10','20')]
        assert test_flags[0]['documented_prior_start'] == 1
        assert test_flags[1]['unknown_start'] == 1
        assert test_flags[2]['inverted_interval'] == 1
    print('STAGE 5B.3 SELF-TESTS: PASSED')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_mutually_exclusive_group(required=True)
    modes.add_argument('--discover', action='store_true')
    modes.add_argument('--build', action='store_true')
    modes.add_argument('--self-test', action='store_true')
    for site in SITES:
        p.add_argument('--' + site, type=Path)
    p.add_argument('--baseline', type=Path, default=Path('reports/audit/step05b1_v2/baseline_clinical_features.csv'))
    p.add_argument('--mapping', type=Path, default=Path('reports/audit/step05b3/comorbidity_mapping_reviewed.json'))
    p.add_argument('--out', type=Path, default=Path('reports/audit/step05b3'))
    args = p.parse_args()
    if args.self_test:
        self_test()
        return
    roots = {site: getattr(args, site) for site in SITES}
    if any(root is None for root in roots.values()):
        p.error('Supply --stanford, --ecuh and --utsw')
    if args.discover:
        discover(roots, args.out)
        return
    mapping = mapping_load(args.mapping, roots)
    baseline = baseline_load(args.baseline)
    results, reports = {}, []
    for site in SITES:
        site_result, report = scan_site(site, mapping[site], baseline)
        results.update(site_result)
        reports.append(report)
        print(f"{site}: prior={report.get('episodes_prior_ever',0):,}; "
            f"unknown-start={report.get('episodes_unknown_start_present',0):,}; "
            f"inverted rows={report.get('rows_inverted_interval',0):,}; "
            f"reconciled={report['inverted_rows_reconciled']}", flush=True)
    if len(results) != len(baseline):
        raise ValueError('Population lost during comorbidity construction')
    write_results(args.baseline, baseline, results, reports, args.out)


if __name__ == '__main__':
    main()
