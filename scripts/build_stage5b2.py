
"""Stage 5B.2: episode-level documented prior medications, organisms and procedures.

Standalone, read-only source ingestion. Output contains pseudonymised identifiers.
Strict positive integer day offsets only; zero is temporally ambiguous.
No qualifying record means 'not documented', not clinical absence.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

KEY = ('anon_id', 'pat_enc_csn_id_coded', 'order_proc_id_coded')
SITES = {'stanford': 61364, 'ecuh': 56136, 'utsw': 39294}
NULL = {'', 'null', 'none', 'nan', 'na', 'n/a', '<na>', '<null>'}
TIMES = ('order_time_jittered_utc', 'order_time_jittered')

SOURCES = {
    'stanford': {
        'med': (
            'microbiology_cultures_prior_med.csv',
            'medication_name',
            'medication_time_to_culturetime',
        ),
        'organism': (
            'microbiology_culture_prior_infecting_organism.csv',
            'prior_organism',
            'prior_infecting_organism_days_to_culutre',
        ),
        'procedure': (
            'microbiology_cultures_priorprocedures.csv',
            'procedure_description',
            'procedure_time_to_culturetime',
        ),
    },
    'ecuh': {
        'med': (
            '010_microbiology_cultures_prior_med.csv',
            'medication_name',
            'medication_time_to_culturetime',
        ),
        'organism': (
            '09_microbiology_cultures_prior_infecting_organism.csv',
            'prior_organism',
            'prior_infecting_organism_days_to_culture',
        ),
        'procedure': (
            '011_microbiology_cultures_prior_procedures.csv',
            'procedure_description',
            'procedure_time_to_culturetime',
        ),
    },
    'utsw': {
        'med': (
            'microbiology_cultures_prior_med.csv',
            'medication_name',
            'medication_time_to_culturetime',
        ),
        'organism': (
            'microbiology_culture_prior_infecting_organism.csv',
            'prior_organism',
            'prior_infecting_organism_days_to_culture',
        ),
        'procedure': (
            'microbiology_cultures_prior_procedures.csv',
            'procedure_description',
            'procedure_time_to_culturetime',
        ),
    },
}

# Previously audited episode counts, used as independent regression gates.
REFERENCE = {
    'stanford': {
        'med_prior': 40572,
        'med_90': 17851,
        'med_365': 30157,
        'organism_prior': 27000,
        'organism_90': 9341,
        'organism_365': 17876,
        'procedure_prior': 17773,
        'procedure_90': 4581,
        'procedure_365': 8462,
    },
    'ecuh': {
        'med_prior': 34835,
        'med_90': 7931,
        'med_365': 17157,
        'organism_prior': 23653,
        'organism_90': 5560,
        'organism_365': 11784,
        'procedure_prior': 5251,
        'procedure_90': 1087,
        'procedure_365': 1879,
    },
    'utsw': {
        'med_prior': 28299,
        'med_90': 11915,
        'med_365': 20413,
        'organism_prior': 10206,
        'organism_90': 1990,
        'organism_365': 4070,
        'procedure_prior': 4909,
        'procedure_90': 1216,
        'procedure_365': 2237,
    },
}


def norm(x):
    return ' '.join(str(x).strip().casefold().split())


def parse_timestamp(x):
    raw = str(x).strip().replace(' UTC', '+00:00')
    if norm(raw) in NULL:
        raise ValueError('missing timestamp')

    dt = datetime.fromisoformat(raw.replace('Z', '+00:00'))
    if dt.tzinfo is None:
        return 'naive', dt.isoformat(timespec='seconds')

    return (
        'aware',
        dt.astimezone(timezone.utc)
        .replace(tzinfo=None)
        .isoformat(timespec='seconds'),
    )


def compare_time(actual, expected):
    """Do not silently equate timezone-naive and aware timestamps."""
    a, b = parse_timestamp(actual), parse_timestamp(expected)
    if a[0] != b[0]:
        return 'mixed_timezone'
    return 'match' if a[1] == b[1] else 'mismatch'


def parse_day(raw):
    s = norm(raw)
    if s in NULL:
        return None, 'missing'

    try:
        value = float(s)
    except ValueError:
        return None, 'invalid'

    if not math.isfinite(value) or not value.is_integer():
        return None, 'invalid'

    day = int(value)
    return day, (
        'prior' if day > 0
        else ('same_day' if day == 0 else 'post')
    )


def read_baseline(path):
    """Require Stage 5B.1 features, not a new ad hoc population."""
    required = {
        'source_site',
        *KEY,
        'order_time_jittered',
        'age_category',
        'gender_source_code',
        'care_setting',
        'adi_raw',
    }
    rows = {}

    with path.open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)

        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(
                f'Missing Stage 5B.1 columns: {sorted(missing)}'
            )

        for item in reader:
            site = item['source_site'].strip()
            if site not in SITES:
                raise ValueError(f'Unexpected site: {site}')

            key = (site,) + tuple(
                item[k].strip() for k in KEY
            )

            if key in rows:
                raise ValueError('Duplicate Stage 5B.1 episode')

            rows[key] = item

    counts = dict(Counter(k[0] for k in rows))

    if counts != SITES:
        raise ValueError(
            f'Stage 5B.1 population contract failed: {counts}'
        )

    return rows


def source_schema(path, label, offset):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        head = next(csv.reader(handle), [])

    ts = next((x for x in TIMES if x in head), None)

    required = {*KEY, label, offset}
    if ts is None or not required.issubset(head):
        raise ValueError(
            f'Invalid historical source schema: {path}: {head}'
        )

    cols = list(dict.fromkeys([*KEY, ts, label, offset]))
    return ts, cols


def process_source(site, kind, root, base_rows, chunk_size):
    filename, label_col, offset_col = SOURCES[site][kind]
    path = resolve_history_source(
        root=root,
        kind=kind,
        configured_filename=filename,
    )

    time_col, cols = source_schema(
        path, label_col, offset_col
    )

    def empty_state():
        return {
            'linked': False,
            'prior': False,
            '90': False,
            '365': False,
            'same_day': False,
            'post': False,
            'missing_offset': False,
            'invalid_offset': False,
            'blank_label': False,
        }

    state = defaultdict(empty_state)
    stats = Counter()
    time_examples = []

    for chunk in pd.read_csv(
        path,
        dtype=str,
        usecols=cols,
        chunksize=chunk_size,
        keep_default_na=False,
        na_filter=False,
    ):
        stats['source_rows'] += len(chunk)

        for record in chunk.itertuples(index=False, name=None):
            row = dict(zip(cols, record))

            key = (site,) + tuple(
                row[c].strip() for c in KEY
            )

            base = base_rows.get(key)
            if base is None:
                continue

            stats['linked_rows'] += 1

            relationship = compare_time(
                row[time_col],
                base['order_time_jittered'],
            )

            if relationship == 'mismatch':
                raise ValueError(
                    f'{site}/{kind}: linked index timestamp mismatch'
                )

            if relationship == 'mixed_timezone':
                stats['mixed_timezone_rows'] += 1

                if len(time_examples) < 3:
                    time_examples.append({
                        'baseline_time': base['order_time_jittered'],
                        'source_time': row[time_col],
                    })
                continue

            entry = state[key]
            entry['linked'] = True

            day, timing = parse_day(row[offset_col])
            label_ok = norm(row[label_col]) not in NULL

            if not label_ok:
                entry['blank_label'] = True
                stats['blank_label_rows'] += 1
                continue

            if timing in ('missing', 'invalid'):
                entry[f'{timing}_offset'] = True
            else:
                entry[timing] = True

                if timing == 'prior':
                    if day <= 90:
                        entry['90'] = True
                    if day <= 365:
                        entry['365'] = True

            stats[f'labelled_{timing}_rows'] += 1

    if stats['mixed_timezone_rows']:
        raise ValueError(
            f'{site}/{kind}: {stats["mixed_timezone_rows"]} '
            'linked rows have mixed aware/naive timestamps. '
            'No timezone was assumed. '
            f'Examples: {time_examples}'
        )

    values = {}
    report = {
        'site': site,
        'kind': kind,
        'source_file': filename,
        **dict(stats),
    }

    for key in (k for k in base_rows if k[0] == site):
        s = state[key]

        if s['prior']:
            status = 'documented_prior'
        elif s['same_day']:
            status = 'same_day_only'
        elif s['post']:
            status = 'post_only'
        elif (
            s['missing_offset']
            or s['invalid_offset']
            or s['blank_label']
        ):
            status = 'unusable_or_unlabelled'
        else:
            status = 'no_qualifying_record'

        values[key] = {
            'status': status,
            'prior': int(s['prior']),
            'prior_90': int(s['90']),
            'prior_365': int(s['365']),
            'same_day': int(s['same_day']),
            'post': int(s['post']),
            'linked': int(s['linked']),
            'blank_label': int(s['blank_label']),
            'missing_offset': int(s['missing_offset']),
            'invalid_offset': int(s['invalid_offset']),
        }

        report[f'episodes_{status}'] = (
            report.get(f'episodes_{status}', 0) + 1
        )

    for name, flag in (
        ('prior', 'prior'),
        ('90', 'prior_90'),
        ('365', 'prior_365'),
        ('same_day', 'same_day'),
        ('linked', 'linked'),
        ('blank_label', 'blank_label'),
    ):
        report[f'episodes_{name}'] = sum(
            v[flag] for v in values.values()
        )

    states = (
        'documented_prior',
        'same_day_only',
        'post_only',
        'unusable_or_unlabelled',
        'no_qualifying_record',
    )

    if sum(
        report.get(f'episodes_{status}', 0)
        for status in states
    ) != SITES[site]:
        raise AssertionError(
            f'{site}/{kind}: episode-status partition failed'
        )

    if not (
        report['episodes_90']
        <= report['episodes_365']
        <= report['episodes_prior']
    ):
        raise AssertionError(
            f'{site}/{kind}: lookback monotonicity failed'
        )

    return values, report


def sha256(path):
    h = hashlib.sha256()

    with path.open('rb') as handle:
        for block in iter(
            lambda: handle.read(1024 * 1024),
            b'',
        ):
            h.update(block)

    return h.hexdigest()


def run(args):
    base_path = args.baseline
    base = read_baseline(base_path)

    results = {}
    reports = []

    for site in SITES:
        root = getattr(args, site)

        for kind in ('med', 'organism', 'procedure'):
            values, report = process_source(
                site=site,
                kind=kind,
                root=root,
                base_rows=base,
                chunk_size=args.chunk_size,
            )

            results[(site, kind)] = values
            reports.append(report)

            print(
                f'{site}/{kind}: '
                f'prior={report["episodes_prior"]:,}, '
                f'90d={report["episodes_90"]:,}, '
                f'365d={report["episodes_365"]:,}, '
                f'same-day={report["episodes_same_day"]:,}',
                flush=True,
            )

            # Reconcile with earlier independent source audits.
            for name, column in (
                ('prior', 'episodes_prior'),
                ('90', 'episodes_90'),
                ('365', 'episodes_365'),
            ):
                expected = REFERENCE[site][f'{kind}_{name}']
                actual = report[column]

                if actual != expected:
                    raise ValueError(
                        f'{site}/{kind}: Stage 3/4A '
                        f'reconciliation FAILED for {name}: '
                        f'actual={actual}, expected={expected}'
                    )

    args.out.mkdir(parents=True, exist_ok=True)

    dest = args.out / 'clinical_history_features.csv'
    audit = args.out / 'clinical_history_audit.json'

    if dest.exists() or audit.exists():
        raise FileExistsError(
            'Stage 5B.2 output already exists. '
            'Choose a new --out directory.'
        )

    columns = [
        'source_site',
        *KEY,
        'order_time_jittered',
    ]

    fields = (
        'status',
        'prior',
        'prior_90',
        'prior_365',
        'same_day',
        'post',
        'linked',
        'blank_label',
        'missing_offset',
        'invalid_offset',
    )

    for kind in ('med', 'organism', 'procedure'):
        columns.extend(
            f'{kind}_{field}' for field in fields
        )

    with dest.open(
        'x',
        encoding='utf-8',
        newline='',
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=columns,
        )
        writer.writeheader()

        for key, original in base.items():
            row = {
                'source_site': key[0],
                **dict(zip(KEY, key[1:])),
                'order_time_jittered': (
                    original['order_time_jittered']
                ),
            }

            for kind in ('med', 'organism', 'procedure'):
                feature_values = results[(key[0], kind)][key]

                row.update({
                    f'{kind}_{name}': value
                    for name, value in feature_values.items()
                })

            writer.writerow(row)

    audit.write_text(
        json.dumps(
            {
                'stage': '5B.2',
                'status': 'constructed_pending_review',
                'baseline_file': str(base_path),
                'baseline_sha256': sha256(base_path),
                'episodes': len(base),
                'source_audits': reports,
                'notes': [
                    (
                        'Zero means no qualifying documented '
                        'record, not clinical absence.'
                    ),
                    (
                        'Zero-day offsets are excluded from '
                        'strictly prior features.'
                    ),
                    (
                        'Absence of a source row is not '
                        'evidence of complete clinical history.'
                    ),
                    (
                        'Recorded index time is not necessarily '
                        'the AST testing or reporting decision time.'
                    ),
                ],
            },
            indent=2,
        ) + '\n',
        encoding='utf-8',
    )

    print(
        f'STAGE 5B.2 RECONCILED: {len(base):,} episodes'
    )
    print(f'DATA: {dest}')
    print(f'AUDIT: {audit}')


def self_test():
    assert parse_day('90.0') == (90, 'prior')
    assert parse_day('0') == (0, 'same_day')
    assert parse_day('-2') == (-2, 'post')
    assert parse_day('1.5')[1] == 'invalid'
    assert parse_day('NULL')[1] == 'missing'

    assert compare_time(
        '2018-01-01T10:00:00Z',
        '2018-01-01 10:00:00+00:00',
    ) == 'match'

    assert compare_time(
        '2018-01-01 10:00:00',
        '2018-01-01 10:00:00+00:00',
    ) == 'mixed_timezone'

    assert compare_time(
        '2018-01-01 10:00:00',
        '2018-01-02 10:00:00',
    ) == 'mismatch'

    print('STAGE 5B.2 SELF-TESTS: PASSED')


def resolve_history_source(root: Path, kind: str, configured_filename: str) -> Path:
    """Resolve a history source without silently selecting an ambiguous file."""

    configured = root / configured_filename

    if configured.is_file():
        return configured

    patterns = {
        "med": "*prior*med*.csv",
        "organism": "*prior*infecting*organism*.csv",
        "procedure": "*prior*procedure*.csv",
    }

    matches = sorted(
        path
        for path in root.rglob(patterns[kind])
        if path.is_file()
    )

    if len(matches) != 1:
        raise ValueError(
            f"Cannot uniquely resolve {kind} source under {root}. "
            f"Configured path: {configured_filename}. "
            f"Candidates: {[str(p) for p in matches]}"
        )

    print(
        f"SOURCE RESOLVED: {kind}: "
        f"{configured_filename} -> {matches[0].name}",
        flush=True,
    )

    return matches[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        '--self-test',
        action='store_true',
    )

    parser.add_argument(
        '--baseline',
        type=Path,
        default=Path(
            'reports/audit/step05b1_v2/'
            'baseline_clinical_features.csv'
        ),
    )

    for site in SITES:
        parser.add_argument(
            f'--{site}',
            type=Path,
        )

    parser.add_argument(
        '--out',
        type=Path,
        default=Path('reports/audit/step05b2'),
    )

    parser.add_argument(
        '--chunk-size',
        type=int,
        default=100000,
    )

    args = parser.parse_args()

    if args.self_test:
        self_test()
        return

    if args.chunk_size < 1:
        parser.error('--chunk-size must be positive')

    if any(
        getattr(args, site) is None
        for site in SITES
    ):
        parser.error('All three site roots are required')

    run(args)


if __name__ == '__main__':
    main()
