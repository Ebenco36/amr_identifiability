"""Transactional, resumable execution. One process per shard/database recommended."""
from dataclasses import asdict
from contextlib import contextmanager
from pathlib import Path
import hashlib
import json
import sqlite3
import time
import numpy as np
import pandas as pd
from .config import ExperimentPlanner, digest
from .adapters import AnalysisInput, build_adapters, MGraphDiagnosticAdapter
from .environment import EnvironmentValidator

class BenchmarkSerializer:

    @classmethod
    def clean(cls, v):
        if isinstance(v, dict):
            return {str(k): cls.clean(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [cls.clean(x) for x in v]
        if isinstance(v, np.ndarray):
            return cls.clean(v.tolist())
        if isinstance(v, np.generic):
            return cls.clean(v.item())
        if isinstance(v, float) and (not np.isfinite(v)):
            return None
        if v is pd.NA:
            return None
        return v

    @classmethod
    def dumps(cls, v):
        return json.dumps(cls.clean(v), sort_keys=True, allow_nan=False, default=str)

class ResultStore:

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript('CREATE TABLE IF NOT EXISTS runs(id TEXT PRIMARY KEY,manifest TEXT NOT NULL);\n            CREATE TABLE IF NOT EXISTS cases(run TEXT,case_id TEXT,metadata TEXT NOT NULL,status TEXT NOT NULL,PRIMARY KEY(run,case_id),FOREIGN KEY(run) REFERENCES runs(id));\n            CREATE TABLE IF NOT EXISTS executions(run TEXT,case_id TEXT,adapter TEXT,payload TEXT NOT NULL,elapsed REAL,PRIMARY KEY(run,case_id,adapter),FOREIGN KEY(run,case_id) REFERENCES cases(run,case_id));')

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=60)
        db.execute('PRAGMA foreign_keys=ON')
        try:
            with db:
                yield db
        finally:
            db.close()

    def register(self, run, manifest):
        with self.connect() as db:
            raw = BenchmarkSerializer.dumps(manifest)
            db.execute('INSERT OR IGNORE INTO runs VALUES (?,?)', (run, raw))
            if db.execute('SELECT manifest FROM runs WHERE id=?', (run,)).fetchone()[0] != raw:
                raise RuntimeError('Run identity collision')

    def save_case(self, run, case_id, meta, status='GENERATED'):
        with self.connect() as db:
            old = db.execute('SELECT metadata FROM cases WHERE run=? AND case_id=?', (run, case_id)).fetchone()
            if old:
                prev = json.loads(old[0]).get('fingerprint')
                if prev and prev != meta.get('fingerprint'):
                    raise RuntimeError('Checkpoint data changed')
            db.execute('INSERT INTO cases VALUES (?,?,?,?) ON CONFLICT(run,case_id) DO UPDATE SET metadata=excluded.metadata,status=excluded.status', (run, case_id, BenchmarkSerializer.dumps(meta), status))

    def save_execution(self, run, case_id, adapter, rows, elapsed):
        with self.connect() as db:
            db.execute('INSERT INTO executions VALUES (?,?,?,?,?) ON CONFLICT(run,case_id,adapter) DO UPDATE SET payload=excluded.payload,elapsed=excluded.elapsed', (run, case_id, adapter, BenchmarkSerializer.dumps([r.to_dict() for r in rows]), elapsed))

    def completed(self, run, case_id, retry=False):
        with self.connect() as db:
            rows = db.execute('SELECT adapter,payload FROM executions WHERE run=? AND case_id=?', (run, case_id)).fetchall()
        return {k for k, p in rows if not retry or not any((r['status'] in {'ERROR', 'UNAVAILABLE', 'TIMEOUT'} for r in json.loads(p)))}

    def results(self, run):
        with self.connect() as db:
            rows = db.execute('SELECT e.case_id,e.adapter,e.payload,e.elapsed,c.metadata FROM executions e JOIN cases c USING(run,case_id) WHERE e.run=?', (run,)).fetchall()
        return pd.DataFrame([{**json.loads(m), 'Case_ID': cid, 'Adapter': a, 'Dispatch_seconds': t, **r} for cid, a, p, t, m in rows for r in json.loads(p)])

    def cases(self, run):
        with self.connect() as db:
            rows = db.execute('SELECT case_id,metadata,status FROM cases WHERE run=?', (run,)).fetchall()
        return pd.DataFrame([{**json.loads(m), 'Case_ID': cid, 'Generation_status': s} for cid, m, s in rows])

class BenchmarkEngine:

    def __init__(self, config, profile, dataset, registry, generator, adapters, store, manifest, validation=None, include_auxiliary=False):
        self.config, self.profile, self.dataset, self.registry, self.generator, self.adapters, self.store = (config, profile, dataset, registry, generator, adapters, store)
        self.validation, self.include_auxiliary = (validation, include_auxiliary)
        self.manifest = manifest
        self.run_id = digest(manifest)[:24]
        self.planner = ExperimentPlanner(registry, profile, config.seed)
        store.register(self.run_id, manifest)

    def selected_adapters(self, s):
        if self.profile.track == 'diagnostics':
            return {'diagnostic_' + s.test_family: MGraphDiagnosticAdapter(self.config, s.test_family)}
        selected = dict(self.adapters)
        if s.test_family:
            selected['diagnostic_' + s.test_family] = MGraphDiagnosticAdapter(self.config, s.test_family)
        return selected

    def validate_readiness(self):
        if self.profile.require_validation and (
            self.validation is None or self.validation.empty
            or 'Passed' not in self.validation
            or not self.validation['Passed'].map(lambda x: isinstance(x, (bool, np.bool_)) and bool(x)).all()
        ):
            raise RuntimeError('Independent validation gate not passed. Use an explicitly exploratory profile for integration testing.')

    def execute(self, scenario_ids=None, max_cases=None, retry_errors=False, shard=0, n_shards=1, verbose=True):
        self.validate_readiness()
        attempted = completed = failed = dispatches = 0
        for spec in self.planner.specifications(shard, n_shards):
            if scenario_ids is not None and spec.scenario_id not in scenario_ids:
                continue
            s = self.registry.get(spec.scenario_id)
            adapters = self.selected_adapters(s)
            done = self.store.completed(self.run_id, spec.case_id, retry_errors)
            pending = {k: a for k, a in adapters.items() if k not in done}
            if not pending:
                continue
            if max_cases is not None and attempted >= max_cases:
                break
            attempted += 1
            try:
                case = self.generator.generate(spec)
                inputs = AnalysisInput.from_case(case, self.include_auxiliary)
            except Exception as e:
                self.store.save_case(self.run_id, spec.case_id, {**asdict(spec), 'Scenario': s.id, 'message': str(e)}, 'ERROR')
                failed += 1
                continue
            fp = hashlib.sha256(pd.util.hash_pandas_object(inputs.data, index=True).values.tobytes() + str(list(zip(inputs.data.columns, inputs.data.dtypes.astype(str)))).encode()).hexdigest()
            meta = {**case.summary(), 'fingerprint': fp, 'Information_regime': inputs.information_regime, 'Query': s.query.label, 'Expected_marginal_ID': s.reference.marginal, 'Expected_target_law_ID': s.reference.target_law, 'Expected_full_law_ID': s.reference.full_law, 'spec': asdict(spec)}
            self.store.save_case(self.run_id, spec.case_id, meta)
            for key, adapter in pending.items():
                t = time.perf_counter()
                rows = adapter.execute(inputs)
                self.store.save_execution(self.run_id, spec.case_id, key, rows, time.perf_counter() - t)
                dispatches += 1
                if verbose:
                    print(f"{s.id} {spec.case_id[:8]} {key}: {', '.join((r.status for r in rows))}", flush=True)
            completed += 1
        self.dataset.verify_integrity()
        return {'Run_ID': self.run_id, 'Attempted_cases': attempted, 'Completed_cases': completed, 'Generation_errors': failed, 'Adapter_executions': dispatches}

class BenchmarkFactory:

    def __init__(self, config, dataset, registry, generator, environment=None):
        self.config, self.dataset, self.registry, self.generator = (config, dataset, registry, generator)
        self.environment = environment or EnvironmentValidator()

    def create(self, profile, implementation_revision='0.3.0', include_auxiliary=False, validation=None, database=None, adapters=None):
        if self.environment.results.empty:
            self.environment.validate()
        self.dataset.verify_integrity()
        adapters = build_adapters(self.config) if adapters is None else adapters
        root = Path(__file__).parent
        source_hash = digest({str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(root.rglob('*')) if p.suffix in {'.py', '.R'}})
        from .native_shadow import native_source
        try:
            native_hash = hashlib.sha256(native_source().read_bytes()).hexdigest()
        except (ImportError, OSError, ValueError):
            native_hash = None
        manifest = {'native_shadow_sha256': native_hash, 'config': asdict(self.config), 'profile': asdict(profile), 'dataset': self.dataset.summary(), 'graphs': [asdict(s) for s in self.registry], 'environment': self.environment.results.to_dict('records'), 'system': self.environment.system_info(), 'revision': implementation_revision, 'source_hash': source_hash, 'adapters': {k: type(a).__name__ for k, a in adapters.items()}, 'auxiliary': include_auxiliary}
        return BenchmarkEngine(self.config, profile, self.dataset, self.registry, self.generator, adapters, ResultStore(database or Path(self.config.output_dir) / 'benchmark.sqlite'), manifest, validation, include_auxiliary)

class BenchmarkResults:

    def __init__(self, engine):
        self.engine = engine
        self.refresh()

    def refresh(self):
        self.raw = self.engine.store.results(self.engine.run_id)
        self.cases = self.engine.store.cases(self.engine.run_id)
        if not self.raw.empty:
            for c in ('estimate', 'Truth', 'Naive', 'lower', 'upper', 'runtime', 'p_value', 'p_adjusted'):
                self.raw[c] = pd.to_numeric(self.raw[c], errors='coerce')
            self.raw['Valid_estimate'] = self.raw.status.eq('ESTIMATED') & self.raw.estimate.between(0, 1)
            self.raw['Error_pp'] = (100 * (self.raw.estimate - self.raw.Truth)).where(self.raw.Valid_estimate)
            self.raw['Absolute_error_pp'] = self.raw.Error_pp.abs()
            self.raw['Squared_error_pp'] = self.raw.Error_pp ** 2
        return self

    def task(self, task):
        return self.raw.loc[self.raw.task.eq(task)].copy() if not self.raw.empty else self.raw.copy()

    def estimation(self, successful_only=False):
        d = self.task('Estimation')
        return d.loc[d.Valid_estimate] if successful_only and (not d.empty) else d

    def identification(self):
        return self.task('Identification')

    def diagnostics(self):
        return self.task('Diagnostics')

    def bounds(self):
        return self.task('Partial identification')

    def failures(self):
        return self.raw.loc[self.raw.status.isin(['ERROR', 'UNAVAILABLE', 'TIMEOUT', 'UNSUPPORTED'])].copy() if not self.raw.empty else self.raw.copy()

class CompletenessAuditor:

    def __init__(self, engine):
        self.engine = engine

    def summary(self):
        raw = self.engine.store.results(self.engine.run_id)
        recorded = set(zip(raw.Case_ID, raw.Adapter)) if not raw.empty else set()
        counts = {}
        for s in self.engine.planner.specifications():
            for k in self.engine.selected_adapters(self.engine.registry.get(s.scenario_id)):
                a = counts.setdefault(k, [0, 0])
                a[0] += 1
                a[1] += int((s.case_id, k) in recorded)
        return pd.DataFrame([{'Adapter': k, 'Planned': v[0], 'Recorded': v[1], 'Remaining': v[0] - v[1]} for k, v in counts.items()])
