"""Immutable experimental settings and deterministic case identities."""
from dataclasses import dataclass, asdict
import hashlib
import json
from itertools import product

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()

@dataclass(frozen=True)
class BenchmarkConfig:
    dataset_id: int = 891
    target: str = 'Diabetes_binary'
    seed: int = 42
    alpha: float = 0.05
    bootstrap: int = 0
    identification_timeout: int = 30
    execution_timeout: int = 600
    output_dir: str = 'benchmark_output'

@dataclass(frozen=True)
class ExecutionProfile:
    name: str = 'pilot'
    sample_sizes: tuple = (5000,)
    missingness_rates: tuple = (0.1, 0.3, 0.6)
    selection_strengths: tuple = (2.0,)
    repetitions: int = 2
    auxiliary_rate: float = 0.25
    track: str = 'integration'
    require_validation: bool = True

    def __post_init__(self):
        if self.track not in {'integration', 'estimation', 'diagnostics'}:
            raise ValueError('Invalid track')
        if not self.sample_sizes or min(self.sample_sizes) < 2 or self.repetitions < 1:
            raise ValueError('Invalid sizes')
        if not self.missingness_rates or not all((0 < q < 1 for q in (*self.missingness_rates, self.auxiliary_rate))):
            raise ValueError('Invalid rates')
        if not self.selection_strengths or min(self.selection_strengths) < 0:
            raise ValueError('Invalid strength')

@dataclass(frozen=True)
class SimulationSpec:
    scenario_id: str
    sample_size: int
    missingness_rate: float
    selection_strength: float
    replication: int = 0
    seed: int = 42
    auxiliary_rate: float = 0.25

    def __post_init__(self):
        if self.sample_size < 2 or not 0 < self.missingness_rate < 1 or (not 0 < self.auxiliary_rate < 1) or (self.selection_strength < 0):
            raise ValueError('Invalid simulation specification')

    def derive_seed(self, *parts):
        return int(digest([self.seed, *parts])[:8], 16)

    @property
    def population_seed(self):
        return self.derive_seed('population', self.sample_size, self.replication)

    @property
    def mechanism_seed(self):
        return self.derive_seed('mask', self.scenario_id, self.sample_size, self.replication)

    @property
    def case_id(self):
        return digest(asdict(self))[:24]

class ExperimentPlanner:

    def __init__(self, registry, profile, seed=42):
        self.registry, self.profile, self.seed = (registry, profile, seed)

    def specifications(self, shard=0, n_shards=1):
        if not 0 <= shard < n_shards:
            raise ValueError('Invalid shard')
        p = self.profile
        for s, n, q, b, r in product(self.registry, p.sample_sizes, p.missingness_rates, p.selection_strengths, range(p.repetitions)):
            if p.track == 'estimation' and (s.category == 'C09' or s.id in {'G21', 'G27'}):
                continue
            if p.track == 'diagnostics' and s.category != 'C09':
                continue
            if s.id == 'G27' and n % 2:
                continue
            spec = SimulationSpec(s.id, n, q, b, r, self.seed, p.auxiliary_rate)
            if int(spec.case_id, 16) % n_shards == shard:
                yield spec

    def count(self):
        return sum((1 for _ in self.specifications()))

    def report(self):
        import pandas as pd
        return pd.Series({**asdict(self.profile), 'Experiments': self.count()})
