from dataclasses import dataclass, asdict, field
from abc import ABC, abstractmethod
import time
import subprocess
import numpy as np
from ..graphs import GraphCompiler

@dataclass
class AnalysisInput:
    case_id: str
    data: object
    graph: str
    query: object
    seed: int
    information_regime: str = 'graph_variables'

    @classmethod
    def from_case(cls, case, include_auxiliary=False):
        return cls(case.case_id, case.estimator_input(include_auxiliary), case.scenario.graph, case.scenario.query, case.spec.mechanism_seed, 'extended' if include_auxiliary else 'graph_variables')

    @property
    def target(self):
        return self.query.variables[0]

    @property
    def compiled(self):
        return GraphCompiler.compile(self.graph)

    @property
    def mgraph(self):
        from amr_identifiability.adapters import as_mgraph
        return as_mgraph(self.graph)

    def graph_data(self):
        return self.data[list(self.compiled.substantive)].copy()

@dataclass
class SoftwareResult:
    software: str
    method: str
    task: str
    scope: str
    status: str
    estimate: float = np.nan
    identified: bool | None = None
    lower: float = np.nan
    upper: float = np.nan
    interval_type: str = ''
    formula: str = ''
    message: str = ''
    assumptions: str = ''
    p_value: float = np.nan
    p_adjusted: float = np.nan
    runtime: float = np.nan
    native: bool = True
    diagnostics: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)

class SoftwareAdapter(ABC):
    name = 'Base'

    def __init__(self, config):
        self.config = config

    def result(self, method, task, scope, status, **kw):
        return SoftwareResult(self.name, method, task, scope, status, **kw)

    def timed(self, method, task, scope, fn):
        t = time.perf_counter()
        try:
            r = fn()
        except (ImportError, ModuleNotFoundError) as e:
            r = self.result(method, task, scope, 'UNAVAILABLE', message=str(e))
        except subprocess.TimeoutExpired as e:
            r = self.result(method, task, scope, 'TIMEOUT', message=str(e))
        except Exception as e:
            r = self.result(method, task, scope, 'ERROR', message=f'{type(e).__name__}: {e}')
        r.runtime = time.perf_counter() - t
        return r

    @abstractmethod
    def run(self, inputs):
        ...

    def execute(self, inputs):
        from dataclasses import replace
        try:
            rows = self.run(replace(inputs, data=inputs.data.copy(deep=True)))
        except Exception as e:
            rows = [self.timed('Execution', 'Execution', inputs.query.label, lambda: (_ for _ in ()).throw(e))]
        if not rows:
            rows = [self.result('Execution', 'Execution', inputs.query.label, 'ERROR', message='No results')]
        for r in rows:
            if r.status == 'ESTIMATED' and (not np.isfinite(r.estimate) or not 0 <= r.estimate <= 1):
                r.status = 'ERROR'
                r.message += ' Invalid probability.'
        return rows
