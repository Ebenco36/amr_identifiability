"""Independent checks; a passing infrastructure test is not a native validation certificate."""
import numpy as np
import pandas as pd
from .config import SimulationSpec
from .adapters import AnalysisInput, shadow_rank

class IndependentRecovery:

    @staticmethod
    def available_case(data, target='Y', value=1):
        return float(data[target].dropna().eq(value).mean())

    @staticmethod
    def sequential(data, target='Y', helper='X', value=1):
        x = data[helper].dropna()
        result = 0.0
        for k, p in x.value_counts(normalize=True).items():
            y = data.loc[data[helper].eq(k), target].dropna()
            if y.empty:
                raise ValueError('Empty stratum')
            result += p * y.eq(value).mean()
        return float(result)

    @staticmethod
    def worst_case_bounds(data, target='Y', value=1):
        lo = data[target].eq(value).mean()
        return (float(lo), float(lo + data[target].isna().mean()))

class SimulationAuditor:

    def __init__(self, generator):
        self.generator = generator

    def run(self, n=1000):
        rows = []
        for s in self.generator.registry:
            try:
                spec = SimulationSpec(s.id, n, 0.3, 2.0)
                a = self.generator.generate(spec)
                b = self.generator.generate(spec)
                pd.testing.assert_frame_equal(a.observed, b.observed)
                lo, hi = IndependentRecovery.worst_case_bounds(a.observed, s.target)
                assert lo - 1e-12 <= a.truth <= hi + 1e-12
                if s.id == 'G27':
                    assert not shadow_rank(a.observed, 'Y', ['Z'])
                rows.append({'Scenario': s.id, 'Passed': True, 'Message': ''})
            except Exception as e:
                rows.append({'Scenario': s.id, 'Passed': False, 'Message': str(e)})
        return pd.DataFrame(rows)

class AdapterSmokeTest:

    def __init__(self, generator, adapters):
        self.generator, self.adapters = (generator, adapters)

    def run(self, scenario_id='G05', n=5000):
        case = self.generator.generate(SimulationSpec(scenario_id, n, 0.3, 2.0))
        i = AnalysisInput.from_case(case)
        rows = [{'Adapter': k, **case.summary(), **r.to_dict()} for k, a in self.adapters.items() for r in a.execute(i)]
        return (pd.DataFrame(rows), case)

class ValidationAcceptance:
    """Native smoke checks only. The reviewed gate must also include independent scientific tests."""

    @staticmethod
    def evaluate(smoke, simulation_audit, native_shadow_rejected=False, scientific_reviewed=False):
        checks = {'All simulation checks passed': len(simulation_audit) == 38 and simulation_audit.Passed.all(), 'Native shadow rank rejection verified': native_shadow_rejected, 'Independent scientific review complete': scientific_reviewed}
        for adapter, status in [('mgraph', 'ESTIMATED'), ('mohan_pearl', 'ESTIMATED'), ('ananke', 'IDENTIFIED'), ('flexmissing', 'ESTIMATED'), ('dosearch', 'IDENTIFIED'), ('midoc', 'TESTED'), ('mice', 'ESTIMATED'), ('missforest', 'ESTIMATED'), ('em', 'ESTIMATED'), ('baseline', 'ESTIMATED')]:
            checks[adapter] = bool((smoke.Adapter.eq(adapter) & smoke.status.eq(status)).any())
        return pd.DataFrame({'Check': list(checks), 'Passed': list(checks.values())})
