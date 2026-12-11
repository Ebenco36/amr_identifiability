"""Scope-aware identification and matched numerical evaluation."""
import numpy as np
import pandas as pd
from scipy.stats import norm
from .config import digest
from .environment import SoftwareRegistry

class SoftwareCoverage:

    def __init__(self, results, software_registry=None):
        self.results = results
        self.registry = software_registry or SoftwareRegistry()

    def table(self):
        d = self.results.raw
        rows = []
        for s in self.registry:
            g = d.loc[d.software.eq(s.name)] if not d.empty else d
            counts = g.status.value_counts().to_dict() if not g.empty else {}
            rows.append({'Software': s.name, 'Represented': not g.empty, 'Cases': g.Case_ID.nunique() if not g.empty else 0, **{k: counts.get(k, 0) for k in ['IDENTIFIED', 'NON_IDENTIFIED', 'UNRESOLVED', 'ESTIMATED', 'TESTED', 'BOUNDED', 'ERROR', 'UNAVAILABLE', 'UNSUPPORTED', 'NOT_APPLICABLE', 'TIMEOUT']}})
        return pd.DataFrame(rows)

    def report(self):
        print(self.table().to_string(index=False))

class MonteCarloStatistics:

    @staticmethod
    def mean_interval(values, alpha=0.05):
        a = np.asarray(values, float)
        a = a[np.isfinite(a)]
        if len(a) < 2:
            return (np.nan, np.nan, np.nan)
        se = a.std(ddof=1) / np.sqrt(len(a))
        z = norm.ppf(1 - alpha / 2)
        return (se, a.mean() - z * se, a.mean() + z * se)

    @staticmethod
    def wilson(k, n, alpha=0.05):
        if n == 0:
            return (np.nan, np.nan)
        p = k / n
        z = norm.ppf(1 - alpha / 2)
        den = 1 + z * z / n
        mid = (p + z * z / (2 * n)) / den
        half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
        return (max(0, mid - half), min(1, mid + half))

class MethodRegistry:
    ESTIMATORS = {'baseline': ['Available-case', 'Complete-case', 'Standardization', 'IPW', 'AIPW'], 'mgraph': ['plugin', 'logistic', 'gcomp', 'aipw', 'aipw_interactions', 'pattern', 'pattern_loglinear', 'shadow', 'ccmv_ipw', 'ccmv_pm', 'ccmv_dr'], 'mohan_pearl': ['Theorem 1 — Sequential factorization', 'Theorem 2 — R-factorization', 'Recovery by intervention'], 'flexmissing': ['Native IPW', 'Native M-estimation'], 'mice': ['Multiple imputation'], 'missforest': ['Iterative random forest imputation'], 'em': ['Multivariate normal EM']}

    def table(self):
        return pd.DataFrame([{'Adapter': a, 'method': m} for a, ms in self.ESTIMATORS.items() for m in ms])

class MethodCoverage:

    def __init__(self, results, registry=None):
        self.results = results
        self.registry = registry or MethodRegistry()

    def build(self):
        d = self.results.raw
        if d.empty:
            return d.copy()
        rows = []
        for (case, adapter), g in d.groupby(['Case_ID', 'Adapter']):
            for method in self.registry.ESTIMATORS.get(adapter, []):
                m = g.loc[g.method.eq(method) & g.task.eq('Estimation')]
                if len(m) > 1:
                    raise ValueError(f'Duplicate estimate {case}/{adapter}/{method}')
                if len(m):
                    rows.append(m.iloc[0].to_dict())
                    continue
                status = next((x for x in ['UNAVAILABLE', 'TIMEOUT', 'UNSUPPORTED', 'ERROR'] if x in set(g.status)), 'METHOD_NOT_RETURNED')
                r = g.iloc[0].to_dict()
                r.update(method=method, task='Estimation', status=status, estimate=np.nan, Valid_estimate=False, Error_pp=np.nan, Absolute_error_pp=np.nan, Squared_error_pp=np.nan)
                rows.append(r)
        return pd.DataFrame(rows)

class EstimationMetrics:
    KEYS = ['Scenario', 'Class', 'N', 'Requested_missingness', 'Selection_strength', 'Information_regime', 'Adapter', 'software', 'method']

    def __init__(self, data):
        self.data = data

    def summarize(self):
        rows = []
        if self.data.empty:
            return pd.DataFrame()
        for key, g in self.data.groupby(self.KEYS, dropna=False):
            v = g.loc[g.Valid_estimate]
            e = v.Error_pp.to_numpy(float)
            b = 100 * (v.Naive - v.Truth).to_numpy(float)
            n = len(g)
            k = len(v)
            lo, hi = MonteCarloStatistics.wilson(k, n)
            bias = e.mean() if k else np.nan
            mse = np.mean(e ** 2) if k else np.nan
            base = np.sqrt(np.mean(b ** 2)) if k else np.nan
            se, _, _ = MonteCarloStatistics.mean_interval(e)
            rows.append({**dict(zip(self.KEYS, key)), 'Dispatched': n, 'Successful': k, 'Success_rate': k / n, 'Success_lower': lo, 'Success_upper': hi, 'Bias_pp': bias, 'MAE_pp': np.abs(e).mean() if k else np.nan, 'MSE_pp2': mse, 'RMSE_pp': np.sqrt(mse), 'Error_variance': e.var() if k else np.nan, 'Bias_MCSE': se, 'RMSE_reduction_pct': 100 * (1 - np.sqrt(mse) / base) if base > 0 else np.nan})
        return pd.DataFrame(rows)

class PairedEstimatorComparison:
    KEYS = EstimationMetrics.KEYS[:6]

    def __init__(self, data):
        self.data = data

    def compare(self, a, b):
        rows = []
        for key, g in self.data.groupby(self.KEYS, dropna=False):

            def pick(m):
                return g.loc[g.Adapter.eq(m[0]) & g.method.eq(m[1]) & g.Valid_estimate, ['Case_ID', 'Error_pp']]
            x, y = (pick(a), pick(b))
            p = x.merge(y, on='Case_ID', suffixes=('_a', '_b'), validate='one_to_one')
            if p.empty:
                continue
            delta = p.Error_pp_a.abs() - p.Error_pp_b.abs()
            se, lo, hi = MonteCarloStatistics.mean_interval(delta)
            rows.append({**dict(zip(self.KEYS, key)), 'A': str(a), 'B': str(b), 'Matched': len(p), 'Union_successful': len(set(x.Case_ID) | set(y.Case_ID)), 'Delta_MAE': delta.mean(), 'MCSE': se, 'Lower': lo, 'Upper': hi, 'RMSE_A': np.sqrt(np.mean(p.Error_pp_a ** 2)), 'RMSE_B': np.sqrt(np.mean(p.Error_pp_b ** 2))})
        return pd.DataFrame(rows)

class GraphicalPerformance:

    def __init__(self, results):
        self.results = results

    def decisions(self):
        d = self.results.identification()
        if d.empty:
            return d
        graphs = {s.id: digest(s.graph) for s in self.results.engine.registry}
        d['Graph_key'] = d.Scenario.map(graphs)

        def assess(r):
            expected = r[{'P(V)': 'Expected_target_law_ID', 'P(V,R)': 'Expected_full_law_ID'}.get(r.scope, 'Expected_marginal_ID')]
            if expected == 'UNKNOWN':
                return 'REFERENCE_UNAVAILABLE'
            if r.status not in {'IDENTIFIED', 'NON_IDENTIFIED'}:
                return r.status
            return 'CORRECT' if r.status == expected else 'DISAGREEMENT'
        d['Assessment'] = d.apply(assess, axis=1)
        return d.drop_duplicates(['Graph_key', 'scope', 'Adapter', 'method', 'status', 'Assessment'])

    def summarize(self):
        d = self.decisions()
        return d.groupby(['software', 'method', 'scope', 'Assessment']).size().rename('Count').reset_index() if not d.empty else d

class IntervalPerformance:

    def __init__(self, results):
        self.results = results

    def summarize(self):
        d = self.results.raw
        if d.empty:
            return d
        d = d.loc[d.status.isin(['ESTIMATED', 'BOUNDED']) & d.lower.notna() & d.upper.notna() & d.lower.le(d.upper)].copy()
        d['Contains_truth'] = d.lower.le(d.Truth) & d.upper.ge(d.Truth)
        d['Width_pp'] = 100 * (d.upper - d.lower)
        return d.groupby(['Scenario', 'N', 'Requested_missingness', 'Selection_strength', 'Adapter', 'method', 'interval_type']).agg(Count=('Case_ID', 'size'), Sample_truth_containment=('Contains_truth', 'mean'), Mean_width_pp=('Width_pp', 'mean')).reset_index()

class DiagnosticPerformance:

    def __init__(self, results, alpha=0.05):
        self.results, self.alpha = (results, alpha)

    def summarize(self):
        d = self.results.diagnostics()
        rows = []
        if d.empty:
            return d
        d = d.loc[d.Adapter.str.startswith('diagnostic_') & d.Null_holds.notna()]
        keys = ['Scenario', 'scope', 'N', 'Requested_missingness', 'Selection_strength', 'Null_holds']
        for key, g in d.groupby(keys):
            p = g.loc[g.status.eq('TESTED'), 'p_value'].dropna()
            k = int(p.lt(self.alpha).sum())
            n = len(p)
            lo, hi = MonteCarloStatistics.wilson(k, n)
            rows.append({**dict(zip(keys, key)), 'Attempted': len(g), 'Successful': n, 'Rejection_rate': k / n if n else np.nan, 'Lower': lo, 'Upper': hi})
        return pd.DataFrame(rows)

class ComputationalPerformance:

    def __init__(self, results):
        self.results = results

    def summarize(self):
        d = self.results.raw
        if d.empty:
            return d
        return d.drop_duplicates(['Case_ID', 'Adapter']).groupby(['Adapter', 'Scenario', 'N', 'Requested_missingness', 'Selection_strength']).Dispatch_seconds.agg(['count', 'mean', 'median', 'max']).reset_index()

class StatisticalEvaluator:

    def __init__(self, results):
        self.results = results

    def evaluate(self):
        coverage = MethodCoverage(self.results).build()
        return {'method_coverage': coverage, 'estimation_performance': EstimationMetrics(coverage).summarize(), 'graphical_decisions': GraphicalPerformance(self.results).decisions(), 'graphical_performance': GraphicalPerformance(self.results).summarize(), 'interval_performance': IntervalPerformance(self.results).summarize(), 'diagnostics': DiagnosticPerformance(self.results).summarize(), 'runtime': ComputationalPerformance(self.results).summarize(), 'software_coverage': SoftwareCoverage(self.results).table()}
