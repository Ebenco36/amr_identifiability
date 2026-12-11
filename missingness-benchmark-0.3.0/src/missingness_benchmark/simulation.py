from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.optimize import brentq
from .graphs import GraphCompiler

class MissingnessCalibrator:

    @staticmethod
    def calibrate(score, rate):
        score = np.asarray(score, float)
        if not len(score) or not np.isfinite(score).all() or (not 0 < rate < 1):
            raise ValueError('Invalid calibration')
        a = brentq(lambda a: expit(a + score).mean() - rate, -100 - score.max(), 100 - score.min())
        return (a, expit(a + score))

class QueryEvaluator:

    @staticmethod
    def evaluate(data, query, complete_cases=False):
        d = data[list(query.variables + query.given)]
        if complete_cases:
            d = d.dropna()
        if d.isna().any().any():
            raise ValueError('Incomplete query')
        for c, v in zip(query.given, query.given_values):
            d = d.loc[d[c].eq(v)]
        if d.empty:
            return np.nan
        return float(np.logical_and.reduce([d[c].eq(v).to_numpy() for c, v in zip(query.variables, query.values)]).mean())

    @classmethod
    def truth(cls, data, query):
        return cls.evaluate(data, query)

    @classmethod
    def naive(cls, data, query):
        return cls.evaluate(data, query, True)

class PopulationGenerator:

    def __init__(self, dataset):
        self.dataset = dataset

    def generate(self, s, spec, g):
        n = spec.sample_size
        if s.mapping:
            clinical = self.dataset.sample(n, spec.population_seed)
            return (pd.DataFrame({v: clinical[c] for v, c in s.mapping.items()}), pd.DataFrame(index=range(n)), clinical)
        rng = np.random.default_rng(spec.derive_seed('synthetic', s.id, n, spec.replication))
        state = {}
        for v in g.order:
            if v in g.indicators:
                continue
            score = sum((1.5 * state[p] for p in g.parents(v)), np.zeros(n))
            base = self.dataset.prevalence if v == s.target else 0.4
            p = expit(logit(base) + score)
            if v == 'Z' and s.generator.startswith('shadow'):
                p = {'shadow_weak': 0.45 + 0.1 * state['Y'], 'shadow_rank_deficient': np.full(n, 0.5)}.get(s.generator, 0.15 + 0.7 * state['Y'])
            state[v] = rng.binomial(1, p)
        return (pd.DataFrame({v: state[v] for v in g.substantive}), pd.DataFrame({v: state[v] for v in g.latent}, index=range(n)), None)

@dataclass
class SimulatedDataset:
    spec: object
    scenario: object
    complete: pd.DataFrame
    observed: pd.DataFrame
    indicators: pd.DataFrame
    latent: pd.DataFrame
    probabilities: pd.DataFrame
    clinical_complete: pd.DataFrame | None
    clinical_observed: pd.DataFrame | None
    calibration: pd.DataFrame

    @property
    def case_id(self):
        return self.spec.case_id

    @property
    def n(self):
        return len(self.observed)

    @property
    def truth(self):
        return QueryEvaluator.truth(self.complete, self.scenario.query)

    @property
    def naive(self):
        return QueryEvaluator.naive(self.observed, self.scenario.query)

    @property
    def target_missingness(self):
        return float(self.observed[self.scenario.target].isna().mean())

    def estimator_input(self, include_auxiliary=False):
        d = self.observed.copy(deep=True)
        if include_auxiliary and self.clinical_observed is not None:
            d = pd.concat([d, self.clinical_observed.drop(columns=list(self.scenario.mapping.values())).add_prefix('aux__')], axis=1)
        return d

    def summary(self):
        return {'Case_ID': self.case_id, 'Scenario': self.scenario.id, 'Class': self.scenario.category, 'Name': self.scenario.name, 'N': self.n, 'Truth': self.truth, 'Naive': self.naive, 'Requested_missingness': self.spec.missingness_rate, 'Target_missingness': self.target_missingness, 'Selection_strength': self.spec.selection_strength, 'Replication': self.spec.replication, 'Misspecified': self.scenario.misspecified, 'Deterministic_control': self.scenario.id == 'G27', 'Test_family': self.scenario.test_family, 'Null_holds': self.scenario.test_null}

class MissingnessGenerator:

    def __init__(self, dataset, registry):
        self.dataset, self.registry = (dataset, registry)
        self.population = PopulationGenerator(dataset)

    def generate(self, spec):
        s = self.registry.get(spec.scenario_id)
        g = GraphCompiler.compile(s.true_graph or s.graph)
        complete, latent, clinical = self.population.generate(s, spec, g)
        n = spec.sample_size
        state = {**{c: complete[c].to_numpy() for c in complete}, **{c: latent[c].to_numpy() for c in latent}}
        masks = {}
        probs = {}
        audit = []
        rng = np.random.default_rng(spec.mechanism_seed)
        for r in g.order:
            if r not in g.indicators:
                continue
            rate = spec.missingness_rate if r[2:] == s.target else spec.auxiliary_rate
            score = sum((spec.selection_strength * state[p] for p in g.parents(r)), np.zeros(n))
            a, p = MissingnessCalibrator.calibrate(score, rate)
            mask = (rng.random(n) < p).astype(int)
            state[r] = masks[r] = mask
            probs[r] = p
            audit.append({'Indicator': r, 'Requested': rate, 'Expected': p.mean(), 'Realized': mask.mean(), 'Intercept': a})
        indicators = pd.DataFrame(masks, index=complete.index)
        probabilities = pd.DataFrame(probs, index=complete.index)
        if s.id == 'G27':
            if n % 2:
                raise ValueError('G27 requires even n')

            def dup(d):
                return pd.concat([d.iloc[:n // 2]] * 2, ignore_index=True)
            complete, latent, indicators, probabilities = map(dup, (complete, latent, indicators, probabilities))
            complete['Z'] = np.repeat([0, 1], n // 2)
            for row in audit:
                r = row['Indicator']
                row.update(Expected=probabilities[r].mean(), Realized=indicators[r].mean())
        observed = complete.copy()
        clinical_observed = clinical.copy() if clinical is not None else None
        for v in g.partial:
            mask = indicators[f'R_{v}'].astype(bool)
            observed[v] = observed[v].astype(float).mask(mask)
            if clinical_observed is not None:
                clinical_observed[s.mapping[v]] = clinical_observed[s.mapping[v]].astype(float).mask(mask)
        case = SimulatedDataset(spec, s, complete, observed, indicators, latent, probabilities, clinical, clinical_observed, pd.DataFrame(audit))
        self.validate(case)
        return case

    @staticmethod
    def validate(case):
        if case.complete.isna().any().any() or not case.complete.columns.equals(case.observed.columns):
            raise ValueError('Invalid complete data')
        for v in case.complete:
            mask = case.observed[v].isna()
            expected = case.indicators.get(f'R_{v}', pd.Series(0, index=mask.index)).astype(bool)
            if not mask.equals(expected):
                raise ValueError('Mask mismatch')
            if not np.array_equal(case.complete.loc[~mask, v], case.observed.loc[~mask, v]):
                raise ValueError('Recorded values changed')
        if case.clinical_complete is not None and (not case.clinical_complete.columns.equals(case.clinical_observed.columns)):
            raise ValueError('Clinical columns lost')
