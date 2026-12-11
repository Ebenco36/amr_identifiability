import numpy as np
import pandas as pd
from .base import SoftwareAdapter
from ..simulation import QueryEvaluator

class BaselineAdapter(SoftwareAdapter):
    name = 'Conventional estimators'

    def run(self, i):
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import StratifiedKFold
        d = i.data
        t = i.target
        scope = i.query.label
        out = []

        def estimate(m, v, a=''):
            return self.result(m, 'Estimation', scope, 'ESTIMATED', estimate=float(v), assumptions=a)
        out.extend([estimate('Available-case', QueryEvaluator.naive(d, i.query)), estimate('Complete-case', QueryEvaluator.naive(d.dropna(), i.query))])
        predictors = [c for c in d if c != t and d[c].notna().all() and (d[c].nunique() > 1)]
        y = d[t].to_numpy(dtype=float, copy=True)
        obs = np.isfinite(y)
        y[obs] = y[obs] == i.query.values[0]
        for method in ('Standardization', 'IPW', 'AIPW'):
            if not predictors or obs.all() or len(i.query.variables) != 1 or i.query.given:
                out.append(self.result(method, 'Estimation', scope, 'NOT_APPLICABLE'))
                continue
            X = pd.get_dummies(d[predictors], columns=predictors, dtype=float).to_numpy()

            def run(method=method):

                def fit(train, test):
                    rec = train[obs[train]]
                    om = LogisticRegression(max_iter=1000).fit(X[rec], y[rec])
                    pm = LogisticRegression(max_iter=1000).fit(X[train], obs[train].astype(int))
                    return (om.predict_proba(X[test])[:, 1], np.clip(pm.predict_proba(X[test])[:, 1], 0.01, 0.99))
                idx = np.arange(len(y))
                if method == 'AIPW':
                    mu = np.empty(len(y))
                    p = np.empty(len(y))
                    strata = np.where(obs, np.nan_to_num(y), 2)
                    for tr, te in StratifiedKFold(3, shuffle=True, random_state=i.seed).split(X, strata):
                        mu[te], p[te] = fit(tr, te)
                    correction = np.zeros(len(y))
                    correction[obs] = (y[obs] - mu[obs]) / p[obs]
                    v = (mu + correction).mean()
                else:
                    mu, p = fit(idx, idx)
                    v = mu.mean() if method == 'Standardization' else np.average(y[obs], weights=1 / p[obs])
                return estimate(method, v, 'Conditional MAR; logistic working models')
            out.append(self.timed(method, 'Estimation', scope, run))
        return out

class MGraphAdapter(SoftwareAdapter):
    name = 'mGraph Explorer'

    def __init__(self, config):
        super().__init__(config)
        self.cache = {}

    def run(self, i):
        from amr_identifiability.model import MissingDataModel
        from amr_identifiability.engine import recover, full_law
        g = i.mgraph
        scope = i.query.label
        out = []
        for method, sc, target, given in [('Target identification', scope, i.query.variables, i.query.given), ('Target-law identification', 'P(V)', i.compiled.substantive, ())]:

            def assess(method=method, sc=sc, target=target, given=given):
                key = (i.graph, tuple(target), tuple(given))
                if key not in self.cache:
                    self.cache[key] = recover(g, list(target), given, time_limit=self.config.identification_timeout)
                r = self.cache[key]
                v = r.get('recoverable')
                return self.result(method, 'Identification', sc, 'IDENTIFIED' if v is True else 'NON_IDENTIFIED' if v is False else 'TIMEOUT' if r.get('timedOut') else 'UNRESOLVED', identified=v, formula=r.get('text') or '', message=r.get('reason') or '')
            out.append(self.timed(method, 'Identification', sc, assess))

        def full():
            r = full_law(g)
            v = r.get('identified')
            return self.result('Full-law identification', 'Identification', 'P(V,R)', 'IDENTIFIED' if v is True else 'NON_IDENTIFIED' if v is False else 'UNRESOLVED', identified=v, message=r.get('text', ''))
        out.append(self.timed('Full-law identification', 'Identification', 'P(V,R)', full))
        if len(i.query.variables) != 1 or i.query.given:
            return out
        try:
            model = MissingDataModel(i.graph_data(), g, target=i.target)
            ident = model.identify(oracle=False, time_limit=self.config.identification_timeout)
            for choice in model.plan():

                def est(choice=choice):
                    if not choice.applies:
                        return self.result(choice.method, 'Estimation', scope, 'NOT_APPLICABLE', message=choice.reason)
                    if choice.method == 'shadow' and ident.generic:
                        if not shadow_rank(i.data, i.target, ident.generic['shadow'], ident.generic.get('within', [])):
                            return self.result(choice.method, 'Estimation', scope, 'UNRESOLVED', message='Full-column-rank condition fails; native solver not invoked', assumptions=choice.assumption)
                    e = model.estimate(method=choice.method, bootstrap=self.config.bootstrap, seed=i.seed, level=1 - self.config.alpha)
                    lo, hi = e.intervals.get(i.query.values[0], (np.nan, np.nan))
                    return self.result(choice.method, 'Estimation', scope, 'ESTIMATED', estimate=e.distribution[i.query.values[0]], lower=lo, upper=hi, interval_type='Confidence interval' if np.isfinite(lo) else '', assumptions=choice.assumption, message=e.note or '')
                out.append(self.timed(choice.method, 'Estimation', scope, est))

            def bound():
                b = model.bound(value=i.query.values[0])
                return self.result('Worst-case bounds', 'Partial identification', scope, 'BOUNDED', lower=b.lower, upper=b.upper, interval_type='Identification interval')
            out.append(self.timed('Worst-case bounds', 'Partial identification', scope, bound))
        except Exception as e:
            out.append(self.result('Native estimation', 'Estimation', scope, 'ERROR', message=str(e)))
        return out

def shadow_rank(data, target, shadow, within=()):
    groups = data.groupby(list(within), dropna=False) if within else [(None, data)]
    for _, d in groups:
        q = d.dropna(subset=[target]).groupby(list(shadow) + [target]).size().unstack(target, fill_value=0).reindex(columns=[0, 1], fill_value=0).to_numpy(float)
        if not q.size or np.any(q.sum(axis=0) == 0) or np.linalg.matrix_rank(q / q.sum(axis=0)) < 2:
            return False
    return True

class MohanPearlAdapter(SoftwareAdapter):
    name = 'mGraph Explorer'

    def run(self, i):
        if len(i.query.variables) != 1 or i.query.given:
            return [self.result('Recovery routes', 'Estimation', i.query.label, 'UNSUPPORTED', message='Marginal targets only')]
        from amr_identifiability.model import MissingDataModel
        from amr_identifiability.engine import layers
        from amr_identifiability.estimand import evaluate
        from amr_identifiability.prevalence import Coded, expression_columns, _domains
        model = MissingDataModel(i.graph_data(), i.mgraph, target=i.target)
        routes = layers(i.mgraph, target=i.target, time_limit=self.config.identification_timeout)
        out = []
        for key, label in [('sequential', 'Theorem 1 — Sequential factorization'), ('rfactorisation', 'Theorem 2 — R-factorization'), ('intervention', 'Recovery by intervention')]:

            def run(key=key, label=label):
                expr = routes.get(key, {}).get('expr')
                if expr is None:
                    return self.result(label, 'Estimation', i.query.label, 'UNRESOLVED')
                cols = expression_columns(expr)
                coded = Coded.from_frame(model.frame(), sorted(cols), model.weights)
                idx = list(model.levels[i.target]).index(i.query.values[0])
                value = evaluate(expr, coded.table(), {i.target: idx}, domains=_domains(cols, coded))
                return self.result(label, 'Estimation', i.query.label, 'ESTIMATED', estimate=float(value))
            out.append(self.timed(label, 'Estimation', i.query.label, run))
        return out

class AnankeAdapter(SoftwareAdapter):
    name = 'Ananke'

    def run(self, i):
        from ananke.graphs.missing_admg import MissingADMG
        from ananke.identification.missing_id import MissingFullID
        g = i.compiled
        names = {v: f'V_{j}' for j, v in enumerate(g.fully_observed, 1)}
        for j, v in enumerate(g.partial, 1):
            names.update({v: f'X_{j}', f'R_{v}': f'R_{j}'})
        di = [(names[a], names[b]) for a, b in g.dag.edges if a in names and b in names]
        bi = []
        for u in g.latent:
            a, b = list(g.dag.successors(u))
            bi.append((names[a], names[b]))
        native = MissingADMG(vertices=list(names.values()) + [f'Xp_{j}' for j in range(1, len(g.partial) + 1)], di_edges=di, bi_edges=bi)
        v = bool(MissingFullID(native).id())
        return [self.result('MissingFullID', 'Identification', 'P(V,R)', 'IDENTIFIED' if v else 'NON_IDENTIFIED', identified=v), self.result('Full-law implication', 'Identification', i.query.label, 'IDENTIFIED' if v else 'UNRESOLVED', identified=True if v else None, native=False)]

class MGraphDiagnosticAdapter(SoftwareAdapter):
    name = 'mGraph Explorer'

    def __init__(self, config, family='verma'):
        super().__init__(config)
        self.family = family

    def run(self, i):
        from amr_identifiability.model import MissingDataModel
        m = MissingDataModel(i.graph_data(), i.mgraph, target=i.target)
        if self.family == 'self_masking':
            r = m.test_self_masking_edge('X', 'Z', alpha=self.config.alpha, permutations=999, seed=i.seed)
            p = r.get('p')
            return [self.result('Self-masking detection', 'Diagnostics', r.get('statement', i.query.label), 'TESTED' if p is not None else 'UNRESOLVED', p_value=p if p is not None else np.nan, diagnostics=r)]
        if self.family != 'verma':
            return [self.result(self.family, 'Diagnostics', i.query.label, 'UNSUPPORTED', message='Fixed CI endpoint not specified')]
        return [self.result('Verma constraint', 'Diagnostics', t.statement, 'TESTED' if t.p is not None else 'UNRESOLVED', p_value=t.p if t.p is not None else np.nan, p_adjusted=t.p_holm if t.p_holm is not None else np.nan) for t in m.test(alpha=self.config.alpha, permutations=0, seed=i.seed, verma=True) if 'do(' in t.statement] or [self.result('Verma constraint', 'Diagnostics', i.query.label, 'UNRESOLVED')]
