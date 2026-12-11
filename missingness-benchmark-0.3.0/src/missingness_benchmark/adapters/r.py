import json
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
from .base import SoftwareAdapter

class RExecutor:

    def __init__(self, timeout=600):
        self.rscript = shutil.which('Rscript')
        self.timeout = timeout
        self.cache = {}

    def available(self, p):
        if not self.rscript:
            return False
        if p not in self.cache:
            r = subprocess.run([self.rscript, '--vanilla', '-e', f'cat(requireNamespace("{p}",quietly=TRUE))'], capture_output=True, text=True, timeout=60)
            self.cache[p] = r.returncode == 0 and r.stdout.strip() == 'TRUE'
        return self.cache[p]

    def run(self, script, request, data=None):
        if not self.rscript:
            raise ImportError('Rscript unavailable')
        if not self.available('jsonlite'):
            raise ImportError('jsonlite unavailable')
        with TemporaryDirectory() as tmp:
            p = Path(tmp)
            req = dict(request)
            if data is not None:
                data.to_csv(p / 'data.csv', index=False, na_rep='NA')
                req['data_path'] = str(p / 'data.csv')
            (p / 'request.json').write_text(json.dumps(req))
            r = subprocess.run([self.rscript, '--vanilla', str(Path(__file__).with_name(script)), str(p / 'request.json'), str(p / 'result.json')], capture_output=True, text=True, timeout=self.timeout)
            if r.returncode or not (p / 'result.json').exists():
                raise RuntimeError(r.stderr or r.stdout or 'No R output')
            return json.loads((p / 'result.json').read_text())

class RImputationAdapter(SoftwareAdapter):
    package = ''
    method = ''
    assumption = ''

    def __init__(self, config, executor):
        super().__init__(config)
        self.executor = executor

    def run(self, i):

        def result(status, **kw):
            return [self.result(self.method, 'Estimation', i.query.label, status, **kw)]
        if not self.executor.available(self.package):
            return result('UNAVAILABLE')
        if len(i.query.variables) != 1 or i.query.given:
            return result('UNSUPPORTED')
        if i.data[i.target].notna().all():
            return result('NOT_APPLICABLE', message='Target fully observed')
        cols = [c for c in i.data if c == i.target or i.data[c].nunique(dropna=True) > 1]
        if len(cols) < 2:
            return result('NOT_APPLICABLE', message='No auxiliary predictor')
        r = self.executor.run('imputation.R', {'method': self.package, 'target': i.target, 'value': i.query.values[0], 'seed': int(i.seed % (2 ** 31 - 1)), 'alpha': self.config.alpha}, i.data[cols])
        number = lambda k: float(r[k]) if r.get(k) is not None else np.nan
        return result(r['status'], estimate=number('estimate'), lower=number('lower'), upper=number('upper'), interval_type='Confidence interval' if r.get('lower') is not None else '', assumptions=self.assumption, message=r.get('message', ''), diagnostics={'columns': cols, 'excluded': sorted(set(i.data) - set(cols))})

class MICEAdapter(RImputationAdapter):
    name = 'MICE'
    package = 'mice'
    method = 'Multiple imputation'
    assumption = 'MAR-oriented FCS'

class MissForestAdapter(RImputationAdapter):
    name = 'MissForest'
    package = 'missForest'
    method = 'Iterative random forest imputation'
    assumption = 'Predictive hard-class imputation'

class EMAdapter(RImputationAdapter):
    name = 'Normal-model EM'
    package = 'norm'
    method = 'Multivariate normal EM'
    assumption = 'Ignorable multivariate normal working model'

class FlexMissingAdapter(SoftwareAdapter):
    name = 'FlexMissing'

    def __init__(self, config, executor):
        super().__init__(config)
        self.executor = executor

    def run(self, i):
        g = i.compiled
        scope = i.query.label
        if not self.executor.available('flexMissing'):
            return [self.result('Native FlexMissing', 'Execution', scope, 'UNAVAILABLE')]
        if g.latent:
            return [self.result('Target-law identification', 'Identification', 'P(V)', 'UNSUPPORTED', message='Latent graph unsupported by tested interface')]
        names = {v: f'W{j}' for j, v in enumerate(g.fully_observed, 1)}
        d = pd.DataFrame(index=i.data.index)
        for v, k in names.items():
            d[k] = i.data[v]
        for j, v in enumerate(g.partial, 1):
            names[v] = f'X{j}'
            names[f'R_{v}'] = f'R{j}'
            d[f'X{j}'] = i.data[v]
            d[f'R{j}'] = i.data[v].notna().astype(int)
        cfg = {'observed': [names[v] for v in g.fully_observed], 'partial': [names[v] for v in g.partial], 'indicators': [names[v] for v in g.indicators], 'edges': [[names[a], names[b]] for a, b in g.dag.edges], 'target': names[i.target], 'indicator': names.get(f'R_{i.target}'), 'value': i.query.values[0]}
        r = self.executor.run('flexmissing.R', cfg, d)
        v = r.get('target_law_id')
        out = [self.result('Target-law identification', 'Identification', 'P(V)', 'IDENTIFIED' if v else 'UNRESOLVED', identified=True if v else None, diagnostics={'native_verdict': v})]
        for label, k in [('Native IPW', 'ipw'), ('Native M-estimation', 'm_estimate')]:
            x = r.get(k)
            if len(i.query.variables) != 1 or i.query.given:
                out.append(self.result(label, 'Estimation', scope, 'UNSUPPORTED', message='Marginal targets only'))
                continue
            out.append(self.result(label, 'Estimation', scope, 'ESTIMATED' if x is not None else r.get(k + '_status', 'UNRESOLVED'), estimate=float(x) if x is not None else np.nan, message=r.get(k + '_error', '')))
        return out

class DoSearchAdapter(SoftwareAdapter):
    name = 'do-search'

    def __init__(self, config, executor):
        super().__init__(config)
        self.executor = executor
        self.cache = {}

    def run(self, i):
        g = i.compiled
        if not self.executor.available('dosearch'):
            return [self.result('Native search', 'Execution', i.query.label, 'UNAVAILABLE')]
        names = {v: f'x{j}' for j, v in enumerate(g.substantive, 1)}
        names.update({v: f'r{j}' for j, v in enumerate(g.indicators, 1)})
        names.update({v: f'u{j}' for j, v in enumerate(g.latent, 1)})
        observed = [names[v] for v in g.fully_observed] + [names[v] + '*' for v in g.partial] + [names[v] for v in g.indicators]
        out = []
        for method, scope, target in [('Target search', i.query.label, i.query.variables), ('Target-law search', 'P(V)', g.substantive)]:
            query = ','.join((names[v] for v in target))
            if method == 'Target search' and i.query.given:
                query += '|' + ','.join((names[v] for v in i.query.given))
            req = {'vertices': list(names.values()), 'edges': [[names[a], names[b]] for a, b in g.dag.edges], 'data': 'p(' + ','.join(observed) + ')', 'query': 'p(' + query + ')', 'missing_data': ', '.join((names['R_' + v] + ' : ' + names[v] for v in g.partial)), 'seconds': self.config.identification_timeout}

            def run(req=req, method=method, scope=scope):
                key = (i.graph, req['query'])
                if key not in self.cache:
                    self.cache[key] = self.executor.run('dosearch.R', req)
                r = self.cache[key]
                return self.result(method, 'Identification', scope, 'IDENTIFIED' if r['identifiable'] else 'UNRESOLVED', identified=True if r['identifiable'] else None, formula=r.get('formula', ''), diagnostics={'mapping': names})
            out.append(self.timed(method, 'Identification', scope, run))
        out.append(self.result('Expression evaluation', 'Estimation', i.query.label, 'UNSUPPORTED', message='Numerical evaluator not implemented'))
        return out

class MIDOCAdapter(SoftwareAdapter):
    name = 'MIDOC'

    def __init__(self, config, executor):
        super().__init__(config)
        self.executor = executor

    def run(self, i):
        if not self.executor.available('midoc'):
            return [self.result('MIDOC', 'Execution', i.query.label, 'UNAVAILABLE')]
        g = i.compiled
        if i.target not in g.partial or i.query.given or len(i.query.variables) != 1:
            return [self.result('CRA and MI', 'Diagnostics', i.query.label, 'NOT_APPLICABLE')]
        names = {v: f'v{j}' for j, v in enumerate(g.order, 1)}
        lines = [names[v] + (' [latent]' if v in g.latent else '') for v in g.order] + [f'{names[a]} -> {names[b]}' for a, b in g.dag.edges]
        req = {'graph': '\n'.join(lines), 'target': names[i.target], 'indicator': names[f'R_{i.target}'], 'predictors': ' '.join((names[v] for v in g.fully_observed))}
        raw = self.executor.run('midoc.R', req)
        return [self.result(k, 'Diagnostics', i.query.label, v['status'], message=v['text']) for k, v in raw.items()] + [self.result('doMImice', 'Estimation', i.query.label, 'UNSUPPORTED', message='Native workflow not validated')]
