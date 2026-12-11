from pathlib import Path
from tempfile import TemporaryDirectory
import pandas as pd
import matplotlib.pyplot as plt
from .metrics import StatisticalEvaluator
from .engine import BenchmarkSerializer

class GraphViewer:

    def __init__(self, registry, output_dir='graphs'):
        self.registry = registry
        self.output_dir = Path(output_dir)

    def export(self, scenario_id, generating=False, caption=False):
        from amr_identifiability.viz import Explorer
        s = self.registry.get(scenario_id)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        p = self.output_dir / f"{s.id}_{('generating' if generating else 'analysis')}.svg"
        Explorer(s.generating_graph if generating else s.analysis_graph).save(str(p), caption=caption)
        return p

    def show(self, scenario_id, generating=False, save=False, caption=False):
        from IPython.display import SVG, display
        if save:
            p = self.export(scenario_id, generating, caption)
            display(SVG(filename=str(p)))
            return p
        with TemporaryDirectory() as tmp:
            v = GraphViewer(self.registry, tmp)
            p = v.export(scenario_id, generating, caption)
            display(SVG(filename=str(p)))

    def compare(self, scenario_id, **kw):
        self.show(scenario_id, **kw)
        self.show(scenario_id, generating=True, **kw)

    def export_all(self):
        return [self.export(s.id, generating=g) for s in self.registry for g in ([False, True] if s.true_graph else [False])]

class BenchmarkExporter:

    def __init__(self, results, directory):
        self.results = results
        self.directory = Path(directory)

    def export(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        tables = {'all_results': self.results.raw, 'cases': self.results.cases, **StatisticalEvaluator(self.results).evaluate()}
        for name, table in tables.items():
            table.to_csv(self.directory / f'{name}.csv', index=False)
        (self.directory / 'manifest.json').write_text(BenchmarkSerializer.dumps(self.results.engine.manifest))
        return self.directory

class StatisticalPerformanceReport:

    def __init__(self, performance, output_dir='figures'):
        self.performance = performance
        self.output_dir = Path(output_dir)

    def error_curve(self, scenario_id, n=5000, strength=2.0, metric='RMSE_pp', save=True):
        d = self.performance
        d = d.loc[d.Scenario.eq(scenario_id) & d.N.eq(n) & d.Selection_strength.eq(strength) & d[metric].notna()]
        if d.empty:
            return None
        fig, ax = plt.subplots(figsize=(10, 6))
        for (a, m), g in d.groupby(['software', 'method']):
            g = g.sort_values('Requested_missingness')
            ax.plot(100 * g.Requested_missingness, g[metric], marker='o', label=f'{a} / {m}')
        ax.set(xlabel='Requested missingness (%)', ylabel=metric, title=scenario_id)
        ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left')
        fig.tight_layout()
        if save:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            fig.savefig(self.output_dir / f'{scenario_id}_{metric}_{n}_{strength}.svg', bbox_inches='tight')
        return fig
