"""Graph bank. Advanced reference verdicts intentionally remain unscored."""
from dataclasses import dataclass, asdict
import re
import networkx as nx
import pandas as pd

@dataclass(frozen=True)
class ScientificQuery:
    variables: tuple = ('Y',)
    values: tuple = (1,)
    given: tuple = ()
    given_values: tuple = ()

    @property
    def label(self):
        return 'P(' + ','.join(self.variables) + ('|' + ','.join(self.given) if self.given else '') + ')'

@dataclass(frozen=True)
class IdentificationReference:
    marginal: str = 'UNKNOWN'
    target_law: str = 'UNKNOWN'
    full_law: str = 'UNKNOWN'
    justification: str = 'Independent verification required'

@dataclass(frozen=True)
class GraphScenario:
    id: str
    name: str
    category: str
    graph: str
    generator: str
    query: ScientificQuery = ScientificQuery()
    reference: IdentificationReference = IdentificationReference()
    true_graph: str | None = None
    variable_map: tuple = ()
    test_family: str | None = None
    test_null: bool | None = None
    violated_assumptions: tuple = ()

    @property
    def target(self):
        return self.query.variables[0]

    @property
    def mapping(self):
        return dict(self.variable_map)

    @property
    def data_source(self):
        return 'empirical' if self.variable_map else 'synthetic'

    @property
    def misspecified(self):
        return bool(self.true_graph or self.violated_assumptions)

    @property
    def analysis_graph(self):
        from amr_identifiability.adapters import as_mgraph
        return as_mgraph(self.graph)

    @property
    def generating_graph(self):
        from amr_identifiability.adapters import as_mgraph
        return as_mgraph(self.true_graph or self.graph)

class GraphCompiler:
    """Strict parser for the restricted DAGitty syntax in this registry only."""

    @staticmethod
    def compile(source):
        g = nx.DiGraph()
        latent = []
        body = re.fullmatch('\\s*dag\\s*\\{(.*)\\}\\s*', source, re.S)
        if not body:
            raise ValueError('Expected dag {...}')
        for statement in body[1].split(';'):
            s = statement.strip()
            if not s:
                continue
            match = re.fullmatch('(\\w+)\\s*(<->|->)\\s*(\\w+)', s)
            if match:
                a, op, b = match.groups()
                if op == '->':
                    g.add_edge(a, b)
                else:
                    u = f'__latent_{len(latent)}'
                    latent.append(u)
                    g.add_edges_from([(u, a), (u, b)])
            elif re.fullmatch('\\w+', s):
                g.add_node(s)
            else:
                raise ValueError(f'Unsupported statement: {s}')
        indicators = sorted((v for v in g if v.startswith('R_')))
        partial = [r[2:] for r in indicators]
        g.add_nodes_from(partial)
        if not nx.is_directed_acyclic_graph(g):
            raise ValueError('Cycle')
        substantive = sorted(set(g) - set(latent) - set(indicators))
        if any((a in indicators and b in substantive for a, b in g.edges)):
            raise ValueError('Indicator causes substantive variable')
        return CompiledGraph(g, tuple(substantive), tuple(partial), tuple(indicators), tuple(latent), tuple(nx.lexicographical_topological_sort(g)))

@dataclass
class CompiledGraph:
    dag: nx.DiGraph
    substantive: tuple
    partial: tuple
    indicators: tuple
    latent: tuple
    order: tuple

    @property
    def fully_observed(self):
        return tuple(sorted(set(self.substantive) - set(self.partial)))

    def parents(self, node):
        return tuple(sorted(self.dag.predecessors(node)))

class GraphRegistry:

    def __init__(self, scenarios=()):
        self._items = {}
        for s in scenarios:
            self.register(s)

    def register(self, s):
        if s.id in self._items:
            raise ValueError(s.id)
        a = GraphCompiler.compile(s.graph)
        b = GraphCompiler.compile(s.true_graph or s.graph)
        if a.substantive != b.substantive or a.partial != b.partial:
            raise ValueError('Observation structures differ')
        if not set(s.query.variables + s.query.given) <= set(a.substantive):
            raise ValueError('Invalid query')
        if s.mapping and set(s.mapping) != set(a.substantive):
            raise ValueError('Incomplete mapping')
        self._items[s.id] = s

    def __iter__(self):
        return iter(self._items.values())

    def __len__(self):
        return len(self._items)

    def get(self, id):
        return self._items[id]

    def table(self):
        return pd.DataFrame([asdict(s) for s in self])

    def select(self, category):
        return [s for s in self if s.category == category]

@dataclass(frozen=True)
class Assumption:
    id: str
    name: str

class AssumptionRegistry:

    def __init__(self):
        names = ['Positivity', 'Proxy consistency', 'Correct graph', 'MCAR', 'v-MAR', 'Sequential factorization', 'R-factorization', 'Intervention recovery', 'Fixing', 'Shadow exclusion', 'Shadow rank', 'CCMV', 'Correct nuisance models', 'Bounded missingness odds', 'Monotone selection', 'Random validation sampling', 'Verma restriction']
        self.items = {f'A{i:02}': Assumption(f'A{i:02}', n) for i, n in enumerate(names, 1)}

    def get(self, id):
        return self.items[id]

    def table(self):
        return pd.DataFrame([asdict(x) for x in self.items.values()])
