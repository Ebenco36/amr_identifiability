"""An independent referee for identification claims. It never calls the engine.

Take any model of an m-graph, with parameters theta (every conditional table). The observed law
P_theta(O) and a target t(theta) are smooth functions of theta. If the gradient of t lies in the
row space of the Jacobian dP_theta(O)/dtheta, no move of theta that keeps the observed law fixed
can move the target: the observed data pin the target down near this model. If it does not, some
direction changes the target and leaves the data unchanged: two worlds, same data.

The derivatives are exact: d log p / d theta of a product of conditional tables has a closed form.

    pins(graph, ["Y"])                      is P(Y) pinned down in a generic model?
    pins(graph, ["X"], ["Z"])               P(X | Z)
    pins_effect(graph, "Y", "X")            P(Y | do(X))
    pins_full_law(graph)                    P(V, R)
    strict_no(graph, path, ["X"])           not pinned down in a model that uses only the edges of a
                                            proof's path: "not recoverable" in Mohan & Pearl's strict sense

Two strengths of "no". Recoverability (Mohan, Pearl & Tian 2013, Definition 1) asks for recovery in
*every* model of the graph. A target can fail it and still be pinned down in *generic* models (a
shadow variable, Mohan & Pearl 2021, Example 7). pins() answers the generic question. A model that
uses only some edges of the graph is also a model of the graph (Lemma 4 of the 2013 paper), so a
target that is not pinned down on the edges of a proof is not recoverable in the strict sense.

Hidden variables get `hidden_levels` levels (default 3). With too few, a hidden cause is too simple
and a target can look pinned down when it is not; a "not pinned down" answer is always valid,
because a simple hidden variable is a special case of a rich one.

Limits: the answer is local (near a random model) and generic (it can differ on a set of models of
measure zero), and observed variables are binary. It is evidence, not a proof.
"""

from __future__ import annotations

import itertools
import random
from typing import Iterable, Sequence

import networkx as nx
import numpy as np

from amr_identifiability.mgraph import PROXY_SUFFIX, R_PREFIX, MGraph


class Referee:
    """One random model of the graph, its observed law and the Jacobian of that law."""

    def __init__(self, graph: MGraph, seed: int = 0, hidden_levels: int = 3):
        self.graph = graph
        H = graph.graph
        self.nodes = [n for n in nx.topological_sort(H) if n not in graph.proxies]
        self.ix = {n: i for i, n in enumerate(self.nodes)}
        self.k = {n: (hidden_levels if n in graph.latent else 2) for n in self.nodes}
        self.pa = {n: sorted(H.predecessors(n)) for n in self.nodes}
        sizes = [self.k[n] for n in self.nodes]
        if int(np.prod([float(s) for s in sizes])) > 2_000_000:
            raise ValueError("too many joint states for the referee")
        self.states = np.indices(sizes).reshape(len(sizes), -1).T
        rng = np.random.default_rng(seed)
        p, rows, self.block = np.ones(len(self.states)), [], {}
        for n in self.nodes:
            pa, shape = [self.ix[q] for q in self.pa[n]], [self.k[q] for q in self.pa[n]]
            cfg = np.ravel_multi_index(tuple(self.states[:, j] for j in pa), shape) if pa else np.zeros(len(self.states), int)
            nc = int(np.prod(shape)) if pa else 1
            cpt = rng.dirichlet(np.full(self.k[n], 4.0), nc) * 0.8 + 0.2 / self.k[n]
            v = self.states[:, self.ix[n]]
            p *= cpt[cfg, v]
            self.block[n] = (len(rows), len(rows) + nc * self.k[n], cpt[cfg, v])
            rows += [(cfg == c) * ((v == j).astype(float) - cpt[c, j]) for c in range(nc) for j in range(self.k[n])]
        self.p, self.score = p, np.array(rows).T
        self.dp = p[:, None] * self.score
        codes, cell_sizes = [], []
        for n in sorted(graph.fully_observed):
            codes.append(self.states[:, self.ix[n]]); cell_sizes.append(2)
        for x in sorted(graph.partially_observed):
            r = self.states[:, self.ix[R_PREFIX + x]]
            codes += [r, np.where(r == 0, self.states[:, self.ix[x]], 2)]
            cell_sizes += [2, 3]
        obs = np.ravel_multi_index(tuple(codes), cell_sizes) if codes else np.zeros(len(self.states), int)
        obs = np.unique(obs, return_inverse=True)[1].ravel()
        self.cells = int(obs.max()) + 1
        self.jacobian = np.column_stack([np.bincount(obs, self.dp[:, j], self.cells) for j in range(self.dp.shape[1])])
        _, sv, Vt = np.linalg.svd(self.jacobian, full_matrices=False)
        self.rank = int((sv > 1e-9 * sv.max()).sum())
        self._basis = Vt[: self.rank].T

    def _determined(self, grad: np.ndarray) -> bool:
        res = grad - (grad @ self._basis) @ self._basis.T
        return float(np.max(np.linalg.norm(res, axis=1) / np.maximum(np.linalg.norm(grad, axis=1), 1e-12))) < 1e-7

    def _code(self, names: Sequence[str]) -> np.ndarray:
        if not names:
            return np.zeros(len(self.states), int)
        return np.ravel_multi_index(tuple(self.states[:, self.ix[n]] for n in names), [self.k[n] for n in names])

    def target(self, target: Sequence[str], given: Sequence[str] = ()) -> bool:
        """Is P(target | given) pinned down by the observed law near this model?"""
        missing = [n for n in [*target, *given] if n not in self.ix]
        if missing:
            raise ValueError(f"not variables of the graph: {missing}")
        t, c, grads = self._code(list(target)), self._code(list(given)), []
        for cc in np.unique(c):
            m = c == cc
            ps, ds = self.p[m].sum(), self.dp[m].sum(0)
            for tt in np.unique(t):
                mm = m & (t == tt)
                grads.append((self.dp[mm].sum(0) * ps - self.p[mm].sum() * ds) / ps ** 2)
        return self._determined(np.array(grads))

    def effect(self, outcome: str, treatment: str) -> bool:
        """Is P(outcome | do(treatment)) pinned down? (Truncated factorisation.)"""
        a, b, p_treatment = self.block[treatment]
        score = self.score.copy()
        score[:, a:b] = 0
        x, y, grads = self.states[:, self.ix[treatment]], self.states[:, self.ix[outcome]], []
        for xv in range(self.k[treatment]):
            w = self.p / p_treatment * (x == xv)
            grads += [(w[y == yv][:, None] * score[y == yv]).sum(0) for yv in range(self.k[outcome])]
        return self._determined(np.array(grads))


def _agree(values: Iterable[bool]) -> bool | None:
    values = list(values)
    return values[0] if len(set(values)) == 1 else None


def pins(graph: MGraph, target: Sequence[str], given: Sequence[str] = (), seeds=(1, 2, 3), hidden_levels: int = 3) -> bool | None:
    """True: P(target | given) is pinned down in generic models. False: it is not. None: the random
    models disagreed (a sign of a non-generic case)."""
    return _agree(Referee(graph, s, hidden_levels).target(target, given) for s in seeds)


def pins_effect(graph: MGraph, outcome: str, treatment: str, seeds=(1, 2, 3), hidden_levels: int = 3) -> bool | None:
    return _agree(Referee(graph, s, hidden_levels).effect(outcome, treatment) for s in seeds)


def pins_full_law(graph: MGraph, seeds=(1, 2, 3), hidden_levels: int = 3) -> bool | None:
    return pins(graph, sorted(graph.fully_observed | graph.partially_observed | graph.indicators), (), seeds, hidden_levels)


def model_dimension(graph: MGraph, seed: int = 3) -> tuple[int, int]:
    """(dimension of the observed-data model, dimension of the saturated observed law). A model of
    lower dimension than the saturated law restricts the observed data: it is testable."""
    ref = Referee(graph, seed)
    return ref.rank, ref.cells - 1


# ---------------------------------------------------------------------- structure, coded independently


def latent_projection(graph: MGraph):
    """(nodes, directed, bidirected) of the latent projection onto the non-proxy observed nodes."""
    H = graph.graph
    nodes = [n for n in graph.nodes if n not in graph.proxies and n not in graph.latent]
    keep = set(nodes)

    def reach(u):                       # observed nodes reached from u through hidden nodes only
        out, stack, seen = set(), list(H.successors(u)), set()
        while stack:
            c = stack.pop()
            if c in seen:
                continue
            seen.add(c)
            if c in keep:
                out.add(c)
            elif c in graph.latent:
                stack.extend(H.successors(c))
        return out

    directed = {(a, b) for a in nodes for b in reach(a)}
    bidirected = set()
    for u in graph.latent:
        bidirected |= {frozenset(p) for p in itertools.combinations(sorted(reach(u)), 2)}
    return nodes, directed, bidirected


def collider_paths(graph: MGraph, a: str, b: str) -> list[list[str]]:
    """Every path from a to b in the latent projection whose inner nodes are all colliders (a direct
    edge counts, with no inner node)."""
    nodes, di, bi = latent_projection(graph)

    def links(u, v):                    # (arrowhead at u, arrowhead at v) for each edge between them
        out = []
        if (u, v) in di:
            out.append((False, True))
        if (v, u) in di:
            out.append((True, False))
        if frozenset((u, v)) in bi:
            out.append((True, True))
        return out

    found = []

    def walk(path, head_here):
        here = path[-1]
        for n in nodes:
            if n in path:
                continue
            for at_here, at_n in links(here, n):
                if len(path) > 1 and not (head_here and at_here):
                    continue
                if n == b:
                    found.append(path + [n])
                elif at_n:
                    walk(path + [n], True)

    walk([a], False)
    return found


def joined(graph: MGraph, a: str, b: str) -> bool:
    """Neighbours, or joined by a collider path (Mohan & Pearl 2021, Theorems 2 and 3)."""
    return bool(collider_paths(graph, a, b))


def inducing(graph: MGraph, a: str, b: str) -> bool:
    """Joined by an inducing path: inner nodes are colliders and ancestors of a or b (Mohan & Pearl 2014)."""
    anc = set(graph.ancestors(a)) | set(graph.ancestors(b))
    return any(all(n in anc for n in p[1:-1]) for p in collider_paths(graph, a, b))


def _keep_with_proxies(graph: MGraph, keep: set) -> MGraph:
    links = [(v, v + PROXY_SUFFIX) for v in graph.partially_observed] + [(R_PREFIX + v, v + PROXY_SUFFIX) for v in graph.partially_observed]
    return MGraph(sorted(keep | set(links)), latent=graph.latent, nodes=graph.nodes)


def path_graph(graph: MGraph, path: Sequence[str]) -> MGraph:
    """Only the edges of a collider path. Each inner node keeps an arrowhead from both sides, through
    a hidden common cause where the projection has a bidirected edge."""
    H, keep, inner = graph.graph, set(), set(path[1:-1])

    def chain(a, b):                    # a -> ... -> b through hidden nodes only
        sub = H.subgraph(set(graph.latent) | {a, b})
        if nx.has_path(sub, a, b):
            q = nx.shortest_path(sub, a, b)
            keep.update(zip(q, q[1:]))
            return True
        return False

    def fork(a, b):                     # a <- ... u ... -> b, with hidden nodes only in between
        for u in sorted(graph.latent):
            sa, sb = H.subgraph(set(graph.latent) | {a}), H.subgraph(set(graph.latent) | {b})
            if a in nx.descendants(sa, u) and b in nx.descendants(sb, u):
                for sub, t in ((sa, a), (sb, b)):
                    q = nx.shortest_path(sub, u, t)
                    keep.update(zip(q, q[1:]))
                return True
        return False

    for a, b in zip(path, path[1:]):
        if (a not in inner and chain(a, b)) or (b not in inner and chain(b, a)) or fork(a, b):
            continue
        raise ValueError(f"no edge between {a} and {b} with the arrowheads the path needs")
    return _keep_with_proxies(graph, keep)


def strict_no(graph: MGraph, path: Sequence[str], target: Sequence[str], given: Sequence[str] = ()) -> bool:
    """True when the target is not pinned down even using only the edges of `path`: a certificate
    that it is not recoverable in the full graph."""
    return pins(path_graph(graph, path), target, given) is False


def cross_graph(graph: MGraph, a: str, b: str) -> MGraph:
    """Only the edges of a criss-cross between a and b: a - b, b -> R_a -> R_b <- a."""
    H, keep = graph.graph, set()
    for u, v in ((b, R_PREFIX + a), (R_PREFIX + a, R_PREFIX + b), (a, R_PREFIX + b)):
        q = nx.shortest_path(H.subgraph(set(graph.latent) | {u, v}), u, v)
        keep.update(zip(q, q[1:]))
    if H.has_edge(a, b):
        keep.add((a, b))
    elif H.has_edge(b, a):
        keep.add((b, a))
    else:
        u = next(u for u in sorted(graph.latent) if H.has_edge(u, a) and H.has_edge(u, b))
        keep |= {(u, a), (u, b)}
    return _keep_with_proxies(graph, keep)


def inducing_graph(graph: MGraph, a: str, b: str) -> MGraph | None:
    """Only the edges of an inducing path between a and b, and of each collider's route to a or b."""
    anc = set(graph.ancestors(a)) | set(graph.ancestors(b))
    for p in collider_paths(graph, a, b):
        if all(n in anc for n in p[1:-1]):
            keep = set(path_graph(graph, p).edges)
            for c in p[1:-1]:
                t = a if c in graph.ancestors(a) else b
                q = nx.shortest_path(graph.graph, c, t)
                keep.update(zip(q, q[1:]))
            return MGraph(sorted(keep), latent=graph.latent, nodes=graph.nodes)
    return None


# ---------------------------------------------------------------------- random m-graphs


def random_mgraph(rng: random.Random, variables=(2, 3), p_partial: float = .75, p_edge: float = .45, p_cause: float = .3,
                  p_indicator: float = .25, p_hidden: float = .35) -> MGraph:
    """A small random m-graph: substantive arrows in a fixed order, indicators with substantive and
    earlier-indicator parents, sometimes one hidden common cause of two nodes."""
    V = [f"X{i}" for i in range(rng.randint(*variables))]
    partial = [v for v in V if rng.random() < p_partial] or [V[-1]]
    R = [R_PREFIX + v for v in partial]
    E = [(a, b) for a, b in itertools.combinations(V, 2) if rng.random() < p_edge]
    for k, r in enumerate(R):
        E += [(v, r) for v in V if rng.random() < p_cause] + [(R[j], r) for j in range(k) if rng.random() < p_indicator]
    hidden = []
    if rng.random() < p_hidden:
        a, b = rng.sample(V + R, 2)
        hidden, E = ["U"], E + [("U", a), ("U", b)]
    E += [(v, v + PROXY_SUFFIX) for v in partial] + [(r, r[len(R_PREFIX):] + PROXY_SUFFIX) for r in R]
    return MGraph(E, latent=hidden, nodes=V + R + [v + PROXY_SUFFIX for v in partial] + hidden)


def random_bank(n: int, seed: int, **kwargs) -> list[MGraph]:
    """n distinct random m-graphs."""
    rng, seen, out = random.Random(seed), set(), []
    while len(out) < n:
        g = random_mgraph(rng, **kwargs)
        key = (tuple(sorted(g.edges)), tuple(sorted(g.latent)))
        if key not in seen:
            seen.add(key)
            out.append(g)
    return out


__all__ = ["Referee", "pins", "pins_effect", "pins_full_law", "model_dimension", "latent_projection", "collider_paths",
           "joined", "inducing", "path_graph", "strict_no", "cross_graph", "inducing_graph", "random_mgraph", "random_bank"]
