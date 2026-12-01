#!/usr/bin/env python3
"""Stage 6B.2: d-separation audit of immutable Stage 6B.1 JSON graphs.

Uses ancestral moralisation (exact for DAGs), not statistical CI tests.
A witness is an undirected path in the ancestral moral graph, NOT a
necessarily directed causal path in the original DAG.
"""
from __future__ import annotations
import argparse
import hashlib
import itertools
import json
from collections import defaultdict, deque
from pathlib import Path

BASE_Z = ('I', 'T', 'G', 'W', 'S')
PROXY_Z = ('B_star', 'D_star', 'R_B', 'R_D', 'C_rec', 'A_rec', 'H_rec', 'N_rec', 'P_C_rec')
QUERIES = (
    ('upstream_M1_1', ('Y_A',), ('R_A',), ()),
    ('downstream_M1_2', ('Y_K',), ('R_A', 'R_K'), ('Y_A',)),
)

def load_graph(path: Path):
    graph = json.loads(path.read_text(encoding='utf-8'))
    nodes = graph['nodes']
    names = [n['id'] for n in nodes]
    if len(names) != len(set(names)) or not names:
        raise ValueError('Duplicate or absent nodes')
    names = set(names)
    roles = {n['id']: n['role'] for n in nodes}
    edges = [(e['source'], e['target']) for e in graph['edges']]
    if len(edges) != len(set(edges)):
        raise ValueError('Duplicate edges')
    if any(a not in names or b not in names or a == b for a,b in edges):
        raise ValueError('Invalid edges')
    parents = {n: set() for n in names}
    children = {n: set() for n in names}
    indegree = {n:0 for n in names}
    for a,b in edges:
        parents[b].add(a); children[a].add(b); indegree[b] += 1
    queue = deque(sorted(n for n in names if indegree[n] == 0))
    visited = 0
    while queue:
        n = queue.popleft(); visited += 1
        for child in children[n]:
            indegree[child] -= 1
            if indegree[child] == 0: queue.append(child)
    if visited != len(names):
        raise ValueError('Input contains directed cycle')
    if graph.get('observation_convention') != '1=available, 0=unavailable':
        raise ValueError('Unexpected observation convention')
    if roles.get('R_A') != 'observed_indicator' or roles.get('R_K') != 'observed_indicator':
        raise ValueError('Missing expected AST observation roles')
    return graph, names, roles, parents


def ancestors(targets, parents):
    active = set(targets)
    stack = list(targets)
    while stack:
        for p in parents[stack.pop()]:
            if p not in active:
                active.add(p); stack.append(p)
    return active


def dsep(X, Y, Z, names, parents):
    """Return (separated, moral_graph_witness)."""
    X, Y, Z = set(X), set(Y), set(Z)
    if not X or not Y or (X|Y|Z) - names:
        raise ValueError('Empty query set or unknown query node')
    if (X & Y) or (X & Z) or (Y & Z):
        raise ValueError('X, Y and Z must be disjoint')
    anc = ancestors(X | Y | Z, parents)
    adj = {node:set() for node in anc}
    for child in anc:
        ps = sorted(parents[child] & anc)
        for p in ps:
            adj[p].add(child); adj[child].add(p)
        for p, q in itertools.combinations(ps, 2):
            adj[p].add(q); adj[q].add(p)
    queue = deque(sorted(X))
    previous = {x: None for x in X}
    while queue:
        node = queue.popleft()
        if node in Y:
            witness = []
            while node is not None:
                witness.append(node); node = previous[node]
            return False, list(reversed(witness))
        for other in sorted(adj[node] - Z):
            if other not in previous:
                previous[other] = node
                queue.append(other)
    return True, []


def search_sets(X,Y,forced,names,roles,parents, candidates, max_size):
    eligible = tuple(n for n in candidates
                     if n in names and n not in (set(X)|set(Y)|set(forced))
                     and roles[n] in {'observed_context','observed_proxy','observed_indicator'})
    for size in range(min(max_size, len(eligible))+1):
        solutions = []
        for subset in itertools.combinations(eligible, size):
            Z = set(forced)|set(subset)
            if dsep(X,Y,Z,names,parents)[0]:
                solutions.append(list(subset))
                if len(solutions) == 5:
                    break
        if solutions:
            return {'found': True, 'minimum_additional_size': size, 'examples': solutions,
                    'searched_candidate_nodes': list(eligible), 'max_size': max_size}
    return {'found':False,'minimum_additional_size':None,'examples':[],
            'searched_candidate_nodes':list(eligible),'max_size':max_size,
            'warning':'Not finding a separator in this limited search is not a general non-identification proof.'}


def run(graph_dir, out, max_size):
    if out.exists(): raise FileExistsError(f'Refusing overwrite: {out}')
    out.mkdir(parents=True)
    reports = {}
    for model in ('M1','M2','M3'):
        path = graph_dir/f'{model.lower()}_mdag.json'
        graph,names,roles,parents = load_graph(path)
        tests = []
        for label,X,Y,forced in QUERIES:
            separated, witness = dsep(X,Y,set(BASE_Z)|set(forced),names,parents)
            result = {'name':label, 'X':list(X),'Y':list(Y),
                      'conditioning':sorted(set(BASE_Z)|set(forced)),
                      'd_separated':separated,'ancestral_moral_graph_witness':witness,
                      'witness_is_causal_path':False,
                      'observed_adjustment_search':search_sets(X,Y,forced,names,roles,parents,BASE_Z+PROXY_Z,max_size)}
            tests.append(result)
            print(model,label,'d-separated=',separated,'witness=', ' -> '.join(witness) if witness else 'none')
        reports[model] = {'graph_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                          'graph_status':graph.get('status'), 'tests':tests}
    result = {'stage':'6B.2','status':'graphical_d_separation_only',
              'method':'ancestral moralisation of DAG; BFS witness in undirected ancestral moral graph',
              'base_adjustment_nodes':list(BASE_Z),
              'scope':'Conditional independences implied by candidate DAGs, not empirical CI or proof of recoverability',
              'search_limit':'Restricted candidate pool and maximum additional set size',
              'models':reports}
    (out/'dseparation_audit.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print('STAGE 6B.2 COMPLETED:',out/'dseparation_audit.json')


def self_test():
    # chain: X -> M -> Y; conditioning on M blocks
    names={'X','M','Y'}; parents={'X':set(),'M':{'X'},'Y':{'M'}}
    assert dsep({'X'},{'Y'},set(),names,parents)[0] is False
    assert dsep({'X'},{'Y'},{'M'},names,parents)[0] is True
    # collider: X -> C <- Y; conditioning on C opens
    parents={'X':set(),'Y':set(),'C':{'X','Y'}}; names=set(parents)
    assert dsep({'X'},{'Y'},set(),names,parents)[0] is True
    assert dsep({'X'},{'Y'},{'C'},names,parents)[0] is False
    # descendant of collider also opens
    parents['D']={'C'}; names=set(parents)
    assert dsep({'X'},{'Y'},{'D'},names,parents)[0] is False
    # fork: X <- C -> Y; conditioning on C blocks
    parents={'C':set(),'X':{'C'},'Y':{'C'}}; names=set(parents)
    assert dsep({'X'},{'Y'},set(),names,parents)[0] is False
    assert dsep({'X'},{'Y'},{'C'},names,parents)[0] is True
    try: dsep({'X'},{'Y'},{'X'},names,parents)
    except ValueError: pass
    else: raise AssertionError('Overlapping query sets accepted')
    print('STAGE 6B.2 SELF-TESTS: PASSED')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test',action='store_true')
    p.add_argument('--graph-dir',type=Path,default=Path('reports/audit/step06b1_v1'))
    p.add_argument('--out',type=Path,default=Path('reports/audit/step06b2_v1'))
    p.add_argument('--max-additional',type=int,default=4)
    args=p.parse_args()
    if args.self_test: self_test();return
    if args.max_additional < 0 or args.max_additional>len(BASE_Z+PROXY_Z): p.error('Invalid --max-additional')
    run(args.graph_dir,args.out,args.max_additional)

if __name__=='__main__': main()
