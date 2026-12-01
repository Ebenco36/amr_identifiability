"""Read and write DAGitty files (https://www.dagitty.net).

Supported: node declarations with the `latent` and `pos` attributes, `->` and `<-` edges, chains
(`A -> B -> C`), groups (`A -> {B C}`), and `<->` edges (a latent common cause, added as a latent
node named `L_<a>_<b>`). Quoted names such
as "A: Recorded prior antibiotic exposure" are reduced to the identifier before the colon.
"""

from __future__ import annotations

import re
from pathlib import Path

from amr_identifiability.mgraph import MGraph

_TOKEN = re.compile(r'\s+|"[^"]*"|\[[^\]]*\]|<->|->|--|<-|[{}]|[A-Za-z_][\w.]*|.', re.S)
_POS = re.compile(r'pos\s*=\s*"\s*([-\d.eE+]+)\s*,\s*([-\d.eE+]+)\s*"')
_OPS = ("->", "<->", "--", "<-")


def _identifier(raw: str) -> str:
    name = raw.strip().strip('"')
    return name.split(":", 1)[0].strip()


def _strip_comments(text: str) -> str:
    """Remove `#` comments, keeping any `#` inside a quoted name or label (as the explorer's parser does)."""
    lines = []
    for line in text.splitlines():
        quoted = False
        for i, ch in enumerate(line):
            if ch == '"':
                quoted = not quoted
            elif ch == "#" and not quoted:
                line = line[:i]
                break
        lines.append(line)
    return "\n".join(lines)


def _tokens(body: str) -> list[str]:
    out = []
    for m in _TOKEN.finditer(body):
        t = m.group(0)
        if t.isspace() or t == ";":
            continue
        if t in ("{", "}") or t in _OPS or t.startswith("[") or t.startswith('"') or re.match(r"[A-Za-z_]", t):
            out.append(t)
        else:
            raise ValueError(f"unexpected {t!r} in the DAGitty text")
    return out


def parse_dagitty(text: str, name: str = "") -> MGraph:
    """Parse DAGitty text into an MGraph.

    Statements are node declarations with attributes, edges (->, <-, <->) and chains of them,
    with groups on either side: "A -> {B C}", "{A B} -> C", "A -> B -> C".
    """
    body = _strip_comments(text).strip()
    head = re.match(r"^(dag|pdag|mag|pag)\s*\{", body)
    if not head or not body.endswith("}"):
        raise ValueError("expected DAGitty text starting with 'dag {' and ending with '}'")
    toks = _tokens(body[head.end():-1])

    nodes, latent, positions, edges = set(), set(), {}, []

    def attributes(node: str, attrs: str) -> None:
        if re.search(r"(^|,)\s*latent\s*(,|$)", attrs):
            latent.add(node)
        pos = _POS.search(attrs)
        if pos:
            positions[node] = (float(pos.group(1)), float(pos.group(2)))

    i = 0

    def term() -> list[str]:
        nonlocal i
        if i >= len(toks):
            raise ValueError("the DAGitty text ends in the middle of an edge")
        t = toks[i]
        if t == "{":
            group = []
            i += 1
            while i < len(toks) and toks[i] != "}":
                if toks[i].startswith("["):
                    if group:
                        attributes(group[-1], toks[i][1:-1])
                elif toks[i] in _OPS or toks[i] == "{":
                    raise ValueError("edges inside a { } group are not supported")
                else:
                    group.append(_identifier(toks[i]))
                i += 1
            if i >= len(toks):
                raise ValueError("a { group is not closed")
            i += 1
            nodes.update(group)
            return group
        if t in _OPS or t == "}" or t.startswith("["):
            raise ValueError(f"expected a node name, found {t!r}")
        i += 1
        node = _identifier(t)
        nodes.add(node)
        return [node]

    while i < len(toks):
        left = term()
        if len(left) == 1 and i < len(toks) and toks[i].startswith("["):
            attributes(left[0], toks[i][1:-1])   # a node declaration
            i += 1
        while i < len(toks) and toks[i] in _OPS:
            op = toks[i]
            i += 1
            right = term()
            if i < len(toks) and toks[i].startswith("["):
                i += 1   # attributes of an edge ("A -> B [beta=...]")
            for a in left:
                for b in right:
                    if op == "->":
                        edges.append((a, b))
                    elif op == "<-":
                        edges.append((b, a))
                    elif op == "<->":
                        hidden = f"L_{a}_{b}"
                        edges += [(hidden, a), (hidden, b)]
                        latent.add(hidden)
                    else:
                        raise ValueError(f"undirected edge {a} -- {b} is not allowed in an m-DAG")
            left = right
    return MGraph(edges, latent=latent, nodes=nodes, name=name, positions=positions)


def load_dagitty(path: str | Path, name: str | None = None) -> MGraph:
    path = Path(path)
    return parse_dagitty(path.read_text(encoding="utf-8"), name=name or path.stem)


def to_dagitty(graph: MGraph) -> str:
    """DAGitty text for the graph. Node order and edge order are sorted, so output is stable."""
    lines = ["dag {"]
    for node in sorted(graph.nodes):
        attrs = []
        if node in graph.latent:
            attrs.append("latent")
        if node in graph.positions:
            x, y = graph.positions[node]
            attrs.append(f'pos="{x:.3f},{y:.3f}"')
        lines.append(f"{node} [{','.join(attrs)}]" if attrs else node)
    lines.append("")
    lines += [f"{a} -> {b}" for a, b in sorted(graph.edges)]
    lines.append("}")
    return "\n".join(lines) + "\n"
