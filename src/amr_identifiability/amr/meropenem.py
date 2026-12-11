"""The meropenem model family: M_base, M0, M1, M2, M3, M4 (docs/meropenem_framework.tex).

Target: theta_s = P(YM = R | eligible, I = s), for each hospital s. One specification builds all
six graphs, in two forms:

    build(model)                          context unrestricted, measurement roles as drawn
    build(model, context="as_drawn")      exactly the supplied drafts, m_DAG/meropenem/drafts/M_base.txt ... M4.txt
    build(model, site="stanford")         the analysis graph for one hospital

Why the forms differ:

- Context. As drawn, the context variables have no arrows between them, so the graph claims, for
  example, that hospital is independent of ADI and of care setting. The audited cohort rejects
  that, and an identifying formula may use it (it then multiplies separate marginals). The
  "unrestricted" form adds a complete DAG over the context, which places no restriction on its
  joint law. The order of that DAG does not change the model.
- Measurement, per hospital. C is partly unknown at all three sites, so it gets R_C and C_star
  (parents I and T, like the other covariates; this is an assumption). N is unknown for 90% of
  episodes at ECUH and 98% at UTSW, so it is unmeasured (latent) there, under the project's rule
  that nothing is imputed.

Any target. Every function here takes `family=` (amr.family.Family: a target drug and its
upstream drugs) and builds the same six models for that family; the default is the meropenem
family, whose graphs and formulas are unchanged.

The gate. M1's drawing has Yj -> R_YM, but the structural model says an upstream result can act on
meropenem reporting only when it was recorded: R_YM depends on Yj through L_j = 1{R_Yj = 0, Yj = R}.
gated_graph() encodes this with explicit trigger nodes L_j, and gated_recovery() checks the three
d-separations behind

    theta = sum_c P(c) sum_{p,v,l} P(p*, v, l | c, R_P = 0) P(YM* = R | c, p*, v, l, R_YM = 0, R_P = 0)

where c is the fully observed context, p the partly observed covariates, v the upstream
availability pattern and l the recorded-resistance triggers:

    (1) YM _||_ R_YM | c, p, v, l, R_P
    (2) YM _||_ R_P  | c, p, v, l
    (3) (p, v, l) _||_ R_P | c

Trigger nodes are deterministic, and d-separation ignores that, so a pass is sound and a fail is
"this argument does not apply", not a proof of non-identification.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from amr_identifiability.amr.family import MEROPENEM, Family
from mgraph_explorer.graph.mgraph import MGraph

UPSTREAM = MEROPENEM.upstream_nodes          # ("YCTX", "YCFZ", "YFEP", "YCAZ")
TARGET = MEROPENEM.target_node               # "YM"
DRUGS = (*UPSTREAM, TARGET)
MODELS = ("M_base", "M0", "M1", "M2", "M3", "M4")
SITES = ("stanford", "ecuh", "utsw")

# The context in blocks. An arrow between blocks is justified by time or by how records arise, except
# from the study design to the person: a hospital's catchment and calendar window select patients, so
# that association has no defensible direction. Pairs inside a block have none either.
CONTEXT_BLOCKS = (("I", "T"), ("G", "B", "D"), ("C", "A", "H", "N"), ("W", "S"))
CONTEXT = tuple(v for block in CONTEXT_BLOCKS for v in block)
BLOCK_REASONS = {
    (0, 2): "institution and era determine what history is documented",
    (0, 3): "institution and era shape care setting and specimen practice",
    (1, 2): "the person's age, sex and area precede the documented history",
    (1, 3): "the person's age, sex and area precede the index encounter",
    (2, 3): "documented history precedes the index encounter",
}
DRAWN_PARTIAL_COVARIATES = ("B", "D", "W")
N_UNMEASURED_AT = ("ecuh", "utsw")

# Decision (November 2026): N -> R_YM stays in every primary model. An arrow allows an effect and
# does not assert one. There is no site evidence that nursing history is, or is not, used in
# meropenem testing or reporting, so its removal is only ever a separately labelled restricted model.
RESTRICTION = MEROPENEM.restriction          # (("N", "R_YM"),)

CONTEXT_LABELS = {
    "UB": "Shared biology: co-resistance and cross-resistance",
    "UW": "Shared laboratory workflow",
    "I": "Institution: ECUH, Stanford, UTSW",
    "T": "Calendar year and laboratory era",
    "S": "Specimen type",
    "A": "Prior antibiotic exposure documentation",
    "C": "Comorbidity documentation",
    "G": "Patient age category",
    "H": "Historical resistance documentation",
    "N": "Nursing-facility documentation",
    "B": "Sex: underlying source code",
    "D": "ADI: underlying deprivation measure",
    "W": "Care setting: inpatient or outpatient",
}


def labels(family: Family = MEROPENEM) -> dict[str, str]:
    return {**CONTEXT_LABELS, "UC": f"Unmeasured {family.target} outcome-selection factor", **family.labels}


LABELS = labels()


def _check(model: str, context: str, site: str | None) -> None:
    if model not in MODELS:
        raise ValueError(f"unknown model {model!r}; choose from {', '.join(MODELS)}")
    if context not in ("unrestricted", "as_drawn"):
        raise ValueError('context must be "unrestricted" or "as_drawn"')
    if site is not None and site not in SITES:
        raise ValueError(f"unknown site {site!r}; choose from {', '.join(SITES)}")
    if site is not None and context == "as_drawn":
        raise ValueError("a site graph corrects the measurement roles; it cannot be as drawn")


def partial_covariates(site: str | None = None, family: Family = MEROPENEM) -> tuple[str, ...]:
    out = (*DRAWN_PARTIAL_COVARIATES, "C") if site else DRAWN_PARTIAL_COVARIATES
    return tuple(v for v in out if v not in family.dropped(site))


def context_at(site: str | None = None, family: Family = MEROPENEM) -> tuple[str, ...]:
    """The context in this hospital's graphs: CONTEXT without the variables the family leaves out there."""
    return tuple(v for v in CONTEXT if v not in family.dropped(site))


def dropped_nodes(site: str | None, family: Family = MEROPENEM) -> set[str]:
    """Every node a left-out variable would bring: the variable, its indicator and its proxy."""
    return {n for v in family.dropped(site) for n in (v, f"R_{v}", f"{v}_star")}


def n_latent(site: str | None, family: Family = MEROPENEM) -> bool:
    """Is nursing history in this hospital's graphs as an unmeasured variable?"""
    return site in N_UNMEASURED_AT and "N" not in family.dropped(site)


def _edges(model: str, context: str, site: str | None, order=None, family: Family = MEROPENEM) -> list[tuple[str, str]]:
    ctx = context_at(site, family)
    x = [v for v in ctx if v != "I"] + ["I"]
    out: list[tuple[str, str]] = []
    partial = partial_covariates(site, family)
    drugs, upstream, target = family.nodes, family.upstream_nodes, family.target_node
    rt = f"R_{target}"
    for v in (*partial, *drugs):                         # measurement
        out += [(v, f"{v}_star"), (f"R_{v}", f"{v}_star")]
    for v in x:                                          # context -> susceptibility
        out += [(v, y) for y in drugs]
    out += [("UB", y) for y in drugs]
    for v in partial:                                    # covariate missingness
        out += [("I", f"R_{v}"), ("T", f"R_{v}")]
    for v in x:                                          # context -> AST availability
        if v in ("I", "T", "S", "A", "C", "G", "H", "N", "B", "D", "W"):
            out += [(v, f"R_{y}") for y in drugs]
    if model != "M_base":
        out += [(f"R_{y}", rt) for y in upstream]        # M0: upstream availability
    if model in ("M1", "M2", "M3", "M4"):
        out += [(y, rt) for y in upstream]               # M1: the envelope of the gated triggers
    if model == "M2":
        out += [("UC", target), ("UC", rt)]
    if model == "M3":
        out += [(target, rt)]
    if model == "M4":
        out += [("UW", f"R_{y}") for y in drugs]
    if context == "unrestricted":
        given = tuple(order) if order is not None else CONTEXT
        if sorted(given) not in (sorted(CONTEXT), sorted(ctx)):        # every context variable once (left-out ones optional)
            raise ValueError("the context order must contain each context variable once")
        ordered = tuple(v for v in given if v in ctx)
        out += [(a, b) for i, a in enumerate(ordered) for b in ordered[i + 1:]]
    return out


def context_pairs() -> list[dict]:
    """Every context pair, and whether the direction of its arrow is defended or only an association."""
    block = {v: i for i, members in enumerate(CONTEXT_BLOCKS) for v in members}
    rows = []
    for i, a in enumerate(CONTEXT):
        for b in CONTEXT[i + 1:]:
            why = BLOCK_REASONS.get((block[a], block[b]))
            rows.append({"a": a, "b": b, "direction": "defended" if why else "uncertain",
                         "basis": why or ("same block: no defensible direction" if block[a] == block[b]
                                          else "design and catchment select patients: association only")})
    return rows


def alternative_orders(count: int = 25, seed: int = 0) -> list[tuple[str, ...]]:
    """Context orders that keep every defended arrow and reverse uncertain ones."""
    import numpy as np

    rng = np.random.default_rng(seed)
    first = [*CONTEXT_BLOCKS[0], *CONTEXT_BLOCKS[1]]
    orders = []
    for _ in range(count):
        orders.append(tuple(rng.permutation(first).tolist()) + tuple(rng.permutation(CONTEXT_BLOCKS[2]).tolist())
                      + tuple(rng.permutation(CONTEXT_BLOCKS[3]).tolist()))
    return orders


def _latent(model: str, site: str | None, family: Family = MEROPENEM) -> set[str]:
    latent = {"UB"}
    if model == "M2":
        latent.add("UC")
    if model == "M4":
        latent.add("UW")
    if n_latent(site, family):
        latent.add("N")
    return latent


def build(model: str, context: str = "unrestricted", site: str | None = None,
          remove: Iterable[tuple[str, str]] = (), order=None, add: Iterable[tuple[str, str]] = (),
          family: Family = MEROPENEM) -> MGraph:
    """One model as an m-graph. `remove` drops arrows, to ask what an added assumption would buy;
    `add` adds arrows, to ask whether identification survives an assumption the data reject.
    `order` orients the context arrows; every order gives the same unrestricted law of the context."""
    _check(model, context, site)
    edges = set(_edges(model, context, site, order, family))
    gone = dropped_nodes(site, family)           # arrows of a left-out variable are not there to remove or add
    remove = {e for e in remove if not set(e) & gone}
    add = {e for e in add if not set(e) & gone}
    if remove - edges:
        raise ValueError(f"not arrows of {model}: {sorted(remove - edges)}")
    suffix = f" ({site})" if site else "" if context == "unrestricted" else " (as drawn)"
    added = set(add) - edges
    latent = _latent(model, site, family) | {a for e in added for a in e if a.startswith("U") and a not in edges}
    prefix = "" if family.same_drugs(MEROPENEM) else f"{family.target} "
    return MGraph((edges - remove) | added, latent=latent, name=f"{prefix}{model}{suffix}" + (" + added arrows" if added else ""))


def dagitty_text(graph: MGraph, family: Family = MEROPENEM) -> str:
    """Clean DAGitty text (no comments), with labels."""
    names = labels(family)
    lines = ["dag {"]
    for n in sorted(graph.nodes):
        attrs = ["latent"] if n in graph.latent else []
        if n in names:
            attrs.append(f'label="{names[n]}"')
        if attrs:
            lines.append(f"{n} [{', '.join(attrs)}]")
    lines += [f"{a} -> {b}" for a, b in sorted(graph.edges)]
    return "\n".join(lines + ["}"]) + "\n"


def write_files(folder) -> list[Path]:
    """The analysis graphs as DAGitty files: one per model, with unrestricted context, and one per
    model and site."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for m in MODELS:
        for site in (None, *SITES):
            path = folder / (f"{m}.txt" if site is None else f"{m}_{site}.txt")
            path.write_text(dagitty_text(build(m, site=site)))
            out.append(path)
    return out


def miniature(model: str, n_unmeasured: bool = False, remove: Iterable[tuple[str, str]] = ()) -> MGraph:
    """The same model at a size dosearch accepts (it stops at 30 internal nodes): one context node X
    (with I and T), one partly observed covariate P, two upstream drugs, and optionally an unmeasured
    N. Every arrow keeps its role, so the miniature is a benchmark of the structure, not of the data."""
    if model not in MODELS:
        raise ValueError(f"unknown model {model!r}")
    up, drugs = ("Y1", "Y2"), ("Y1", "Y2", "YM")
    ctx = ("X", "P", "N") if n_unmeasured else ("X", "P")
    e = [("X", "P"), ("X", "R_P"), ("P", "P_star"), ("R_P", "P_star")]
    if n_unmeasured:
        e += [("X", "N"), ("N", "P")]
    for y in drugs:
        e += [(y, f"{y}_star"), (f"R_{y}", f"{y}_star"), ("UB", y)]
        e += [(c, y) for c in ctx] + [(c, f"R_{y}") for c in ctx]
    if model != "M_base":
        e += [(f"R_{y}", "R_YM") for y in up]
    if model in ("M1", "M2", "M3", "M4"):
        e += [(y, "R_YM") for y in up]
    if model == "M2":
        e += [("UC", "YM"), ("UC", "R_YM")]
    if model == "M3":
        e += [("YM", "R_YM")]
    if model == "M4":
        e += [("UW", f"R_{y}") for y in drugs]
    latent = {"UB"} | ({"N"} if n_unmeasured else set()) | ({"UC"} if model == "M2" else set()) | ({"UW"} if model == "M4" else set())
    return MGraph(set(e) - set(remove), latent=latent, name=f"{model} miniature")


# ---------------------------------------------------------------------- the exact gate


def gated_graph(graph: MGraph, model: str, family: Family = MEROPENEM) -> MGraph:
    """The graph with trigger nodes L_j: Yj -> L_j <- R_Yj, and L_j -> R_YM replacing Yj -> R_YM."""
    edges = set(graph.edges)
    rt = family.r_target
    for y in family.upstream_nodes:
        trigger = f"L_{y}"
        edges |= {(y, trigger), (f"R_{y}", trigger)}
        if (y, rt) in edges:
            edges.discard((y, rt))
            edges.add((trigger, rt))
    return MGraph(edges, latent=graph.latent, name=f"{graph.name} gated")


@dataclass(frozen=True)
class GatedRecovery:
    recovered: bool
    conditions: dict
    context: tuple[str, ...]
    covariates: tuple[str, ...]
    formula: str | None


def adjustment(model: str) -> str:
    """The upstream history each model's formula conditions on (framework, Identification item 2)."""
    return {"M_base": "none", "M0": "availability"}.get(model, "triggers")


def gated_recovery(model: str, context: str = "unrestricted", site: str | None = None,
                   remove: Iterable[tuple[str, str]] = (), history: str = "triggers", order=None,
                   add: Iterable[tuple[str, str]] = (), covariate_weights: str = "context",
                   family: Family = MEROPENEM) -> GatedRecovery:
    """Does the gated formula (module docstring) recover P(YM) under this model? `history` is the
    upstream information conditioned on: "none", "availability" (v) or "triggers" (v and l)."""
    base = build(model, context, site, remove, order, add=add, family=family)
    return gated_check(base, model, history, covariate_weights, family)


def graph_partial_covariates(graph: MGraph) -> list[str]:
    """The context variables the graph records with gaps: those with an indicator and a proxy."""
    first = (*DRAWN_PARTIAL_COVARIATES, "C")
    return [v for v in (*first, *(c for c in CONTEXT if c not in first)) if f"R_{v}" in graph.nodes and f"{v}_star" in graph.nodes]


def gated_check(base: MGraph, model: str, history: str = "triggers", covariate_weights: str = "context",
                family: Family = MEROPENEM) -> GatedRecovery:
    """The gated formula's three d-separations on any graph of the family (gated_recovery builds the
    graph; measurement design changes it first). Partly observed covariates are read from the graph."""
    if history not in ("none", "availability", "triggers"):
        raise ValueError('history must be "none", "availability" or "triggers"')
    if covariate_weights not in ("context", "history"):
        raise ValueError('covariate_weights must be "context" or "history"')
    g = gated_graph(base, model, family)
    target, rt = family.target_node, family.r_target
    partial = graph_partial_covariates(base)
    observed_context = [v for v in CONTEXT if v in g.nodes and v not in partial and v not in g.latent]
    rp = {f"R_{v}" for v in partial}
    v_set = {f"R_{y}" for y in family.upstream_nodes} if history != "none" else set()
    l_set = {f"L_{y}" for y in family.upstream_nodes} if history == "triggers" else set()
    z = set(observed_context) | set(partial) | v_set | l_set
    conditions = ({f"{target} _||_ {rt} | c, p, v, l, R_P": g.is_d_separated({target}, {rt}, z | rp)} if rp
                  else {f"{target} _||_ {rt} | c, v, l": g.is_d_separated({target}, {rt}, z)})
    if rp:      # with no partly observed covariate left (all left out), the covariate-gap conditions are void
        conditions[f"{target} _||_ R_P | c, p, v, l"] = g.is_d_separated({target}, rp, z)
        if covariate_weights == "context":
            conditions["(p, v, l) _||_ R_P | c"] = g.is_d_separated(set(partial) | v_set | l_set, rp, set(observed_context))
        else:   # the covariate gaps' propensity also conditions on the upstream history, which is always observed
            conditions["p _||_ R_P | c, v, l"] = g.is_d_separated(set(partial), rp, set(observed_context) | v_set | l_set)
    ok = all(conditions.values())
    formula = None
    if ok:
        c, p = ", ".join(observed_context), ", ".join(f"{v}*" for v in partial)
        r0 = ", ".join(f"R_{v} = 0" for v in partial)
        h = {"none": "", "availability": ", v", "triggers": ", v, l"}[history]
        if not partial:
            formula = (f"sum_{{c{h}}} P(c{h}) P({target}* = R | {c}{h}, {rt} = 0); c = ({c}); v = upstream availability; "
                       "l = recorded-resistance triggers")
        elif covariate_weights == "context":
            formula = (f"sum_{{c, p{h}}} P(c) P({p}{h} | {c}, {r0}) "
                       f"P({target}* = R | {c}, {p}{h}, {rt} = 0, {r0}); c = ({c}); v = upstream availability; "
                       "l = recorded-resistance triggers")
        else:
            formula = (f"sum_{{c{h}, p}} P(c{h}) P({p} | {c}{h}, {r0}) "
                       f"P({target}* = R | {c}, {p}{h}, {rt} = 0, {r0}); c = ({c}); v = upstream availability; "
                       "l = recorded-resistance triggers")
    return GatedRecovery(ok, conditions, tuple(observed_context), tuple(partial), formula)


def verdicts(sites: Iterable[str | None] = (None, *SITES), time_limit: float = 120.0, family: Family = MEROPENEM) -> list[dict]:
    """For each model and site: the engine's verdict on the envelope, the gated formula under the
    primary model and under the restricted model (no N -> R_YM), and the full law."""
    from mgraph_explorer.identification.engine import full_law, recover

    rows = []
    for site in sites:
        for m in MODELS:
            g = build(m, site=site, family=family)
            r = recover(g, [family.target_node], time_limit=time_limit)
            fl = full_law(g)
            gate = gated_recovery(m, site=site, family=family)
            restricted = gated_recovery(m, site=site, remove=family.restriction, family=family)
            status = {True: "recovered", False: "not recoverable"}.get(r["recoverable"], "unresolved")
            rows.append({"site": site or "all (roles as drawn)", "model": m, "envelope": status, "method": r.get("method"),
                         "gated_formula": gate.recovered, "restricted_gated_formula": restricted.recovered, "full_law": fl["identified"],
                         "full_law_witness": fl["witnesses"][0]["text"] if fl["witnesses"] else ""})
    return rows


# ---------------------------------------------------------------------- the explorer

MODEL_TITLES = {
    "M_base": "M_base: availability depends on context only",
    "M0": "M0: plus whether the upstream results are available (R_Yj -> R_YM)",
    "M1": "M1: plus the upstream results themselves, the resistance-triggered cascade (Yj -> R_YM)",
    "M2": "M2: M1 plus an unmeasured factor behind meropenem resistance and its testing (UC)",
    "M3": "M3: M1 plus meropenem self-masking (YM -> R_YM)",
    "M4": "M4: M1 plus a shared, unmeasured laboratory workflow (UW)",
}
VARIANTS = (("drawn", "as drawn"), ("analysis", "analysis graph"), ("stanford", "Stanford"), ("ecuh", "ECUH"), ("utsw", "UTSW"))

# DAGitty units, y down: partly observed covariates with R and * above the context row, the five
# susceptibilities, then their indicators and recorded values; latent nodes at the sides
_X = {"I": 0.0, "T": 1.5, "G": 3.0, "A": 4.5, "H": 6.0, "N": 7.5, "S": 9.0, "B": 11.0, "D": 13.5, "C": 16.0, "W": 18.5}
_Y = {"YCTX": 2.0, "YCFZ": 5.5, "YFEP": 9.0, "YCAZ": 12.5, "YM": 16.5}


def positions() -> dict[str, tuple[float, float]]:
    pos = {v: (x, 0.0 if i % 2 == 0 else 0.7) for i, (v, x) in enumerate(_X.items())}
    for v in ("B", "D", "C", "W"):
        x = _X[v]
        pos[f"R_{v}"], pos[f"{v}_star"] = (x - 0.7, -1.5), (x + 0.7, -1.5)
    for y, x in _Y.items():
        pos[y] = (x, 4.0)
        pos[f"R_{y}"], pos[f"{y}_star"] = (x - 0.8, 6.5), (x + 0.8, 7.5)
    pos["R_YM"], pos["YM_star"] = (15.5, 8.5), (17.6, 7.5)
    pos["UB"], pos["UC"], pos["UW"] = (7.2, 2.6), (19.5, 5.8), (-1.2, 6.5)
    pos.update({f"L_{y}": (_Y[y] + 0.8, 5.5) for y in UPSTREAM})
    return pos


def explorer_entries() -> list[dict]:
    """Every model in every form, for the explorer: as drawn, the analysis graph, and per hospital."""
    pos = positions()
    out = []
    for m in MODELS:
        for variant, label in VARIANTS:
            g = (build(m, context="as_drawn") if variant == "drawn" else
                 build(m) if variant == "analysis" else build(m, site=variant))
            g = MGraph(g.edges, latent=g.latent, nodes=g.nodes, name=f"{m} ({label})",
                       positions={n: p for n, p in pos.items() if n in g.nodes})
            out.append({"graph": g, "key": f"mero-{m}-{variant}", "family": m, "variant": variant,
                        "variant_label": label, "group": "Meropenem models (Nov 2026)", "title": MODEL_TITLES[m]})
    return out
