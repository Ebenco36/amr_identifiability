"""Measurement design for the cascade models: what would make a hospital's prevalence identified?

For each hospital, graph revision and model, every combination of up to `max_size` strategies is
checked, cheapest first, and the minimal identifying plans are reported (design.structural_design
and design.cheapest, with the gated formula's d-separations as the verdict; the general engine can
confirm the plans it finds). Two kinds of strategy:

    measurement   obtain nursing-facility history (N), unmeasured at ECUH and UTSW:
                    "N for every episode"           N becomes fully observed
                    "N where recorded, gaps kept"   N becomes partly observed (R_N, N*), its gaps
                                                    driven by hospital and year, like the other
                                                    covariates (an assumption)
    statement     a laboratory or data-provenance statement that rules arrows out:
                    "N not used in target testing"            no N -> R_target
                    "N not used in upstream testing"          no N -> R_Yj
                    and, under the revisions the graph tests asked for, the arrow groups those
                    revisions added (context -> covariate gaps, a shared cause of the gaps, ...)

Costs are relative placeholders (a statement is cheaper than a data request); pass your own.
Identification is in principle: a partly observed N recorded for 10% of episodes identifies the
target but leaves few complete records, so precision is a separate question (the report shows the
recorded share where the input is given). No records are used.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from amr_identifiability.amr import meropenem as M
from amr_identifiability.amr import meropenem_estimation as E
from amr_identifiability.amr.family import MEROPENEM, Family
from mgraph_explorer.design.measurement import Strategy, cheapest, structural_design

DEFAULT_COSTS = {
    "N for every episode": 3.0,
    "N where recorded, gaps kept": 1.0,
    "N not used in target testing": 0.5,
    "N not used in upstream testing": 0.5,
    "covariate gaps not driven by the context": 1.0,
    "no shared cause of the covariate gaps": 1.0,
    "covariates do not drive each other's gaps": 1.0,
    "no shared cause of the drug results' gaps": 1.0,
    "upstream results do not drive each other's reporting": 1.0,
}


def strategies(site: str, revision: str = "drafted", family: Family = MEROPENEM,
               costs: Mapping[str, float] | None = None) -> list[Strategy]:
    """The strategies that change this hospital's graph under this revision (none that would not)."""
    cost = {**DEFAULT_COSTS, **(costs or {})}
    graph = M.build("M1", site=site, add=E.REVISIONS[revision](site, family), family=family)
    edges = set(graph.edges)
    out = []
    if "N" in graph.latent:
        out.append(Strategy("N for every episode", cost["N for every episode"], measure=("N",),
                            note="obtain nursing-facility history for every episode"))
        out.append(Strategy("N where recorded, gaps kept", cost["N where recorded, gaps kept"], measure=("N",),
                            add=(("N", "N_star"), ("R_N", "N_star"), ("I", "R_N"), ("T", "R_N")),
                            note="use nursing-facility history where it is recorded; its gaps depend on hospital and year"))
    target_arrow = (("N", family.r_target),)
    upstream_arrows = tuple(("N", f"R_{y}") for y in family.upstream_nodes)
    out.append(Strategy("N not used in target testing", cost["N not used in target testing"], remove=target_arrow,
                        note="the laboratory confirms nursing history plays no part in testing or reporting the target"))
    out.append(Strategy("N not used in upstream testing", cost["N not used in upstream testing"], remove=upstream_arrows,
                        note="the laboratory confirms nursing history plays no part in testing the upstream drugs"))
    revised = set(E.REVISIONS[revision](site, family))
    cov = ("B", "C", "D", "W")
    groups = {
        "covariate gaps not driven by the context": {(c, r) for c, r in revised if r in E.COVARIATE_INDICATORS and not c.startswith("U")
                                                     and c not in cov},
        "no shared cause of the covariate gaps": {(u, r) for u, r in revised if u == "UR" and r in E.COVARIATE_INDICATORS},
        "covariates do not drive each other's gaps": {(a, r) for a, r in revised if a in cov and r in E.COVARIATE_INDICATORS},
        "no shared cause of the drug results' gaps": {(u, r) for u, r in revised if u == "UR" and r[2:] in family.nodes},
        "upstream results do not drive each other's reporting": {(a, r) for a, r in revised if a in family.upstream_nodes
                                                                  and r[2:] in family.upstream_nodes},
    }
    for name, arrows in groups.items():
        if arrows:
            out.append(Strategy(name, cost[name], remove=tuple(sorted(arrows))))
    return [s for s in out if not s.remove or set(s.remove) & edges or s.measure]


@dataclass
class DesignRow:
    site: str
    revision: str
    model: str
    status_quo: bool
    plans: list            # minimal identifying plans: (strategies, cost)
    fails: str             # the status quo's failing conditions


def design(sites: Sequence[str] = ("ecuh", "utsw", "stanford"), revisions: Sequence[str] = tuple(E.REVISIONS),
           models: Sequence[str] = M.MODELS, family: Family = MEROPENEM, max_size: int = 4,
           costs: Mapping[str, float] | None = None, covariate_weights: str = "history") -> list[DesignRow]:
    rows = []
    for rev in revisions:
        for site in sites:
            strat = strategies(site, rev, family, costs)
            for model in models:
                base = M.build(model, site=site, add=E.REVISIONS[rev](site, family), family=family)

                def verdict(g, model=model):
                    r = M.gated_check(g, model, M.adjustment(model), covariate_weights, family)
                    return {"recoverable": r.recovered, "method": "gated formula" if r.recovered else None, "text": r.formula,
                            "reason": "; ".join(k for k, ok in r.conditions.items() if not ok)}

                opts = structural_design(base, [family.target_node], strat, max_size=max_size, verdict=verdict)
                quo = opts[0]
                plans = [] if quo.recoverable else [(o.strategies, o.cost) for o in cheapest(opts)]
                rows.append(DesignRow(site, rev, model, bool(quo.recoverable), plans, quo.reason))
    return rows


def confirm_with_engine(rows: Sequence[DesignRow], family: Family = MEROPENEM, costs=None, time_limit: float = 600.0) -> list[dict]:
    """The general engine's verdict on the cheapest plan of each row (any formula, not only the gated
    one). Slow on these graphs: an HPC job. A search that runs out of time is "no verdict"."""
    from mgraph_explorer.design.measurement import apply
    from mgraph_explorer.identification.engine import recover

    out = []
    for r in rows:
        if r.status_quo or not r.plans:
            continue
        names = set(r.plans[0][0])
        strat = [s for s in strategies(r.site, r.revision, family, costs) if s.name in names]
        g = apply(M.build(r.model, site=r.site, add=E.REVISIONS[r.revision](r.site, family), family=family), strat)
        v = recover(g, [family.target_node], time_limit=time_limit)
        out.append({"site": r.site, "revision": r.revision, "model": r.model, "plan": " + ".join(r.plans[0][0]),
                    "engine": {True: "identified", False: "not identified", None: "no verdict"}[v["recoverable"]],
                    "method": v.get("method") or ""})
    return out


def table(rows: Sequence[DesignRow]):
    import pandas as pd

    return pd.DataFrame([{"site": r.site, "revision": r.revision, "model": r.model, "identified now": r.status_quo,
                          "cheapest plans": "; ".join(f"{' + '.join(p)} (cost {c:g})" for p, c in r.plans) if r.plans
                          else ("-" if r.status_quo else "none within the strategies"),
                          "fails now": r.fails} for r in rows])


def write_report(rows: Sequence[DesignRow], out_dir, family: Family = MEROPENEM, recorded_n: Mapping[str, float] | None = None,
                 costs: Mapping[str, float] | None = None, engine_rows: Sequence[dict] = (), stamp: str | None = None):
    from pathlib import Path

    import pandas as pd

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t = table(rows)
    t.to_csv(out / "design.csv", index=False)
    cost = {**DEFAULT_COSTS, **(costs or {})}
    def md(frame):
        head = list(frame.columns)
        return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
                         + ["| " + " | ".join(str(v) for v in r) + " |" for r in frame.itertuples(index=False)])
    L = [f"# Measurement design: what would make {family.target} prevalence identified?", "",
         "For each hospital, graph revision and model: is the gated formula verified now, and if not, the cheapest combinations "
         "of measurements and laboratory statements that would verify it (minimal plans: none contains a cheaper working plan). "
         "Graphs only; no records. Costs are relative placeholders.", "", *([stamp, ""] if stamp else []),
         "## Strategies", "", "| Strategy | Cost | What it changes |", "|---|---|---|"]
    seen = {}
    for site in sorted({r.site for r in rows}):
        for rev in sorted({r.revision for r in rows}):
            for s in strategies(site, rev, family, costs):
                seen.setdefault(s.name, s)
    for name, s in seen.items():
        change = ("measures " + ", ".join(s.measure) if s.measure else "") + ("; " if s.measure and (s.remove or s.add) else "")
        change += (f"removes {len(s.remove)} arrow(s)" if s.remove else "") + (f"adds {', '.join(a + ' -> ' + b for a, b in s.add)}" if s.add else "")
        note = (s.note[0].upper() + s.note[1:]) if s.note else ""
        L.append(f"| {name} | {cost[name]:g} | {change[0].upper() + change[1:]}{'. ' + note if note else ''} |")
    if recorded_n:
        L += ["", "Nursing-facility history is recorded for " + ", ".join(f"{100 * v:.1f}% of eligible episodes at {k}" for k, v in recorded_n.items())
              + ". Where it is rare, a plan that uses N where recorded identifies the target but leaves few complete records.", ""]
    for rev in [r for r in E.REVISIONS if r in {x.revision for x in rows}]:
        L += ["", f"## Revision: {E.REVISION_NAMES[rev]}", "", md(t[t["revision"] == rev].drop(columns=["revision", "fails now"]))]
    if engine_rows:
        L += ["", "## The general engine on the cheapest plans", "", md(pd.DataFrame(engine_rows)), "",
              "\"no verdict\" means the search ran out of time; it says nothing about identification."]
    (out / "design.md").write_text("\n".join(L) + "\n")
    return out / "design.md"
