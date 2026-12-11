"""Evidence from the AMR cascade platform, used as prior structure for the m-graph.

The cascade platform estimates, for each pair of drugs, how much an upstream result changes
whether the downstream drug is tested (the escalation ratio), with permutation, bootstrap and
cross-site checks (validation_results.parquet). In the m-graph that is the arrow Yj -> R_Yk.

    evidence = load_evidence(path, study)       # one row per upstream drug of the study
    graph = cascade_informed(build_model("M1", 4), evidence, study)

The cascade-informed graph keeps Yj -> R_Yk only for upstream drugs whose escalation-ratio
interval excludes 1. Removing an arrow is an assumption that the data can check: the graph
then implies Yj _||_ R_Yk given the other parents, a claim tested in layer 1. Keeping every
arrow (M1 itself) is always safe, so both graphs are analysed side by side.
"""

from __future__ import annotations

from mgraph_explorer.graph.mgraph import MGraph
from amr_identifiability.models import upstream_names

COLUMNS = ("upstream_antibiotic", "downstream_antibiotic", "cascade_direction", "observed_escalation_ratio",
           "bootstrap_er_ci_lower", "bootstrap_er_ci_upper", "permutation_fdr_q_value", "site_replication_n",
           "site_direction_agreement_rate", "validation_status")


def load_evidence(path, study) -> list[dict]:
    """The platform's evidence for each upstream drug of the study (None fields when absent)."""
    import pandas as pd

    v = pd.read_parquet(path)
    missing = [c for c in ("upstream_antibiotic", "downstream_antibiotic", "observed_escalation_ratio") if c not in v]
    if missing:
        raise ValueError(f"{path}: not a cascade-platform validation table (missing {missing})")
    v = v.assign(_up=v["upstream_antibiotic"].map(study.alias), _down=v["downstream_antibiotic"].map(study.alias))
    down = study.alias(study.downstream)
    out = []
    for label, drug in zip(upstream_names(len(study.upstream)), study.upstream):
        rows = v[(v["_up"] == study.alias(drug)) & (v["_down"] == down)]
        rec = {"node": label, "drug": drug, "downstream": study.downstream, "found": bool(len(rows))}
        if len(rows):
            r = rows.iloc[0]
            for c in COLUMNS[2:]:
                if c in rows:
                    val = r[c]
                    rec[c] = None if pd.isna(val) else (val.item() if hasattr(val, "item") else val)
        rec["supported"] = supported(rec, study.evidence_rule)
        out.append(rec)
    return out


def supported(rec: dict, rule: str = "ci_excludes_1") -> bool | None:
    """Whether the evidence supports an effect of the upstream result on downstream testing."""
    if not rec.get("found"):
        return None
    lo, hi = rec.get("bootstrap_er_ci_lower"), rec.get("bootstrap_er_ci_upper")
    if rule == "ci_excludes_1":
        if lo is None or hi is None:
            return None
        return bool(lo > 1 or hi < 1)
    if rule == "fdr":
        q = rec.get("permutation_fdr_q_value")
        return None if q is None else bool(q < 0.05)
    raise ValueError(f"unknown evidence rule {rule!r} (use ci_excludes_1 or fdr)")


def cascade_informed(graph: MGraph, evidence: list[dict], name: str = "M1-cascade") -> MGraph:
    """The graph without Yj -> R_Yk for upstream drugs whose evidence does not support it.
    Drugs without evidence keep their arrow."""
    remove = [(e["node"], "R_Yk") for e in evidence if e.get("supported") is False and (e["node"], "R_Yk") in graph.edges]
    return graph.with_changes(remove=remove, name=name)
