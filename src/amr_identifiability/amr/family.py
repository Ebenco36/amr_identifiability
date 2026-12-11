"""A cascade family: one downstream (target) drug and the upstream drugs whose results may gate its
reporting. The meropenem models (amr.meropenem) are the family

    target meropenem, upstream ceftriaxone, cefazolin, cefepime, ceftazidime

and every function there takes `family=` to build the same six models (M_base ... M4) for any
other target and upstream set. Node names are "Y" + a short code: the meropenem family keeps its
historical names (YM, YCTX, YCFZ, YFEP, YCAZ), so its graphs, formulas and reports are unchanged.

A family also carries the context variables left out at each hospital (`drop`), with the reason
for each. A dropped variable is removed from that hospital's graphs and from every adjustment,
which assumes it affects neither the results nor their testing given the rest: the reason is
printed in every report. The analysis configuration (amr.analysis_config) sets them; for
example nursing-facility history, recorded for very few episodes at ECUH and UTSW.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

# Short codes, mostly the usual laboratory abbreviations. Ceftriaxone keeps CTX and meropenem M (the
# names the meropenem models were drafted with), so cefotaxime is FOT.
CODES = {
    "amikacin": "AMK", "amoxicillin/clavulanic acid": "AMC", "ampicillin": "AMP", "ampicillin/sulbactam": "SAM",
    "aztreonam": "ATM", "cefazolin": "CFZ", "cefepime": "FEP", "cefiderocol": "FDC", "cefotaxime": "FOT",
    "cefotetan": "CTT", "cefoxitin": "FOX", "cefpodoxime": "CPD", "ceftazidime": "CAZ", "ceftazidime/avibactam": "CZA",
    "ceftolozane/tazobactam": "TOL", "ceftriaxone": "CTX", "cefuroxime": "CXM", "cephalothin": "CEF",
    "ciprofloxacin": "CIP", "colistin": "CST", "doripenem": "DOR", "doxycycline": "DOX", "eravacycline": "ERV",
    "ertapenem": "ETP", "fosfomycin": "FOS", "gatifloxacin": "GAT", "gentamicin": "GEN", "imipenem": "IPM",
    "imipenem/relebactam": "IMR", "levofloxacin": "LVX", "meropenem": "M", "meropenem/vaborbactam": "MEV",
    "minocycline": "MIN", "moxifloxacin": "MXF", "nitrofurantoin": "NIT", "piperacillin": "PIP",
    "piperacillin/tazobactam": "TZP", "tetracycline": "TCY", "ticarcillin/clavulanic acid": "TIM",
    "tigecycline": "TGC", "tobramycin": "TOB", "trimethoprim/sulfamethoxazole": "SXT",
}


# context variables a hospital's analysis can leave out; hospital (I) and year (T) define the design
DROPPABLE = ("S", "G", "A", "H", "N", "B", "D", "W", "C")
SITE_NAMES = ("stanford", "ecuh", "utsw")


def field_name(drug: str) -> str:
    """The drug's column stem in the recovery input (as amr.recovery_export writes it)."""
    return re.sub(r"[^a-z0-9]+", "_", drug.lower()).strip("_")


def drug_name(field_or_name: str) -> str:
    """The antibiotic's name from its name or its column stem."""
    if field_or_name in CODES:
        return field_or_name
    for name in CODES:
        if field_name(name) == field_or_name:
            return name
    raise ValueError(f"unknown antibiotic {field_or_name!r}")


def node(drug: str) -> str:
    return "Y" + CODES[drug_name(drug)]


@dataclass(frozen=True)
class Family:
    target: str                      # antibiotic names
    upstream: tuple[str, ...]
    drop: tuple[tuple[str, str, str], ...] = ()     # (hospital, context variable, reason)

    def __post_init__(self):
        object.__setattr__(self, "target", drug_name(self.target))
        object.__setattr__(self, "upstream", tuple(drug_name(u) for u in self.upstream))
        if not self.upstream:
            raise ValueError("a family needs at least one upstream drug")
        if self.target in self.upstream or len(set(self.upstream)) != len(self.upstream):
            raise ValueError("the upstream drugs must be distinct and differ from the target")
        drop = tuple(sorted({(str(s), str(v), str(r)) for s, v, r in self.drop}))
        for site, var, _ in drop:
            if site not in SITE_NAMES:
                raise ValueError(f"drop: unknown hospital {site!r}; choose from {', '.join(SITE_NAMES)}")
            if var not in DROPPABLE:
                raise ValueError(f"drop: {var!r} cannot be left out; choose from {', '.join(DROPPABLE)} (I and T define the design)")
        if len({(s, v) for s, v, _ in drop}) != len(drop):
            raise ValueError("drop: one variable is given two reasons at the same hospital")
        object.__setattr__(self, "drop", drop)

    def dropped(self, site: str | None) -> frozenset:
        """The context variables left out at this hospital (none for the graph with no hospital)."""
        return frozenset(v for s, v, _ in self.drop if s == site)

    def with_drop(self, entries) -> "Family":
        """The same drugs with these (hospital, variable, reason) entries left out."""
        return replace(self, drop=tuple(entries))

    def same_drugs(self, other: "Family") -> bool:
        return self.target == other.target and self.upstream == other.upstream

    @property
    def target_node(self) -> str:
        return node(self.target)

    @property
    def upstream_nodes(self) -> tuple[str, ...]:
        return tuple(node(u) for u in self.upstream)

    @property
    def nodes(self) -> tuple[str, ...]:
        return (*self.upstream_nodes, self.target_node)

    @property
    def r_target(self) -> str:
        return f"R_{self.target_node}"

    @property
    def restriction(self) -> tuple[tuple[str, str], ...]:
        """The restricted model drops N -> R_target (see amr.meropenem.RESTRICTION)."""
        return (("N", self.r_target),)

    @property
    def target_field(self) -> str:
        return field_name(self.target)

    @property
    def upstream_fields(self) -> dict[str, str]:
        return {node(u): field_name(u) for u in self.upstream}

    @property
    def fields(self) -> tuple[str, ...]:
        return (*self.upstream_fields.values(), self.target_field)

    @property
    def slug(self) -> str:
        return self.target_field

    @property
    def labels(self) -> dict[str, str]:
        return {node(d): f"{d[0].upper()}{d[1:]}: underlying susceptibility" for d in (*self.upstream, self.target)}

    def describe(self) -> str:
        left = "; ".join(f"{v} left out at {s}" for s, v, _ in self.drop)
        return f"{self.target} <- {', '.join(self.upstream)}" + (f" ({left})" if left else "")


MEROPENEM = Family("meropenem", ("ceftriaxone", "cefazolin", "cefepime", "ceftazidime"))
