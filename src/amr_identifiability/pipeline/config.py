"""The study configuration: one TOML file describes a whole run.

    [study]       name, organism, seed, output folder
    [cascade]     upstream drugs, downstream drug, intermediate results, cascade-platform evidence
    [variables]   how each node is coded (age groups, ADI groups, periods, specimens, wards,
                  exposure-time convention), and what to do with a node the data lack
    [models]      graphs: built-in M1, M2, M3, the cascade-informed M1, and DAGitty files
    [analysis]    targets, alpha, permutations, bootstrap replicates and chunk size
    [sensitivity] lambda grid and prior for the self-masking tilt
    [[sites]]     one entry per site: a raw ARMD folder, a processed folder, or an analysis table
    [slurm]       partition, account, time, memory, CPUs, container image

Every choice is written into the run's manifest and the report's list of analysis decisions.
See docs/examples/study_template.toml and docs/USER_GUIDE.md, Section 14.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

try:
    import tomllib
except ImportError:  # Python 3.10
    import tomli as tomllib  # type: ignore[no-redef]

# Names in cascade-platform outputs (which pool sites with different drug vocabularies) mapped
# to the ARMD names used here
DEFAULT_ALIASES = {
    "co-trimoxazol": "trimethoprim/sulfamethoxazole",
    "cotrimoxazole": "trimethoprim/sulfamethoxazole",
    "trimeth-sulfamethoxazole": "trimethoprim/sulfamethoxazole",
    "ceftriaxon": "ceftriaxone",
    "cefotaxim": "cefotaxime",
    "ceftazidim": "ceftazidime",
    "cefuroxim": "cefuroxime",
    "cefalotin": "cephalothin",
}


@dataclass
class Site:
    name: str
    raw: str | None = None          # raw ARMD release (or ECUH extracts)
    processed: str | None = None    # a folder with ecoli_analysis_candidate.parquet
    table: str | None = None        # an analysis table (CSV or parquet) in the graph's naming


@dataclass
class Study:
    name: str = "study"
    organism: str = "ESCHERICHIA COLI"
    seed: int = 20261020
    output: str = "runs/study"
    # cascade
    upstream: list[str] = field(default_factory=lambda: ["ampicillin", "ceftriaxone", "ciprofloxacin", "trimethoprim/sulfamethoxazole"])
    downstream: str = "meropenem"
    intermediate: str = "nonresistant"
    evidence: str | None = None     # cascade platform validation_results.parquet
    evidence_rule: str = "ci_excludes_1"
    aliases: dict[str, str] = field(default_factory=dict)
    # variables
    age_cuts: list[float] = field(default_factory=lambda: [18, 45, 65, 75])
    adi_cuts: list[float] | str = "auto"
    period_breaks: list[int] = field(default_factory=lambda: [2015, 2016, 2017, 2020])   # ARMD panel changes
    specimens: list[str] = field(default_factory=lambda: ["Urine", "Blood", "Respiratory", "Other"])
    relative_days: str = "positive-before"
    absent: dict[str, str] = field(default_factory=dict)   # node -> "latent" when the data lack it
    # models
    models: list[str] = field(default_factory=lambda: ["M1", "M2", "M3", "M1-cascade"])
    reporting: list[str] = field(default_factory=list)   # "drug -> drug": the second released on the first's result
    model_files: list[str] = field(default_factory=list)
    # analysis
    targets: list[str] = field(default_factory=lambda: ["Yk"])
    alpha: float = 0.05
    permutations: int = 999
    bootstrap: int = 200
    replicate_chunk: int = 50
    one_per_patient: bool = True
    # sensitivity
    lambdas: list[float] = field(default_factory=lambda: [round(-2 + 0.25 * i, 2) for i in range(17)])
    prior: dict | None = None
    # sites and HPC
    sites: list[Site] = field(default_factory=list)
    slurm: dict = field(default_factory=dict)
    source: str = ""

    @property
    def out(self) -> Path:
        return Path(self.output)

    def site(self, name: str) -> Site:
        for s in self.sites:
            if s.name == name:
                return s
        raise KeyError(f"no site called {name}; the config has {[s.name for s in self.sites]}")

    def alias(self, drug: str) -> str:
        d = drug.strip().lower()
        return {**DEFAULT_ALIASES, **{k.lower(): v.lower() for k, v in self.aliases.items()}}.get(d, d)

    def as_dict(self) -> dict:
        d = asdict(self)
        d.pop("source", None)
        return d

    def digest(self) -> str:
        """A hash of every setting that affects results (not the site paths)."""
        d = self.as_dict()
        d["sites"] = [s["name"] for s in d["sites"]]
        d.pop("slurm", None)
        d.pop("output", None)
        return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]


def reporting_nodes(study) -> list[tuple[str, str]]:
    """The study's selective-reporting rules as upstream node pairs (Yi, Yj): edge Yi -> R_Yj."""
    from amr_identifiability.models import upstream_names

    nodes = dict(zip((study.alias(d) for d in study.upstream), upstream_names(len(study.upstream))))
    out = []
    for rule in study.reporting:
        a, sep, b = (x.strip() for x in rule.partition("->"))
        if not sep or study.alias(a) not in nodes or study.alias(b) not in nodes:
            raise ValueError(f'models.reporting: "{rule}" must be "upstream drug -> upstream drug" with drugs from cascade.upstream')
        out.append((nodes[study.alias(a)], nodes[study.alias(b)]))
    return out


def load(path: str | Path) -> Study:
    path = Path(path)
    raw = tomllib.loads(path.read_text())
    st, cas, var = raw.get("study", {}), raw.get("cascade", {}), raw.get("variables", {})
    mod, ana, sen = raw.get("models", {}), raw.get("analysis", {}), raw.get("sensitivity", {})
    base = path.parent
    rel = lambda p: None if p is None else str((base / p).resolve()) if not Path(p).is_absolute() else p  # noqa: E731
    sites = [Site(name=s["name"], raw=rel(s.get("raw")), processed=rel(s.get("processed")), table=rel(s.get("table")))
             for s in raw.get("sites", [])]
    for s in sites:
        if sum(x is not None for x in (s.raw, s.processed, s.table)) != 1:
            raise ValueError(f"site {s.name}: give exactly one of raw, processed or table")
    study = Study(sites=sites, slurm=raw.get("slurm", {}), source=str(path.resolve()))
    for key, section in (("name", st), ("organism", st), ("seed", st)):
        if key in section:
            setattr(study, key, section[key])
    if "output" in st:
        study.output = rel(st["output"])
    for key in ("upstream", "downstream", "intermediate", "evidence_rule", "aliases"):
        if key in cas:
            setattr(study, key, cas[key])
    if "evidence" in cas:
        study.evidence = rel(cas["evidence"])
    for key in ("age_cuts", "adi_cuts", "period_breaks", "specimens", "relative_days", "absent"):
        if key in var:
            setattr(study, key, var[key])
    if "use" in mod:
        study.models = list(mod["use"])
    if "reporting" in mod:
        study.reporting = list(mod["reporting"])
        reporting_nodes(study)   # check the drug names now
    study.model_files = [rel(f) for f in mod.get("files", [])]
    for key in ("targets", "alpha", "permutations", "bootstrap", "replicate_chunk", "one_per_patient"):
        if key in ana:
            setattr(study, key, ana[key])
    if "lambdas" in sen:
        study.lambdas = [float(v) for v in sen["lambdas"]]
    if "prior" in sen:
        study.prior = sen["prior"]
    if study.intermediate not in ("nonresistant", "missing"):
        raise ValueError('cascade.intermediate must be "nonresistant" or "missing"')
    if study.relative_days not in ("positive-before", "negative-before"):
        raise ValueError('variables.relative_days must be "positive-before" or "negative-before"')
    if 0 not in [float(v) for v in study.lambdas]:
        study.lambdas = sorted(set(study.lambdas) | {0.0})
    return study
