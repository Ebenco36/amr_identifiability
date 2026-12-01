"""A study: data, an m-graph, and an explicit map between graph nodes and data columns.

    from amr_identifiability import Study

    study = Study(
        data="hospital.csv",
        graph="graph.txt",
        target="Y",
        columns={
            "Y": {"column": "meropenem_result", "values": {"S": 0, "I": 0, "R": 1},
                  "eligible": "meropenem_eligible"},
            "X": "age_group",
            "D": {"column": "deprivation_index", "bins": [20, 40, 60, 80], "missing_values": [-9]},
        },
        cluster="patient_id",
        keys=["patient_id", "order_id"],
    )
    print(study.check())           # every problem at once; nothing has been analysed
    study.identify()               # then the usual MissingDataModel steps
    study.bound()

or, from one file (TOML or JSON; see docs/examples/airquality_study.toml):

    study = Study.from_file("study.toml")

Rules that keep a study safe:

- Every observed graph node must be mapped, have a column of the same name, or be listed as
  `unmeasured`. A misspelled column is an error, never a silently latent node.
- Nothing is imputed. A value is missing when it is empty, one of `missing_values`, or flagged by
  an `indicator` column. An indicator that disagrees with the values is an error.
- `eligible` marks rows where a variable does not apply. That is a third state, kept apart from
  both a recorded value and a missing one. For the target, those rows leave the population.
- `values` recodes categories, and a value it does not list is an error.
"""

from __future__ import annotations

import difflib
import json
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from amr_identifiability.mgraph import PROXY_SUFFIX, R_PREFIX, MGraph

DEFAULT_MISSING = ("", "NA", "N/A", "NaN", "nan", "null", "NULL", "None")
NOT_APPLICABLE = "not_applicable"
_SENTINELS = {-9.0, -99.0, -999.0, 999.0, 9999.0}


class StudyError(ValueError):
    """The study's data, graph or column map cannot be used as specified."""


# ---------------------------------------------------------------------- one variable


@dataclass(frozen=True)
class Variable:
    """How one graph node is read from the data.

    column         the data column
    missing_values values meaning missing, on top of the map's defaults
    indicator      a column that flags missingness; `missing_when` is its value for "missing"
                   (use 0 for an "available" flag)
    eligible       a column saying whether the variable applies; `eligible_when` is its "yes" value
    values         recoding of categories, for example {"S": 0, "I": 0, "R": 1}
    bins           discretisation: a number of quantile bins or a list of cut points
    label          a readable name for reports
    """

    node: str
    column: str
    missing_values: tuple = ()
    indicator: str | None = None
    missing_when: object = 1
    eligible: str | None = None
    eligible_when: object = 1
    values: Mapping | None = None
    bins: object = None
    label: str | None = None

    @classmethod
    def from_spec(cls, node: str, spec) -> "Variable":
        if isinstance(spec, Variable):
            return spec
        if isinstance(spec, str):
            return cls(node, spec)
        if not isinstance(spec, Mapping):
            raise StudyError(f"{node}: give a column name or a table of options, not {type(spec).__name__}")
        allowed = {f.name for f in fields(cls)} - {"node"}
        unknown = sorted(set(spec) - allowed)
        if unknown:
            raise StudyError(f"{node}: unknown option {', '.join(unknown)}; allowed: {', '.join(sorted(allowed))}")
        if "column" not in spec:
            raise StudyError(f"{node}: the option `column` is required")
        args = dict(spec)
        if "missing_values" in args:
            args["missing_values"] = tuple(args["missing_values"])
        return cls(node, **args)

    def to_dict(self) -> dict:
        out = {"column": self.column}
        for f in fields(self):
            if f.name in ("node", "column"):
                continue
            value = getattr(self, f.name)
            if value != f.default:
                out[f.name] = list(value) if isinstance(value, tuple) else value
        return out


# ---------------------------------------------------------------------- validation report


@dataclass
class ValidationReport:
    """Everything wrong with a study, collected rather than stopping at the first problem."""

    errors: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    variables: list = field(default_factory=list)   # one dict per node
    n_rows: int = 0
    n_excluded: int = 0

    @property
    def ok(self) -> bool:
        return not self.errors

    def raise_for_errors(self) -> "ValidationReport":
        if self.errors:
            raise StudyError(f"{len(self.errors)} problem(s) in the study:\n- " + "\n- ".join(self.errors))
        return self

    def to_frame(self):
        import pandas as pd

        return pd.DataFrame(self.variables)

    def __str__(self) -> str:
        head = "Study is valid" if self.ok else f"Study has {len(self.errors)} error(s)"
        lines = [f"{head}: {self.n_rows:,} rows" + (f", {self.n_excluded:,} outside the target's eligible population" if self.n_excluded else "")]
        if self.variables:
            lines += ["", f"{'node':<12}{'column':<28}{'role':<22}{'missing':>9}{'n/a':>8}{'levels':>8}"]
            for v in self.variables:
                lines.append(f"{v['node']:<12}{str(v['column']):<28}{v['role']:<22}{v['missing']:>9,}{v['not_applicable']:>8,}{v['levels']:>8}")
        for title, items in (("Errors", self.errors), ("Warnings", self.warnings)):
            if items:
                lines += ["", f"{title}:"] + [f"- {x}" for x in items]
        return "\n".join(lines)


# ---------------------------------------------------------------------- the map


class ColumnMap:
    """Graph node -> data column, with the rules for reading each variable."""

    def __init__(self, variables: Mapping | None = None, unmeasured: Sequence[str] = (),
                 missing_values: Sequence = DEFAULT_MISSING):
        self.variables = {node: Variable.from_spec(node, spec) for node, spec in (variables or {}).items()}
        self.unmeasured = tuple(unmeasured)
        self.missing_values = tuple(missing_values)
        both = sorted(set(self.variables) & set(self.unmeasured))
        if both:
            raise StudyError(f"{', '.join(both)}: listed both as mapped and as unmeasured")

    @classmethod
    def coerce(cls, obj) -> "ColumnMap":
        if obj is None:
            return cls()
        if isinstance(obj, cls):
            return obj
        if isinstance(obj, (str, Path)):
            return cls.from_file(obj)
        if isinstance(obj, Mapping):
            return cls(obj)
        raise StudyError(f"cannot read a column map from {type(obj).__name__}")

    @classmethod
    def from_file(cls, path) -> "ColumnMap":
        raw = _read_config(path)
        section = raw.get("variables", raw)
        return cls(section, unmeasured=raw.get("unmeasured", ()), missing_values=raw.get("missing_values", DEFAULT_MISSING))

    def to_dict(self) -> dict:
        return {"variables": {n: v.to_dict() for n, v in self.variables.items()}, "unmeasured": list(self.unmeasured),
                "missing_values": list(self.missing_values)}

    def resolve(self, node: str, data) -> Variable | None:
        """A node's variable: its map entry, or a column of the same name."""
        if node in self.variables:
            return self.variables[node]
        return Variable(node, node) if node in data.columns else None

    def analysis_graph(self, graph: MGraph) -> MGraph:
        """The graph with `unmeasured` nodes latent."""
        missing = sorted(set(self.unmeasured) - set(graph.nodes))
        if missing:
            raise StudyError(f"unmeasured nodes not in the graph: {', '.join(missing)}")
        partial = sorted(set(self.unmeasured) & graph.partially_observed)
        if partial:
            raise StudyError(f"{', '.join(partial)}: has a missingness indicator in the graph, so it cannot also be unmeasured; "
                             "remove its indicator and proxy from the graph")
        return graph.with_changes(latent=self.unmeasured) if self.unmeasured else graph

    def population(self, data, target: str | None) -> np.ndarray:
        """Rows where the target applies."""
        if target is None or target not in self.variables or self.variables[target].eligible is None:
            return np.ones(len(data), dtype=bool)
        return self.extract(data, target)[1]

    # ------------------------------------------------------------------ reading one variable

    def _missing_mask(self, series, extra) -> np.ndarray:
        import pandas as pd

        mask = series.isna().to_numpy().copy()
        tokens = [*self.missing_values, *extra]
        text = {str(t).strip() for t in tokens}
        if pd.api.types.is_numeric_dtype(series):
            numbers = []
            for t in tokens:
                try:
                    numbers.append(float(t))
                except (TypeError, ValueError):
                    pass
            numbers = [x for x in numbers if not np.isnan(x)]
            if numbers:
                mask |= series.isin(numbers).to_numpy()
        else:
            mask |= series.astype("string").str.strip().isin(text).fillna(False).to_numpy(bool)
        return mask

    def extract(self, data, node: str):
        """(values with NaN where missing, applicable flags, problems) for one node. Nothing is filled in."""
        import pandas as pd

        var = self.resolve(node, data)
        problems = []
        if var is None:
            raise StudyError(f"{node}: no column")
        for role, col in (("column", var.column), ("indicator", var.indicator), ("eligible", var.eligible)):
            if col is not None and col not in data.columns:
                near = difflib.get_close_matches(str(col), [str(c) for c in data.columns], n=1, cutoff=0.6)
                hint = f" (did you mean {near[0]!r}?)" if near else ""
                problems.append(f"{node}: {role} {col!r} is not in the data{hint}")
        if problems:
            return None, None, problems
        raw = data[var.column]
        applicable = np.ones(len(data), dtype=bool)
        if var.eligible is not None:
            flag = data[var.eligible]
            bad = flag.isna().to_numpy()
            yes = _equals(flag, var.eligible_when)
            levels = set(pd.unique(flag.dropna()))
            if len(levels) > 2:
                problems.append(f"{node}: eligibility column {var.eligible!r} has more than two values")
            if bad.any():
                problems.append(f"{node}: eligibility column {var.eligible!r} is empty in {int(bad.sum()):,} rows")
            applicable = yes & ~bad
        missing = self._missing_mask(raw, var.missing_values)
        if var.eligible is not None and (~applicable & ~missing).any():
            problems.append(f"{node}: {int((~applicable & ~missing).sum()):,} rows are not eligible but have a value")
        if var.indicator is not None:
            flag = data[var.indicator]
            says_missing = _equals(flag, var.missing_when)
            usable = applicable & flag.notna().to_numpy()
            if (applicable & flag.isna().to_numpy()).any():
                problems.append(f"{node}: indicator {var.indicator!r} is empty in {int((applicable & flag.isna().to_numpy()).sum()):,} eligible rows")
            if len(set(pd.unique(flag.dropna()))) > 2:
                problems.append(f"{node}: indicator {var.indicator!r} has more than two values")
            disagree = usable & (says_missing != missing)
            if disagree.any():
                problems.append(f"{node}: indicator {var.indicator!r} disagrees with the values in {int(disagree.sum()):,} rows "
                                f"(is `missing_when` = {var.missing_when!r} right?)")
        values = raw.where(~missing)
        if var.values is not None:
            table = {str(k): v for k, v in var.values.items()}
            as_text = values.dropna().map(_label)
            unknown = sorted(set(as_text) - set(table))
            if unknown:
                problems.append(f"{node}: values not listed in `values`: {', '.join(unknown[:8])}")
            else:
                coded = pd.Series(np.nan, index=values.index, dtype=object)
                coded.loc[as_text.index] = as_text.map(table)
                values = pd.to_numeric(coded) if all(isinstance(v, (int, float)) for v in table.values()) else coded
        if var.bins is not None:
            from amr_identifiability.variables import discretise

            numeric = pd.to_numeric(values, errors="coerce")
            if (numeric.isna() & values.notna()).any():
                problems.append(f"{node}: `bins` needs numeric values")
            else:
                values = discretise(pd.DataFrame({node: numeric}), {node: var.bins})[0][node]
        return values, applicable, problems

    # ------------------------------------------------------------------ the whole table

    def validate(self, data, graph: MGraph, target: str | None = None, keep: Sequence[str] = (), keys: Sequence[str] = (),
                 max_levels: int | None = 20) -> ValidationReport:
        report = ValidationReport(n_rows=len(data))
        for name, cols in (("keep", keep), ("keys", keys)):
            absent = [c for c in cols if c not in data.columns]
            if absent:
                report.errors.append(f"{name}: not in the data: {', '.join(map(str, absent))}")
        if keys and not [c for c in keys if c not in data.columns]:
            dup = int(data.duplicated(list(keys)).sum())
            if dup:
                report.errors.append(f"{dup:,} rows repeat the key ({', '.join(keys)})")
        for node in sorted(self.variables):
            if node not in graph.nodes:
                near = difflib.get_close_matches(node, sorted(graph.nodes), n=1, cutoff=0.6)
                hint = f" (did you mean {near[0]!r}?)" if near else ""
                report.errors.append(f"{node}: not a node of the graph{hint}")
            elif node in graph.indicators or node in graph.proxies:
                report.errors.append(f"{node}: indicators and proxies are derived; map {node.removeprefix(R_PREFIX).removesuffix(PROXY_SUFFIX)} instead")
        taken: dict[str, str] = {}
        for node, var in self.variables.items():
            if var.column in taken:
                report.errors.append(f"column {var.column!r} is mapped to both {taken[var.column]} and {node}")
            taken[var.column] = node
        try:
            analysis = self.analysis_graph(graph)
        except StudyError as exc:
            report.errors.append(str(exc))
            return report
        if target is not None:
            if target not in analysis.nodes:
                report.errors.append(f"the target {target} is not a node of the graph")
            elif target in analysis.latent:
                report.errors.append(f"the target {target} is latent or unmeasured")
        for node in sorted(set(self.variables) & analysis.latent):
            if node not in self.unmeasured:
                report.warnings.append(f"{node} is latent in this graph, so column {self.variables[node].column!r} is not used")
        observed = sorted(analysis.fully_observed | analysis.partially_observed)
        population = np.ones(len(data), dtype=bool)
        extracted = {}
        for node in observed:
            if self.resolve(node, data) is None:
                near = difflib.get_close_matches(node, [str(c) for c in data.columns], n=1, cutoff=0.6)
                hint = f" (closest column: {near[0]!r})" if near else ""
                report.errors.append(f"{node}: graph node has no column{hint}; map it, or list it as unmeasured to treat it as latent")
                continue
            values, applicable, problems = self.extract(data, node)
            report.errors += problems
            if values is None:
                continue
            extracted[node] = (values, applicable)
            if node == target:
                population = applicable
        report.n_excluded = int((~population).sum())
        for node, (values, applicable) in extracted.items():
            var = self.resolve(node, data)
            inside = population & applicable
            missing = int(values[inside].isna().sum())
            not_applicable = int((population & ~applicable).sum())
            levels = int(values[inside].nunique(dropna=True))
            partial = node in analysis.partially_observed
            report.variables.append({"node": node, "column": var.column, "role": "partially observed" if partial else "fully observed",
                                     "missing": missing, "not_applicable": not_applicable, "levels": levels})
            if not partial and missing:
                report.errors.append(f"{node}: {missing:,} missing values, but the graph treats it as fully observed; "
                                     f"add R_{node} to the graph, or restrict the population and say so")
            if partial and not missing:
                report.warnings.append(f"{node}: has an indicator in the graph but nothing is missing")
            if max_levels is not None and levels > max_levels:
                report.errors.append(f"{node}: {levels} distinct values (limit {max_levels}); add `bins` to discretise it")
            if levels <= 1:
                report.warnings.append(f"{node}: has {levels} distinct value(s)")
            numeric = _numeric_values(values[inside])
            hits = sorted(_SENTINELS & numeric)
            if hits and var.bins is None and var.values is None:
                report.warnings.append(f"{node}: contains {', '.join(f'{x:g}' for x in hits)}, which may be missing-value codes; "
                                       "if so, list them in `missing_values`")
        return report

    def apply(self, data, graph: MGraph, target: str | None = None, keep: Sequence[str] = ()):
        """The table in graph names: NaN where missing, `not_applicable` where a variable does not apply,
        restricted to the target's eligible rows. Call validate first; this refuses an invalid map."""
        import pandas as pd

        analysis = self.analysis_graph(graph)
        out, population = {}, np.ones(len(data), dtype=bool)
        for node in sorted(analysis.fully_observed | analysis.partially_observed):
            values, applicable, problems = self.extract(data, node)
            if problems:
                raise StudyError("; ".join(problems))
            if node == target:
                population = applicable
            elif not applicable.all():
                values = values.astype(object).where(applicable, NOT_APPLICABLE)
            out[node] = values.reset_index(drop=True)
        frame = pd.DataFrame(out)
        for c in keep:
            if c not in frame:
                frame[c] = data[c].to_numpy()
        return frame[population].reset_index(drop=True)


def _label(x) -> str:
    """A value as text, with 1.0 and 1 the same."""
    if isinstance(x, (float, np.floating)) and float(x).is_integer():
        return str(int(x))
    return str(x).strip()


def _equals(series, value) -> np.ndarray:
    return series.map(_label).eq(_label(value)).to_numpy() & series.notna().to_numpy()


def _numeric_values(series) -> set:
    import pandas as pd

    if not pd.api.types.is_numeric_dtype(series):
        return set()
    return set(pd.unique(series.dropna()).astype(float).tolist())


def _read_config(path) -> dict:
    path = Path(path)
    if not path.is_file():
        raise StudyError(f"no such file: {path}")
    text = path.read_text(encoding="utf-8")
    try:
        if path.suffix.lower() == ".json":
            return json.loads(text)
        if path.suffix.lower() == ".toml":
            try:
                import tomllib
            except ModuleNotFoundError:           # Python 3.10
                import tomli as tomllib  # type: ignore[no-redef]
            return tomllib.loads(text)
    except ValueError as exc:
        raise StudyError(f"{path}: {exc}") from exc
    raise StudyError(f"{path}: use a .toml or .json file")


def read_data(path, missing_values: Sequence = DEFAULT_MISSING):
    """A CSV, TSV or parquet table, with `missing_values` read as missing."""
    import pandas as pd

    path = Path(path)
    if not path.is_file():
        raise StudyError(f"no such data file: {path}")
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix in (".csv", ".tsv", ".tab"):
        return pd.read_csv(path, sep="," if suffix == ".csv" else "\t", keep_default_na=False,
                           na_values=[str(x) for x in missing_values], low_memory=False)
    raise StudyError(f"{path}: use a .csv, .tsv or .parquet file")


# ---------------------------------------------------------------------- the study


class Study:
    """Data + graph + column map + target, checked before anything is analysed.

    `group` names a column (for example the hospital). `overrides` gives per-group changes:
    {"ecuh": {"graph": "M1_ecuh.txt", "unmeasured": ["N"]}}. Use for_group() to analyse one group.
    Every MissingDataModel step (identify, test, estimate, bound, sensitivity, plan, report, ...)
    can be called on the study itself.
    """

    def __init__(self, data, graph, target: str, columns=None, given=(), weights: str | None = None, cluster: str | None = None,
                 keys: Sequence[str] = (), group: str | None = None, overrides: Mapping | None = None,
                 target_value=None, max_levels: int | None = 20, name: str = ""):
        from amr_identifiability.adapters import as_mgraph

        self.columns = ColumnMap.coerce(columns)
        self.data = read_data(data, self.columns.missing_values) if isinstance(data, (str, Path)) else data
        self.graph_source = graph
        self.graph = as_mgraph(graph)
        self.target, self.given, self.weights, self.cluster = target, given, weights, cluster
        self.keys, self.group, self.target_value = tuple(keys), group, target_value
        self.overrides = dict(overrides or {})
        self.max_levels, self.name = max_levels, name
        self._model = None
        unknown = sorted({k for o in self.overrides.values() for k in o} - {"graph", "unmeasured"})
        if unknown:
            raise StudyError(f"overrides: unknown option {', '.join(unknown)}; allowed: graph, unmeasured")

    @classmethod
    def from_file(cls, path, **changes) -> "Study":
        """A study from a TOML or JSON file. Relative paths are read from the file's folder."""
        path = Path(path)
        raw = _read_config(path)
        unknown = sorted(set(raw) - {"study", "data", "graph", "variables", "groups", "analysis"})
        if unknown:
            raise StudyError(f"{path}: unknown section {', '.join(unknown)}")
        for section in ("study", "data", "graph", "variables"):
            if section not in raw:
                raise StudyError(f"{path}: the section [{section}] is required")
        base = path.resolve().parent
        where = lambda p: str((base / p).resolve())                         # noqa: E731
        s, d, g = raw["study"], raw["data"], raw["graph"]
        for section, name, allowed in (("study", s, {"name", "target", "target_value", "given", "cluster", "keys", "weights", "max_levels"}),
                                       ("data", d, {"path", "missing_values"}), ("graph", g, {"path", "unmeasured"})):
            extra = sorted(set(name) - allowed)
            if extra:
                raise StudyError(f"{path}: [{section}] has unknown option {', '.join(extra)}")
        for section, name, key in (("study", s, "target"), ("data", d, "path"), ("graph", g, "path")):
            if key not in name:
                raise StudyError(f"{path}: [{section}] needs `{key}`")
        columns = ColumnMap(raw["variables"], unmeasured=g.get("unmeasured", ()), missing_values=d.get("missing_values", DEFAULT_MISSING))
        groups = raw.get("groups", {})
        overrides = {}
        for key, change in groups.get("overrides", {}).items():
            change = dict(change)
            if "graph" in change:
                change["graph"] = where(change["graph"])
            overrides[key] = change
        args = dict(data=where(d["path"]), graph=where(g["path"]), target=s["target"], columns=columns, given=s.get("given", ()),
                    weights=s.get("weights"), cluster=s.get("cluster"), keys=s.get("keys", ()), group=groups.get("column"),
                    overrides=overrides, target_value=s.get("target_value"), max_levels=s.get("max_levels", 20), name=s.get("name", path.stem))
        args.update(changes)
        study = cls(**args)
        study.analysis = dict(raw.get("analysis", {}))       # targets and settings of the workflow (amr_identifiability.workflow)
        if study.analysis:
            from amr_identifiability.workflow import Settings

            try:
                Settings.from_dict(study.analysis)
            except (TypeError, ValueError) as exc:
                raise StudyError(f"{path}: {exc}") from exc
        return study

    # ------------------------------------------------------------------ groups

    def levels(self) -> list:
        if self.group is None:
            return []
        if self.group not in self.data.columns:
            raise StudyError(f"group column {self.group!r} is not in the data")
        return sorted(self.data[self.group].dropna().unique().tolist())

    def for_group(self, value) -> "Study":
        """The study restricted to one group, with that group's graph and unmeasured nodes."""
        if value not in self.levels():
            raise StudyError(f"{value!r} is not a value of {self.group}: {self.levels()}")
        change = self.overrides.get(str(value), {})
        columns = self.columns
        if "unmeasured" in change:
            unmeasured = tuple(dict.fromkeys([*columns.unmeasured, *change["unmeasured"]]))
            columns = ColumnMap({n: v for n, v in columns.variables.items() if n not in unmeasured}, unmeasured, columns.missing_values)
        rows = self.data[self.data[self.group] == value].reset_index(drop=True)
        part = Study(rows, change.get("graph", self.graph), self.target, columns, self.given, self.weights, self.cluster, self.keys,
                     None, None, self.target_value, self.max_levels, f"{self.name} ({value})")
        part.analysis = dict(getattr(self, "analysis", {}) or {})
        return part

    # ------------------------------------------------------------------ checking

    def _keep(self) -> list:
        return [c for c in (self.cluster, self.weights) if c]

    def check(self) -> ValidationReport:
        """Validate without analysing. A grouped study is checked group by group."""
        if self.group is not None and self.group not in self.data.columns:
            report = ValidationReport(n_rows=len(self.data))
            report.errors.append(f"group column {self.group!r} is not in the data")
            return report
        if self.group is not None:
            merged = ValidationReport(n_rows=len(self.data))
            for value in self.levels():
                part = self.for_group(value).check()
                merged.errors += [f"[{value}] {x}" for x in part.errors]
                merged.warnings += [f"[{value}] {x}" for x in part.warnings]
                merged.variables += [{"group": value, **v} for v in part.variables]
                merged.n_excluded += part.n_excluded
            unknown = sorted(set(self.overrides) - {str(v) for v in self.levels()})
            if unknown:
                merged.errors.append(f"overrides for unknown groups: {', '.join(unknown)}")
            return merged
        return self.columns.validate(self.data, self.graph, self.target, keep=self._keep(), keys=self.keys, max_levels=self.max_levels)

    @property
    def model(self):
        """The MissingDataModel for this study. Refuses to build from an invalid study."""
        from amr_identifiability.model import MissingDataModel

        if self.group is not None:
            raise StudyError(f"this study is grouped by {self.group}: use for_group(value)")
        if self._model is None:
            self.check().raise_for_errors()
            frame = self.columns.apply(self.data, self.graph, self.target, keep=self._keep())
            weights = frame[self.weights].to_numpy(float) if self.weights else None
            self._model = MissingDataModel(frame, self.columns.analysis_graph(self.graph), self.target, given=self.given, weights=weights,
                                           cluster=self.cluster, max_levels=self.max_levels)
            if self._model.problems:
                raise StudyError("; ".join(self._model.problems))
        return self._model

    def bound(self, value=None, **kw):
        return self.model.bound(value=self.target_value if value is None else value, **kw)

    def sensitivity(self, *args, value=None, **kw):
        return self.model.sensitivity(*args, value=self.target_value if value is None else value, **kw)

    def __getattr__(self, name):
        if name in ("identify", "test", "plan", "estimate", "estimate_all", "odds_ratio", "effect", "design", "counterexample",
                    "report", "draw", "explorer"):
            return getattr(self.model, name)
        raise AttributeError(name)

    def run(self, out_dir, bootstrap: int | None = None, test: bool = True, targets=None):
        """Check, then run the full workflow (amr_identifiability.workflow): the recoverability map,
        every criterion on its own, and the nine steps for each target. One folder per group."""
        from amr_identifiability.workflow import Settings, Workflow

        self.check().raise_for_errors()
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "validation.txt").write_text(str(self.check()) + "\n")
        written = []
        levels = self.levels()
        for value in levels or [None]:
            part = self if value is None else self.for_group(value)
            settings = Settings.from_dict(getattr(part, "analysis", {}) or {})
            if bootstrap is not None:
                settings.bootstrap = bootstrap
            settings.test = test
            wf = Workflow.from_study(part, targets=targets, settings=settings)
            written.append(wf.report(out if value is None else out / str(value)))
        if levels:
            index = [f"# {self.name}", "", "One report per group:", ""] + [f"- [{v}]({v}/report.md)" for v in levels]
            (out / "report.md").write_text("\n".join(index) + "\n")
            written.insert(0, out / "report.md")
        return written
