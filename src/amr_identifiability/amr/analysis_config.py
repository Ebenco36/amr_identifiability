"""The analysis configuration: one TOML file that every command and the HPC run read.

    [inputs]                 the files (paths relative to the project folder)
    recovery = "data/analysis/ecoli_recovery_input.csv"
    wide = "data/analysis/ecoli_recovery_input_all.csv"
    outcomes = "reports/audit/step05c3d_v1/antibiotic_outcomes_provisional.csv"

    [columns]                standard name = this file's column, for an export with other names
    sex_code = "SEX"

    [[drop]]                 context variables left out at some hospitals, with the reason
    sites = ["ecuh", "utsw"]
    variables = ["N"]
    reason = "recorded for fewer than 10% of eligible episodes; ..."

    [routine_start]          laboratory-confirmed first routine-testing years (else derived from the data)
    stanford = 2017

    [settings]
    covariate_weights = "history"      # or "context"
    intermediate = "nonresistant"      # or "missing"
    propensity = "interactions"        # or "main"
    small_cell = 11

Unknown sections or keys are errors, so a misspelt setting never passes silently. A command's own
option always wins over the file; the file wins over the built-in default.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping

from amr_identifiability.amr.family import DROPPABLE, SITE_NAMES, Family

DEFAULT_PATH = Path("config/analysis.toml")
DEFAULT_INPUTS = {"recovery": "data/analysis/ecoli_recovery_input.csv", "wide": "data/analysis/ecoli_recovery_input_all.csv",
                  "outcomes": "reports/audit/step05c3d_v1/antibiotic_outcomes_provisional.csv"}
DEFAULT_SETTINGS = {"covariate_weights": "history", "intermediate": "nonresistant", "propensity": "interactions", "small_cell": 11}
CHOICES = {"covariate_weights": ("history", "context"), "intermediate": ("nonresistant", "missing"), "propensity": ("interactions", "main")}


class ConfigError(ValueError):
    """The configuration file is invalid."""


@dataclass(frozen=True)
class AnalysisConfig:
    path: Path | None = None
    inputs: Mapping[str, str] = field(default_factory=lambda: dict(DEFAULT_INPUTS))
    columns: Mapping[str, str] = field(default_factory=dict)
    drop: tuple[tuple[str, str, str], ...] = ()
    routine_start: Mapping[str, int] = field(default_factory=dict)
    settings: Mapping[str, object] = field(default_factory=lambda: dict(DEFAULT_SETTINGS))

    def family(self, family: Family) -> Family:
        """The family with this configuration's left-out variables."""
        return family.with_drop(self.drop)

    def input(self, name: str) -> Path:
        return Path(self.inputs[name])

    @property
    def fingerprint(self) -> str:
        """A short id of everything that changes results: inputs, column map, left-out variables,
        routine-testing years and settings. Every output carries it, so a stage never reuses results
        made under another configuration."""
        import hashlib
        import json

        def state(path):          # a rebuilt or replaced input changes the fingerprint; a copy elsewhere does not
            p = Path(path)
            return "absent" if not p.exists() else content_hash(p)

        content = {"inputs": {k: state(v) for k, v in sorted(self.inputs.items())}, "columns": dict(sorted(self.columns.items())),
                   "drop": [[s_, v] for s_, v, _ in self.drop], "routine_start": dict(sorted(self.routine_start.items())),
                   "settings": dict(sorted(self.settings.items()))}
        return "cfg-" + hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()[:10]

    def stamp(self) -> str:
        """The line every report carries."""
        return f"Configuration {self.fingerprint} ({self.path or 'built-in defaults'})."

    def describe(self) -> str:
        lines = [f"configuration: {self.path or 'built-in defaults'} ({self.fingerprint})"]
        lines += [f"  input {k}: {v}" for k, v in self.inputs.items()]
        lines += [f"  column {k} <- {v}" for k, v in self.columns.items()]
        lines += [f"  left out: {v} at {s} ({r})" for s, v, r in self.drop] or ["  left out: nothing"]
        lines += [f"  routine testing from {y} at {s} (laboratory)" for s, y in self.routine_start.items()]
        lines += [f"  {k} = {v}" for k, v in self.settings.items()]
        return "\n".join(lines)


_HASHES: dict = {}


def content_hash(path) -> str:
    """SHA-256 of a file's content, computed once per process for a given size and date. The content,
    not the path or the date, enters the fingerprint, so results made from an identical copy of the
    data on another machine (an HPC cluster) count as current here."""
    import hashlib

    p = Path(path)
    st = p.stat()
    key = (str(p.resolve()), st.st_size, st.st_mtime_ns)
    if key not in _HASHES:
        h = hashlib.sha256()
        with p.open("rb") as f:
            for block in iter(lambda: f.read(1 << 22), b""):
                h.update(block)
        _HASHES[key] = h.hexdigest()
    return _HASHES[key]


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ConfigError(msg)


def load(path=None) -> AnalysisConfig:
    """Read and check a configuration. `path=None` reads config/analysis.toml when it exists and
    otherwise returns the built-in defaults; "none" always returns the defaults."""
    from mgraph_explorer.analysis.study import StudyError, _read_config

    if path is not None and str(path).lower() == "none":
        return AnalysisConfig()
    if path is None:
        if not DEFAULT_PATH.exists():
            return AnalysisConfig()
        path = DEFAULT_PATH
    path = Path(path)
    try:
        raw = _read_config(path)
    except StudyError as exc:
        raise ConfigError(str(exc)) from exc
    known = {"inputs", "columns", "drop", "routine_start", "settings"}
    _require(not set(raw) - known, f"{path}: unknown sections {sorted(set(raw) - known)}; expected {sorted(known)}")

    inputs = dict(DEFAULT_INPUTS)
    extra = set(raw.get("inputs", {})) - set(DEFAULT_INPUTS)
    _require(not extra, f"{path}: [inputs] unknown keys {sorted(extra)}; expected {sorted(DEFAULT_INPUTS)}")
    inputs.update({k: str(v) for k, v in raw.get("inputs", {}).items()})

    columns = {str(k): str(v) for k, v in raw.get("columns", {}).items()}   # checked against each table by load_table

    drop = []
    for i, entry in enumerate(raw.get("drop", [])):
        where = f"{path}: [[drop]] entry {i + 1}"
        _require(isinstance(entry, dict), f"{where}: must be a table")
        _require(not set(entry) - {"sites", "variables", "reason"}, f"{where}: unknown keys {sorted(set(entry) - {'sites', 'variables', 'reason'})}")
        sites = entry.get("sites", list(SITE_NAMES))
        sites = [sites] if isinstance(sites, str) else list(sites)
        variables = entry.get("variables", [])
        variables = [variables] if isinstance(variables, str) else list(variables)
        reason = str(entry.get("reason", "")).strip()
        _require(variables, f"{where}: give the variables to leave out")
        _require(reason, f"{where}: give the reason (it is printed in every report)")
        for s in sites:
            _require(s in SITE_NAMES, f"{where}: unknown hospital {s!r}; choose from {', '.join(SITE_NAMES)}")
        for v in variables:
            _require(v in DROPPABLE, f"{where}: {v!r} cannot be left out; choose from {', '.join(DROPPABLE)}")
        drop += [(s, v, reason) for s in sites for v in variables]
    _require(len({(s, v) for s, v, _ in drop}) == len(drop), f"{path}: a variable is left out twice at the same hospital")

    starts = {}
    for s, y in raw.get("routine_start", {}).items():
        _require(s in SITE_NAMES, f"{path}: [routine_start] unknown hospital {s!r}")
        _require(isinstance(y, int) and 1990 <= y <= 2100, f"{path}: [routine_start] {s} must be a year")
        starts[s] = y

    settings = dict(DEFAULT_SETTINGS)
    extra = set(raw.get("settings", {})) - set(DEFAULT_SETTINGS)
    _require(not extra, f"{path}: [settings] unknown keys {sorted(extra)}; expected {sorted(DEFAULT_SETTINGS)}")
    settings.update(raw.get("settings", {}))
    for k, allowed in CHOICES.items():
        _require(settings[k] in allowed, f"{path}: [settings] {k} must be one of {allowed}")
    _require(isinstance(settings["small_cell"], int) and not isinstance(settings["small_cell"], bool) and settings["small_cell"] >= 1,
             f"{path}: [settings] small_cell must be a positive integer")
    return AnalysisConfig(path, inputs, columns, tuple(drop), starts, settings)


def pick(given, config_value, default=None):
    """A command option given on the command line wins over the file, which wins over the default."""
    return given if given is not None else (config_value if config_value is not None else default)


SETTING_ATTRS = ("covariate_weights", "intermediate", "propensity", "small_cell")


def apply(args, inputs: Mapping[str, str] | None = None) -> AnalysisConfig:
    """Fill a command's unset options from the configuration (--config, default config/analysis.toml).
    `inputs` maps an option name to the [inputs] key it defaults to. Returns the effective
    configuration: the file's, with every option given on the command line put in its place, so that
    the fingerprint stamped on the outputs describes what was actually run."""
    from dataclasses import replace

    from mgraph_explorer.analysis.study import _read_config

    cfg = load(getattr(args, "config", None))
    eff_inputs = dict(cfg.inputs)
    for attr, key in (inputs or {}).items():
        if getattr(args, attr, None) is None:
            setattr(args, attr, Path(cfg.inputs[key]))
        else:
            eff_inputs[key] = str(getattr(args, attr))
    eff_settings = dict(cfg.settings)
    for attr in SETTING_ATTRS:
        if hasattr(args, attr):
            if getattr(args, attr) is None:
                setattr(args, attr, cfg.settings[attr])
            else:
                eff_settings[attr] = getattr(args, attr)
    eff_columns = dict(cfg.columns)
    if hasattr(args, "columns"):
        if args.columns is None:
            args.columns = dict(cfg.columns) or None
        elif isinstance(args.columns, (str, Path)):
            raw = _read_config(args.columns)
            eff_columns = {str(k): str(v) for k, v in raw.get("columns", raw).items()}
            args.columns = eff_columns
        else:
            eff_columns = dict(args.columns)
    starts = dict(cfg.routine_start)
    for item in getattr(args, "routine_start", None) or []:
        site, _, year = str(item).partition("=")
        if site not in SITE_NAMES or not year.isdigit():
            raise SystemExit(f"--routine-start needs hospital=year with a hospital in {SITE_NAMES}, not {item!r}")
        starts[site] = int(year)
    eff = replace(cfg, inputs=eff_inputs, settings=eff_settings, columns=eff_columns, routine_start=starts)
    args.config_obj = eff
    return eff


def to_toml(cfg: AnalysisConfig) -> str:
    """The configuration as TOML (the submit script writes each run's effective configuration)."""
    q = lambda v: '"' + str(v).replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ") + '"'  # noqa: E731
    out = [f"# effective configuration {cfg.fingerprint}, from {cfg.path or 'built-in defaults'}", "", "[inputs]"]
    out += [f"{k} = {q(v)}" for k, v in cfg.inputs.items()]
    if cfg.columns:
        out += ["", "[columns]"] + [f"{k} = {q(v)}" for k, v in cfg.columns.items()]
    grouped: dict = {}
    for site, var, why in cfg.drop:
        grouped.setdefault((var, why), []).append(site)
    for (var, why), sites in grouped.items():
        out += ["", "[[drop]]", f"sites = [{', '.join(q(s_) for s_ in sites)}]", f"variables = [{q(var)}]", f"reason = {q(why)}"]
    if cfg.routine_start:
        out += ["", "[routine_start]"] + [f"{k} = {v}" for k, v in cfg.routine_start.items()]
    out += ["", "[settings]"] + [f"{k} = {q(v) if isinstance(v, str) else v}" for k, v in cfg.settings.items()]
    return "\n".join(out) + "\n"


def add_argument(parser) -> None:
    parser.add_argument("--config", help=f"analysis configuration (TOML); default {DEFAULT_PATH} when it exists; 'none' for the "
                                         "built-in defaults")


def is_current(path, cfg: AnalysisConfig, tag: str = "") -> bool:
    """Does this output exist and carry the configuration's fingerprint (and `tag`, a run setting
    that is not part of the configuration, such as the engine's search limit)?"""
    path = Path(path)
    if not path.exists():
        return False
    with path.open(errors="ignore") as f:
        head = f.read(1 << 20)
    return cfg.fingerprint in head and (not tag or tag in head)


def write_part(frame, path, cfg: AnalysisConfig, tag: str = "") -> None:
    """A CSV part (one array task's result) headed by the configuration's fingerprint, so that even an
    empty part counts as current. Written to a temporary file first: a part exists only once complete."""
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as f:
        f.write(f"# configuration {cfg.fingerprint}{' ' + tag if tag else ''}\n")
        frame.to_csv(f, index=False)
    tmp.replace(path)


def read_part(path):
    """Read a part written by write_part (or a plain CSV)."""
    import pandas as pd

    path = Path(path)
    with path.open() as f:
        first = f.readline()
    return pd.read_csv(path, skiprows=1 if first.startswith("# configuration ") else 0)
