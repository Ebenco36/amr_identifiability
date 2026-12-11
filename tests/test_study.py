"""The study layer: data + m-graph + column map, validated before anything is analysed."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from amr_identifiability import ColumnMap, MissingDataModel, Study, StudyError, Variable
from amr_identifiability.cli import main

EXAMPLES = Path(__file__).resolve().parents[1] / "docs" / "examples"
GRAPH = "dag { X -> Y  X -> R_Y  Y -> Y_star  R_Y -> Y_star }"


def table(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.integers(0, 2, n)
    y = (rng.random(n) < 0.2 + 0.5 * x).astype(float)
    y[rng.random(n) < 0.15 + 0.5 * x] = np.nan
    return pd.DataFrame({"X": x, "Y": y})


def renamed(n=2000):
    d = table(n)
    return pd.DataFrame({"age_group": d["X"], "result": d["Y"].map({0.0: "S", 1.0: "R"}), "pid": np.arange(n)})


MAP = {"X": "age_group", "Y": {"column": "result", "values": {"S": 0, "R": 1}}}


def test_renamed_columns_give_the_same_answer_as_graph_names():
    direct = MissingDataModel(table(), GRAPH, "Y")
    mapped = Study(renamed(), GRAPH, "Y", columns=MAP)
    assert mapped.check().ok
    assert mapped.identify().status == direct.identify().status
    truth = sorted(direct.estimate("plugin").distribution.values())
    assert sorted(mapped.estimate("plugin").distribution.values()) == pytest.approx(truth)
    assert sorted(MissingDataModel(renamed(), GRAPH, "Y", columns=MAP).estimate("plugin").distribution.values()) == pytest.approx(truth)


def test_nothing_is_imputed():
    d = renamed(500)
    frame = ColumnMap(MAP).apply(d, Study(d, GRAPH, "Y", columns=MAP).graph, "Y")
    assert int(frame["Y"].isna().sum()) == int(d["result"].isna().sum())


@pytest.mark.parametrize("columns, message", [
    ({"X": "age_grp", "Y": MAP["Y"]}, "did you mean 'age_group'"),
    ({"X": "age_group", "Z": "pid", "Y": MAP["Y"]}, "not a node of the graph"),
    ({"X": "result", "Y": MAP["Y"]}, "mapped to both"),
    ({"X": "age_group", "R_Y": "pid", "Y": MAP["Y"]}, "indicators and proxies are derived"),
    ({"X": "age_group", "Y": {"column": "result", "values": {"S": 0}}}, "not listed"),
    ({"Y": MAP["Y"]}, "no column"),
])
def test_mistakes_are_reported_clearly(columns, message):
    report = Study(renamed(100), GRAPH, "Y", columns=columns).check()
    assert not report.ok and any(message in e for e in report.errors)
    with pytest.raises(StudyError, match="problem"):
        Study(renamed(100), GRAPH, "Y", columns=columns).model


def test_every_problem_is_listed_at_once():
    report = Study(renamed(100), GRAPH, "Y", columns={"X": "nope", "Y": "also_nope"}).check()
    assert len(report.errors) == 2


def test_missing_codes_and_indicators():
    d = renamed(400)
    d["result"] = d["result"].where(d["result"].notna(), "not done")
    d["available"] = d["result"].ne("not done").astype(int)
    spec = {"X": "age_group", "Y": {"column": "result", "values": {"S": 0, "R": 1}, "missing_values": ["not done"],
                                    "indicator": "available", "missing_when": 0}}
    assert Study(d, GRAPH, "Y", columns=spec).check().ok
    d.loc[d.index[0], "available"] = 1 - d.loc[d.index[0], "available"]
    assert any("disagrees" in e for e in Study(d, GRAPH, "Y", columns=spec).check().errors)


def test_ineligible_is_neither_missing_nor_a_value():
    d = renamed(600)
    d["eligible"] = (np.arange(600) % 3 > 0).astype(int)
    d.loc[d["eligible"].eq(0), "result"] = np.nan
    spec = {"X": "age_group", "Y": {**MAP["Y"], "eligible": "eligible"}}
    s = Study(d, GRAPH, "Y", columns=spec)
    report = s.check()
    assert report.ok and report.n_excluded == 200 and len(s.model.data) == 400
    d.loc[d.index[0], "result"] = "S"                                       # a value on an ineligible row
    assert any("not eligible but have a value" in e for e in Study(d, GRAPH, "Y", columns=spec).check().errors)


def test_a_fully_observed_node_with_missing_values_is_an_error():
    d = renamed(100).astype({"age_group": float})
    d.loc[0, "age_group"] = np.nan
    assert any("fully observed" in e for e in Study(d, GRAPH, "Y", columns=MAP).check().errors)


def test_unmeasured_must_be_stated_and_becomes_latent():
    g = "dag { U -> Y  X -> Y  X -> R_Y  Y -> Y_star  R_Y -> Y_star }"
    d = renamed(200)
    assert any("U: graph node has no column" in e for e in Study(d, g, "Y", columns=MAP).check().errors)
    s = Study(d, g, "Y", columns=ColumnMap(MAP, unmeasured=["U"]))
    assert s.check().ok and "U" in s.model.graph_in.latent


def test_duplicate_keys_and_possible_missing_codes():
    d = renamed(50)
    d.loc[1, "pid"] = d.loc[0, "pid"]
    assert any("repeat the key" in e for e in Study(d, GRAPH, "Y", columns=MAP, keys=["pid"]).check().errors)
    d = renamed(50).astype({"age_group": float})
    d.loc[0, "age_group"] = -9
    assert any("missing-value codes" in w for w in Study(d, GRAPH, "Y", columns=MAP).check().warnings)


def test_groups_have_their_own_graph_and_unmeasured_nodes():
    g = "dag { N -> Y  X -> Y  X -> R_Y  Y -> Y_star  R_Y -> Y_star }"
    d = renamed(600)
    d["N"] = (np.arange(600) % 2).astype(int)
    d["site"] = np.where(np.arange(600) < 300, "a", "b")
    d.loc[d["site"].eq("b"), "N"] = np.nan
    s = Study(d, g, "Y", columns=MAP, group="site", overrides={"b": {"unmeasured": ["N"]}})
    assert s.check().ok and s.levels() == ["a", "b"]
    assert "N" not in s.for_group("a").model.graph_in.latent and "N" in s.for_group("b").model.graph_in.latent
    with pytest.raises(StudyError, match="grouped"):
        s.model


@pytest.mark.parametrize("fmt", ["toml", "json"])
def test_study_file_round_trip(tmp_path, fmt):
    renamed(300).to_csv(tmp_path / "data.csv", index=False)
    (tmp_path / "graph.txt").write_text("# a comment before the graph\n" + GRAPH)
    if fmt == "json":
        (tmp_path / "s.json").write_text(json.dumps({"study": {"target": "Y", "keys": ["pid"]}, "data": {"path": "data.csv"},
                                                     "graph": {"path": "graph.txt"}, "variables": MAP}))
    else:
        (tmp_path / "s.toml").write_text('[study]\ntarget = "Y"\nkeys = ["pid"]\n[data]\npath = "data.csv"\n[graph]\npath = "graph.txt"\n'
                                         '[variables]\nX = "age_group"\nY = { column = "result", values = { S = 0, R = 1 } }\n')
    s = Study.from_file(tmp_path / f"s.{fmt}")
    assert s.check().ok and s.identify().status is not None
    assert MissingDataModel.from_study(tmp_path / f"s.{fmt}").target == "Y"


@pytest.mark.parametrize("text, message", [
    ('[study]\ntarget = "Y"\n[data]\npath = "d.csv"\n[graph]\npath = "g.txt"\n', r"\[variables\] is required"),
    ('[study]\ntarget = "Y"\ntypo = 1\n[data]\npath = "d.csv"\n[graph]\npath = "g.txt"\n[variables]\n', "unknown option typo"),
    ("not toml = = 1", "s.toml"),
])
def test_bad_study_files_fail_clearly(tmp_path, text, message):
    (tmp_path / "s.toml").write_text(text)
    with pytest.raises(StudyError, match=message):
        Study.from_file(tmp_path / "s.toml")


def test_variable_rejects_unknown_options():
    with pytest.raises(StudyError, match="unknown option colum"):
        Variable.from_spec("Y", {"colum": "x"})


def test_example_study_and_command_line(tmp_path, capsys):
    example = EXAMPLES / "airquality_study.toml"
    assert main(["study", "check", str(example)]) == 0
    assert "Study is valid" in capsys.readouterr().out
    assert main(["study", "run", str(example), "--out", str(tmp_path), "--bootstrap", "0", "--no-test"]) == 0
    assert (tmp_path / "report.md").is_file() and (tmp_path / "validation.txt").is_file()
    s = Study.from_file(example)
    assert set(s.model.data["Month"].unique()) == {"May", "Jun", "Jul", "Aug", "Sep"}
    interval = s.bound()
    assert interval.lower == pytest.approx(31 / 153)
    assert interval.upper == pytest.approx(68 / 153)
