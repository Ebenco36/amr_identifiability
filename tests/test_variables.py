"""amr-mdag observed: roles of the columns of any table."""

import subprocess
import sys
from pathlib import Path

import pandas as pd

from amr_identifiability.variables import classify_columns, read_table, role

ROOT = Path(__file__).resolve().parents[1]


def test_roles():
    assert role(0) == "fully observed" and role(0.005) == "nearly complete"
    assert role(0.2) == "partially observed" and role(0.7) == "mostly missing"


def test_air_quality_by_month():
    df = read_table(ROOT / "docs/examples/airquality.csv", ["", "NA"])
    t = classify_columns(df, by="Month").set_index(["variable", "group"])["role"]
    assert t[("Wind", "all")] == "fully observed" and t[("Ozone", "all")] == "partially observed"
    assert t[("Ozone", "6")] == "mostly missing"          # the monitor was down for most of June


def test_nothing_is_filled_in(tmp_path):
    p = tmp_path / "t.csv"
    pd.DataFrame({"a": ["1", "", "NA", "0"], "b": ["x", "y", "z", "w"]}).to_csv(p, index=False)
    df = read_table(p, ["", "NA"])
    assert df["a"].isna().sum() == 2 and list(df["a"].dropna()) == ["1", "0"]


def test_command_line():
    out = subprocess.run([sys.executable, "-m", "amr_identifiability.cli", "observed", str(ROOT / "docs/examples/airquality.csv"),
                          "--by", "Month"], capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr
    assert "partially observed:  Ozone, Solar.R" in out.stdout
