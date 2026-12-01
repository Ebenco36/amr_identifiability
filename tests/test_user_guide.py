"""The user guide's worked example runs and gives the results the guide quotes."""

import runpy
import shutil
from pathlib import Path

import pytest

pytest.importorskip("scipy")
pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed")

ROOT = Path(__file__).resolve().parents[1]


def test_quickstart_runs_and_matches_the_guide(capsys):
    runpy.run_path(str(ROOT / "docs/examples/quickstart.py"), run_name="__main__")
    out = capsys.readouterr().out
    assert "P(Yk): IDENTIFIED (Theorem 1)" in out
    assert "P(Yk = 1.0) = 0.0887" in out and "truth 0.0879" in out
    assert "worst case: P(Yk = 1) in [0.0601, 0.5819]" in out
    assert "tipping gamma for 10%: 2" in out
    assert "without W: NON_IDENTIFIED" in out
    assert "cheapest: [('record care setting W',), ('make Yk routine (no cascade)',)]" in out
    assert (ROOT / "docs/examples/output/quickstart_report.md").exists()


def test_study_template_loads():
    from amr_identifiability.pipeline.config import load

    s = load(ROOT / "docs/examples/study_template.toml")
    assert s.downstream == "meropenem" and [x.name for x in s.sites] == ["Stanford", "ECUH", "UTSW"]


def test_air_quality_tutorial_matches_its_text(capsys):
    """The numbers quoted in docs/TUTORIAL_air_quality.md come from this script."""
    runpy.run_path(str(ROOT / "docs/examples/air_quality.py"), run_name="__main__")
    out = capsys.readouterr().out
    text = (ROOT / "docs/TUTORIAL_air_quality.md").read_text()
    for line in ("G1: IDENTIFIED (Theorem 1)", "G2: NON_IDENTIFIED (Theorem 3)", "G3: NON_IDENTIFIED (Theorem 3)",
                 "R_Ozone _||_ Temp | Month                n = 153  p = 1.000  rejected = False",
                 "P(Ozone = 1.0) = 0.2514 [0.1743, 0.3356]", "worst case:         P(Ozone = 1) in [0.2026, 0.4444] (width 0.2418)",
                 "smallest gamma whose bounds reach 30%: 5",
                 "cheapest identifying plans: [('record heat-wave days from the weather service',)]",
                 "{'Aug': 3, 'Jul': 3, 'Jun': 11, 'May': 3, 'Sep': 0} | width 0.242 -> 0.007, se 0.018"):
        assert line in out, line
        assert line in text, line
