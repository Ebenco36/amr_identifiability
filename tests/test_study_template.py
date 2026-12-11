"""The pipeline's study template loads. (The tool's worked examples, quickstart and air quality, are
tested in the mgraph-explorer repository.)"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_study_template_loads():
    from amr_identifiability.pipeline.config import load

    s = load(ROOT / "docs/examples/study_template.toml")
    assert s.downstream == "meropenem" and [x.name for x in s.sites] == ["Stanford", "ECUH", "UTSW"]
