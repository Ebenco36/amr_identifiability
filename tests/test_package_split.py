"""amr_identifiability is the application; the tool is the separate package mgraph-explorer
(import mgraph_explorer), which this repository depends on. Since mgraph-explorer 0.5 the former
module paths (amr_identifiability.engine, ...) are gone: the tool is imported from mgraph_explorer."""

import importlib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_the_application_lives_here_and_the_tool_does_not():
    import amr_identifiability.amr.meropenem as mp
    import mgraph_explorer
    from amr_identifiability import build_model
    from amr_identifiability.models import MODEL_NAMES

    assert mp.__file__.startswith(str(ROOT / "src" / "amr_identifiability"))
    assert not Path(mgraph_explorer.__file__).resolve().is_relative_to(ROOT / "src")
    assert not (ROOT / "src" / "mgraph_explorer").exists()
    assert tuple(map(int, mgraph_explorer.__version__.split(".")[:2])) >= (0, 5)
    assert build_model("M1").name.startswith("M1") and MODEL_NAMES == ("M1", "M2", "M3")


@pytest.mark.parametrize("old", ["engine", "mgraph", "model", "viz"])
def test_the_former_tool_paths_are_gone(old):
    import amr_identifiability  # noqa: F401

    with pytest.raises(ModuleNotFoundError):
        importlib.import_module(f"amr_identifiability.{old}")


def test_the_application_plugs_its_models_into_the_explorer():
    import amr_identifiability  # noqa: F401
    from mgraph_explorer.viz import Explorer

    keys = [m["key"] for m in Explorer().models]
    assert "M_base" in keys[0] and "M1-4" in keys
