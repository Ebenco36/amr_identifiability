"""The topic notebooks (docs/notebooks/): every notebook is defined, written, and its code is valid Python.
Running them end to end is `python docs/examples/build_topic_notebooks.py` (needs Node.js and nbclient)."""

import ast
import importlib.util
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]


def _builder():
    spec = importlib.util.spec_from_file_location("build_topic_notebooks", ROOT / "docs/examples/build_topic_notebooks.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_every_topic_has_a_notebook_with_valid_code():
    b = _builder()
    keys = [nb.key for nb in b.NOTEBOOKS]
    assert len(keys) == 16 and keys[0].startswith("00") and keys[-1].startswith("15")
    for nb in b.NOTEBOOKS:
        code = [c.source for c in nb.cells if c.cell_type == "code"]
        assert code, nb.key
        for src in code:
            ast.parse(src)                   # raises on a syntax error


def test_written_notebooks_ran_without_errors():
    b = _builder()
    for nb in b.NOTEBOOKS:
        path = ROOT / "docs/notebooks" / f"{nb.key}.ipynb"
        assert path.exists(), path
        saved = nbformat.read(path, as_version=4)
        errors = [o for c in saved.cells if c.cell_type == "code" for o in c.get("outputs", []) if o.get("output_type") == "error"]
        assert not errors, (nb.key, errors[:1])
        assert any(c.get("outputs") for c in saved.cells if c.cell_type == "code"), f"{nb.key} was not run"
