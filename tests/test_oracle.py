"""Cross-check against Ananke's full-law criterion (tools/oracle/crosscheck.py).

Ananke runs in its own Python 3.11 environment through uv, so this test is opt-in:

    AMR_ORACLE=1 .venv/bin/python -m pytest tests/test_oracle.py
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.skipif(not os.environ.get("AMR_ORACLE") or shutil.which("uv") is None or shutil.which("node") is None,
                                reason="set AMR_ORACLE=1 (needs uv and Node.js)")


def test_no_disagreement_with_ananke(tmp_path):
    out = tmp_path / "crosscheck.json"
    r = subprocess.run([sys.executable, str(ROOT / "tools/oracle/crosscheck.py"), "--graphs", "150", "--seed", "7", "--out", str(out)],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]


@pytest.mark.parametrize("text, expect", [
    ("X1 -> X3\nX2 -> X3\nX1 -> R_X3\nX2 -> R_X1\nX3 -> R_X1\nX3 -> R_X2\nR_X1 -> R_X2\nX1\nX2\nX3\nR_X1\nR_X2\nR_X3", True),
    ("X1 -> R_X1\nX1\nR_X1", False),                                           # self-censoring
    ("X1 -> R_X2\nR_X1 -> R_X2\nX1\nX2\nR_X1\nR_X2", False),                 # colluder
    ("X1 -> X2\nX2 -> R_X1\nR_X1 -> R_X2\nX1 <-> R_X2\nX1\nX2\nR_X1\nR_X2", False),   # colluding path, hidden
    ("X1 -> X2\nX2 -> R_X1\nX1 <-> R_X2\nX1\nX2\nR_X1\nR_X2", True),
])
def test_adapter_matches_the_literature(text, expect):
    from amr_identifiability.adapters import ananke_full_law, as_mgraph

    assert ananke_full_law(as_mgraph(text)) is expect
