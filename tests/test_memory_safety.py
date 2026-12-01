"""No heap corruption in the optimiser-heavy code (counterexamples, bilinear bounds).

SciPy 1.16.0's SLSQP (a C port) writes out of bounds when given more equality constraints than
variables; witness.py did that, and the corruption surfaced as random crashes at interpreter exit
(exit code 139) far from its cause. Guard Malloc places every allocation on its own page, so such a
write faults at once. macOS only (it ships /usr/lib/libgmalloc.dylib).
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

GMALLOC = Path("/usr/lib/libgmalloc.dylib")
ROOT = Path(__file__).resolve().parents[1]

pytestmark = [
    pytest.mark.skipif(sys.platform != "darwin" or not GMALLOC.exists(), reason="Guard Malloc is macOS only"),
    pytest.mark.skipif(shutil.which("node") is None, reason="Node.js not installed"),
]


@pytest.mark.parametrize("target", ["tests/test_witness.py", "tests/test_bounds.py"])
def test_no_out_of_bounds_writes(target):
    env = {**os.environ, "DYLD_INSERT_LIBRARIES": str(GMALLOC), "AMR_IN_GUARD_MALLOC": "1"}
    proc = subprocess.run([os.path.realpath(sys.executable), "-X", "faulthandler", "-m", "pytest", "-q", "-p", "no:cacheprovider", target],
                          cwd=ROOT, env=env, capture_output=True, text=True, timeout=900)
    tail = "\n".join(l for l in (proc.stdout + proc.stderr).splitlines() if not l.startswith("GuardMalloc"))[-3000:]
    assert proc.returncode == 0, tail
