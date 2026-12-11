"""Explicit, reversible maintenance of the upstream shadow rank guard.

Never invoked by estimation, package installation, or benchmark execution.
"""
from pathlib import Path
import hashlib
import importlib.util
import os
import tempfile

OLD = '''        Qn = n / n.sum(axis=0, keepdims=True)
        sv = np.linalg.svd(Qn, compute_uv=False)
        smin = min(smin, float(sv[-1]) if len(sv) >= ny else 0.0)'''
NEW = '''        Qn = n / n.sum(axis=0, keepdims=True)
        sv = np.linalg.svd(Qn, compute_uv=False)
        rank_tol = max(Qn.shape) * np.finfo(float).eps * sv[0]
        rank = int(np.sum(sv > rank_tol))
        if rank < ny:
            raise np.linalg.LinAlgError(
                f"Shadow identification failed in stratum {k}: "
                f"matrix rank {rank}, required rank {ny}. "
                "Full-column-rank recovery cannot be established."
            )
        smin = min(smin, float(sv[-1]))'''


def native_source():
    spec = importlib.util.find_spec('amr_identifiability.shadow')
    if spec is None or spec.origin is None:
        raise ImportError('Native shadow source not found')
    return Path(spec.origin).resolve()


def repair_shadow(path=None, *, apply=False):
    """Inspect or patch the known upstream block; unknown source fails closed."""
    path = Path(path).resolve() if path is not None else native_source()
    if path.name != 'shadow.py':
        raise ValueError('Expected shadow.py')
    original = path.read_bytes()
    source = original.decode('utf-8')
    if NEW in source and OLD not in source:
        return {'path': str(path), 'status': 'already_patched', 'sha256': hashlib.sha256(original).hexdigest()}
    if source.count(OLD) != 1 or NEW in source:
        raise RuntimeError('Unknown source layout: inspect manually; no changes made')
    updated = source.replace(OLD, NEW)
    compile(updated, str(path), 'exec')
    report = {'path': str(path), 'status': 'patch_available', 'sha256': hashlib.sha256(original).hexdigest()}
    if not apply:
        return report
    backup = path.with_suffix('.py.pre_rank_fix.bak')
    if backup.exists() and backup.read_bytes() != original:
        raise RuntimeError('Existing backup differs; no changes made')
    if not backup.exists():
        with backup.open('xb') as f:
            f.write(original)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        f.write(updated.encode('utf-8'))
    try:
        tmp.chmod(path.stat().st_mode & 0o777)
        if path.read_bytes() != original:
            raise RuntimeError('Source changed during repair; no changes made')
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    return {**report, 'status': 'patched_restart_kernel', 'backup': str(backup), 'new_sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
