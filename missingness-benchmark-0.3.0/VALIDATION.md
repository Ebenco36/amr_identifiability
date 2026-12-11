# Validation status

Core tests cover all 38 scenario generation paths, reproducibility, binary worst-case containment, rank deficiency, clinical alias leakage, calibration, adapter isolation, SQLite resumption, matched comparisons, bias–variance identity, export, and the readiness gate. The optional native shadow test is intentionally skipped when mGraph Explorer is unavailable. Native integrations are not verified in the build environment. Run `python -m pytest -q` after installing the package in your own environment.

For the proposed native shadow fix, from your mGraph Explorer checkout run `git apply --check /path/to/patches/shadow_rank.patch` before applying. Review the diff, run your upstream tests, and reinstall the editable checkout if necessary. A failed patch check means the installed code differs; do not force the patch. The benchmark safeguard is already present independently.

For a native smoke run:

```python
smoke, case = AdapterSmokeTest(generator, build_adapters(config)).run("G05")
print(smoke[["software", "method", "status", "message"]].to_string(index=False))
```

Do not set the scientific-review and native-shadow flags in `ValidationAcceptance.evaluate` until supported by independent evidence. Installation success is not a functional validation certificate.

## Release 0.3.0 verification

Core suite: 10 passed, 2 skipped (native mGraph Explorer not installed). The new tests check explicit/idempotent source repair, refusal of unknown source, and rejection of nonboolean validation statuses. Native positive and negative controls are retained. The source repair is tested against a synthetic source fixture, not an installed mGraph Explorer environment. The previous macOS run demonstrated 7 core passes and a failing native negative control; the failure remains open until the user applies the upstream fix and retests. No native R or publication-level validation was performed for this release.
