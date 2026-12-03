# Test Utilities

Shared testing helpers live in `src/mica/testing.py` so that experiments do not
reimplement tolerance handling or golden-file I/O.

| Helper | Purpose |
|---|---|
| `assert_allclose` | Numerical comparison with an informative failure message |
| `save_golden` / `load_golden` | Commit named arrays plus metadata as a compressed `.npz` |
| `sha256_file` | Digest large artefacts without loading them fully |
| `sha256_arrays` | Stable digest of named arrays, used to detect data changes |

## Golden file format

A golden file is an `.npz` archive containing:

- one array per named output;
- a `__metadata__` string array with JSON metadata (source, seed, tolerance,
  generating command).

```python
from mica.testing import save_golden, load_golden, assert_allclose

save_golden(
    path,
    {"logits": logits, "labels": labels},
    source="experiment.py",
    seed=42,
    tolerance=1e-5,
)

expected, metadata = load_golden(path)
assert_allclose(actual_logits, expected["logits"], rtol=1e-5, atol=1e-7)
```

## Rules

- A golden file is generated from code that has been independently checked, not
  from the code it is meant to validate.
- Store the generating command and seed in metadata.
- Keep files small: quantise or subsample inputs where possible.
- Do not store machine-specific paths.
- When the intended behaviour changes, regenerate deliberately and review the
  numerical diff.

Tests that need physical hardware use the `hardware` marker and are skipped by
default. Long soak tests use `slow`.
