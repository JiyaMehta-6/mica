# Dependency License Audit

Offline audit of everything MICA imports. Method: read the installed
distribution metadata in the project environment (`License-Expression`,
`Classifier` and `License-File` fields from `*.dist-info/METADATA`) rather
than trusting a summary elsewhere. Re-run the check with:

```bash
.venv/bin/python -c "import importlib.metadata as m; print(m.metadata('numpy').get('License-Expression'))"
```

Audited: 2026-12-14, environment `Python 3.14.7`, versions as pinned in
[`requirements.txt`](../requirements.txt) and
[`requirements-dev.txt`](../requirements-dev.txt).

## Runtime dependencies (installed and imported by MICA)

| Package | Pinned version | License (from installed metadata) |
|---|---|---|
| numpy | 2.5.5 | BSD-3-Clause (plus permissive bundled components: 0BSD, MIT, Zlib, CC0-1.0) |
| pandas | 3.1.2 | BSD-3-Clause |
| scipy | 1.18.1 | BSD-3-Clause |
| scikit-learn | 1.9.1 | BSD-3-Clause |
| matplotlib | 3.11.2 | Python Software Foundation License (matplotlib's PSF-based licence) |

## Development dependencies (installed)

| Package | Pinned version | License |
|---|---|---|
| pytest | 9.2.0 | MIT |

## Optional dependencies (not installed in this environment)

Listed in [`requirements-optional.txt`](../requirements-optional.txt); their
licenses are recorded there from upstream package metadata and should be
re-verified from the wheel if they are ever installed:

| Package | Version | License |
|---|---|---|
| onnx | 1.23.2 | Apache-2.0 |
| onnxruntime | 1.32.0 | MIT |
| tensorflow | 2.22.0 | Apache-2.0 |
| torch | 2.15.0 | BSD-3-Clause |

MICA's own code is [MIT](../LICENSE).

## Bundled third-party code inside dependencies

MICA does not vendor third-party source. The dependencies themselves ship
bundled components under their own permissive terms — for example numpy
includes LAPACK-derived code, pocketfft and x86-simd-sort, and pandas lists
its bundled licences under `LICENSES/`. All of the licences reported above,
including the bundled ones, are permissive (BSD, MIT, Apache-2.0, PSF, 0BSD,
Zlib, CC0-1.0).

## Conclusion

- No copyleft licence (GPL, LGPL, AGPL, SSPL) is present in the installed
  dependency tree or declared for the optional groups.
- Every installed dependency is redistributable under a licence compatible
  with MICA's MIT licence, including for commercial use.
- Hardware toolchains referenced by the documentation (CMSIS-NN, ESP-NN,
  TensorFlow Lite Micro) are not Python packages and are not redistributed by
  MICA; their terms are set by their upstream projects.
