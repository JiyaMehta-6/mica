# Software Setup

MICA runs on an existing project virtual environment. This document lists the
verified dependency set, optional frameworks and embedded toolchains, with
licenses and installation notes. Everything required for the core experiments
is free and open source.

## Python environment

| Item | Value |
|---|---|
| Interpreter | Python 3.14.7 (existing `.venv`) |
| Environment manager | `uv` |
| Package install | `uv pip install --python <venv-python> …` |
| Global changes | None |

The environment intentionally does not include `pip`; use `uv pip`. Do not run
`python -m venv`, `virtualenv` or `conda create`.

### Core dependencies

| Package | Version | License | Purpose |
|---|---|---|---|
| NumPy | 2.5.5 | BSD-3-Clause | Arrays, reference numerics, kernels |
| pandas | 3.1.2 | BSD-3-Clause | Result tables and analysis |
| Matplotlib | 3.11.2 | PSF-based (Matplotlib license) | Plots |
| SciPy | 1.18.1 | BSD-3-Clause | Signal processing, FFT, filters |
| scikit-learn | 1.9.1 | BSD-3-Clause | Classical baselines and metrics |
| pytest | 9.2.0 | MIT | Tests |

### Optional Python dependencies

| Package | Version | License | Used by |
|---|---|---|---|
| ONNX | 1.23.2 | Apache-2.0 | Graph inspection, interchange |
| onnxruntime | 1.32.0 | MIT | Reference ONNX execution |
| TensorFlow | 2.22.0 | Apache-2.0 | Keras, TFLite conversion/inference |
| PyTorch | 2.15.0 | BSD-3-Clause | Selected training experiments |

None require an account, billing information or a remote service at runtime.
TensorFlow and PyTorch are large; install them only for experiments that state
a dependency on them.

```bash
# Core
uv pip install --python .venv/bin/python -r requirements.txt

# ONNX
uv pip install --python .venv/bin/python -r requirements-optional.txt

# Tests
uv pip install --python .venv/bin/python -r requirements-dev.txt
```

## Embedded toolchains (optional)

These are only needed for Phase 3 firmware examples. None are required to run
the Python experiments.

### Arm GNU Toolchain

- **Purpose:** compile Cortex-M firmware and portable C kernels.
- **License:** GPLv3 with the GNU Toolchain Exception for embedded use.
- **Platforms:** Windows, Linux, macOS.
- **Source:** <https://developer.arm.com/downloads/-/arm-gnu-toolchain-downloads>
- **No account required.**

Verify:

```bash
arm-none-eabi-gcc --version
```

### CMake

- **Purpose:** cross-platform firmware builds.
- **License:** BSD-3-Clause.
- **Source:** <https://cmake.org/download/>

### PlatformIO

- **Purpose:** board definitions, upload, serial monitor.
- **License:** Apache-2.0 (PlatformIO Core).
- **Source:** <https://platformio.org/>
- **Note:** the registry may download board packages on first build; that is a
  build-time toolchain fetch, not a runtime dependency of MICA.

### ESP-IDF

- **Purpose:** ESP32-S3 builds, ESP-NN integration, OTA work.
- **License:** Apache-2.0.
- **Source:** <https://docs.espressif.com/projects/esp-idf/en/latest/esp32s3/>

### TensorFlow Lite Micro / LiteRT Micro

- **Purpose:** microcontroller interpreter and kernels.
- **License:** Apache-2.0.
- **Source:** <https://github.com/tensorflow/tflite-micro>
- **Note:** the project naming is changing across releases; MICA records the
  exact commit or release used in each hardware experiment.

### CMSIS-NN

- **Purpose:** Arm Cortex-M optimised neural-network kernels.
- **License:** Apache-2.0.
- **Source:** <https://github.com/ARM-software/CMSIS-NN>

### ESP-NN

- **Purpose:** Espressif optimised kernels for ESP32-family cores.
- **License:** Apache-2.0.
- **Source:** <https://github.com/espressif/esp-nn>

## Licenses and cost audit

MICA's rule is: if a component is required for a core experiment, it must be
free to use, installable without an account and usable offline after
installation.

Checked categories:

| Category | Status |
|---|---|
| Python libraries above | Free, OSI-approved licenses |
| Compilers and build tools | Free, no account |
| Embedded SDKs | Apache-2.0 / permissive |
| Datasets | Generated locally; no paid data |
| Model hosting | None; models are created by experiments |
| Analytics/telemetry | None |
| Cloud services | Not used |

If an experiment would require a paid tool or a metered cloud service, it is
out of scope. A free alternative or a local simulation is documented instead.

## Version pinning policy

- Core versions are pinned in `requirements.txt` and `pyproject.toml`.
- Optional versions are pinned in `requirements-optional.txt`.
- Do not upgrade packages as a side effect of an unrelated change.
- Record framework versions in hardware experiment provenance; C toolchains are
  recorded by exact version string (`arm-none-eabi-gcc 13.2.1`).

## Verification

```bash
.venv/bin/python -m mica doctor
.venv/bin/python -m pytest
```

`mica doctor` marks missing core packages. Optional packages show as
`not installed`, which is not an error unless the experiment requires them.
