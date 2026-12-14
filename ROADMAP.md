# MICA Roadmap

The roadmap tracks implementation, not aspiration. A domain moves to
**Implemented** only when its experiments, tests, results and documentation are
committed. **Hardware validated** requires a physical board, recorded clock and
toolchain, and a measurement method.

Status legend: **Planned** · **In progress** · **Implemented** · **Hardware validated**

## Phase 1 — Foundation

| Item | Status |
|---|---|
| Repository structure and conventions | Implemented |
| Existing virtual environment detection (`mica doctor`) | Implemented |
| Result schema and environment capture | Implemented |
| Deterministic synthetic data generators | Implemented |
| Timing and statistical utilities | Implemented |
| Experiment lifecycle and CLI discovery | Implemented |
| Core documentation and contribution standards | Implemented |
| Automated foundation tests | Implemented |

## Phase 2 — First functional release

Priority domains, implemented as measured desktop experiments with tests.

| Domain | Status |
|---|---|
| 01 Model Architecture & Design | Implemented (desktop) |
| 03 Quantization & Numerical Representation | Implemented (desktop) |
| 04 Model Compression & Reduction | Implemented (desktop) |
| 06 Memory Management | Implemented (desktop estimates/simulations) |
| 12 Latency & Throughput Profiling | Implemented (desktop) |
| 16 Functional & Regression Testing | Implemented (desktop) |
| 18 Stress, Fuzz & Endurance Testing | Implemented (desktop) |

## Phase 3 — Embedded integration

| Item | Status |
|---|---|
| Portable C reference kernels | Planned |
| TFLite Micro / LiteRT Micro integration | Planned |
| CMSIS-NN and ESP-NN mapping notes | Planned |
| Firmware builds (PlatformIO/ESP-IDF/CMake) | Planned |
| Serial log capture and hardware result ingestion | Planned |
| Board measurement protocol (GPIO, current shunt) | Planned |

## Phase 4 — Remaining domains

| Domain | Status |
|---|---|
| 02 Model Graphs & Interoperability | Implemented (desktop) |
| 05 Operator & Kernel Optimization | Implemented (desktop) |
| 07 Inference Runtime & Scheduling | Implemented (desktop + simulation) |
| 08 Input Pipeline & Preprocessing | Implemented (desktop) |
| 09 Sensor Acquisition & Calibration | Implemented (simulated hardware) |
| 10 Streaming Inference | Implemented (desktop) |
| 11 Sensor Fusion | Implemented (desktop / simulated hardware) |
| 13 Power & Energy Profiling | Implemented (simulated hardware) |
| 14 Thermal & Frequency Characterization | Implemented (simulated hardware) |
| 15 Numerical Correctness & Model Parity | Implemented (desktop) |
| 17 Robustness & Distribution Shift | Implemented (desktop) |
| 19 Fault Tolerance & Recovery | Implemented (simulated hardware + desktop) |
| 20 Deployment, Portability & Security | Implemented (desktop) |

## Phase 5 — Shared tooling

| Tool | Status |
|---|---|
| MICA CLI (`list`, `info`, `run`, `doctor`, `inspect`, `estimate`, `analyze`, `power`, `report`, `catalog`, `verify`, `benchmark`) | Implemented |
| Model inspector (MICA `.npz` and ONNX) | Implemented |
| Memory estimator | Implemented |
| Latency analyzer | Implemented |
| Power analyzer | Implemented |
| Report generator and model catalogue | Implemented |
| End-to-end examples (image, audio, sensor) | Implemented |
| Offline Markdown link check (`tools/check_links.py`) | Implemented |
| Serial log parser | Planned |
| Benchmark aggregation and `mica benchmark` | Implemented |

## Phase 6 — Validation

| Item | Status |
|---|---|
| Full test suite | Implemented (runs in CI on every push) |
| Reproduce every documented experiment | In progress (spot re-runs committed; `mica verify` checks completeness) |
| Dependency license audit | Implemented ([`docs/license-audit.md`](docs/license-audit.md)) |
| Link and documentation check | Implemented (`tools/check_links.py`, runs in CI) |
| Hardware result review and provenance audit | Implemented (provenance enforced by `mica verify`; no hardware results published) |

## Explicit non-goals

- A hosted service, dashboard or model zoo with paid hosting.
- Automatic downloads of large datasets or pretrained models.
- Claims of microcontroller performance from desktop measurements.
- Supporting every framework. Each experiment uses the smallest dependency set.
