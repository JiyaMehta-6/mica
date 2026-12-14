# MICA

**Microcontroller Intelligence, Computation & Analysis**

[![CI](https://github.com/JiyaMehta-6/mica/actions/workflows/ci.yml/badge.svg)](https://github.com/JiyaMehta-6/mica/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.14](https://img.shields.io/badge/python-3.14-blue.svg)](pyproject.toml)
[![tests](https://img.shields.io/badge/tests-passing-brightgreen.svg)](tests/)

Understanding, optimizing, testing and deploying machine learning on constrained hardware.

MICA is an open-source embedded ML engineering reference: a collection of
runnable experiments, measured results, reusable tooling and firmware-level
implementations covering the full lifecycle of machine learning on
microcontrollers and other resource-constrained devices.

**Who it is for:** engineers who have to justify an embedded ML decision —
which architecture, which precision, how much memory, how much latency — with a
number they can reproduce rather than one they read somewhere.

**In numbers:** 20 domains · 72 experiments · every result committed with its
config, seed, environment and immutable run id · MIT · no hardware, no
downloads, no network access required to use it.

![Accuracy after magnitude pruning](04-model-compression/experiments/magnitude-pruning/results/figures/accuracy-vs-sparsity.png)
*Example result: unstructured magnitude pruning of the shared reference CNN,
measured on desktop (`04-model-compression/experiments/magnitude-pruning`).*

It is built around a simple rule: **every claim should be reproducible, and
every number should say where it came from.**

- Not a collection of generic tutorials.
- Not a model zoo.
- Not a leaderboard.
- Not a substitute for measuring your own target.

**Start here**

| I want to | Go to |
|---|---|
| See what was actually measured | [`RESULTS.md`](RESULTS.md) — 12 headline findings with run ids |
| Run my first experiment | [`docs/getting-started.md`](docs/getting-started.md) |
| Find the experiment for a question | [`docs/cheat-sheet.md`](docs/cheat-sheet.md) |
| Check the repository is internally consistent | `python -m mica verify` |
| Understand the measurement rules | [Measurement policy](#measurement-policy) |
| Browse every experiment and run id | [`benchmarks/reports/experiment-index.md`](benchmarks/reports/experiment-index.md) |

---

## What MICA covers

MICA is organised into twenty technical domains. Each domain contains
experiments with source code, deterministic data, tests, measured results and
an analysis of the trade-offs involved.

| # | Domain | Focus | Status |
|---|---|---|---|
| 01 | [Model Architecture](01-model-architecture/) | Lightweight CNNs, depthwise separable convolutions, parameter/MAC accounting | Implemented (desktop) |
| 02 | [Model Graphs](02-model-graphs/) | ONNX/TFLite inspection, graph visualisation, operator compatibility | Implemented (desktop) |
| 03 | [Quantization](03-quantization/) | FP32/FP16/INT8/INT4, PTQ, QAT, calibration, error analysis | Implemented (desktop) |
| 04 | [Model Compression](04-model-compression/) | Structured/unstructured pruning, distillation, weight sharing | Implemented (desktop) |
| 05 | [Kernel Optimization](05-kernel-optimization/) | im2col convolution, fixed-point arithmetic, SIMD, operator fusion | Implemented (desktop) |
| 06 | [Memory Management](06-memory-management/) | SRAM/flash budgets, tensor arenas, fragmentation, OOM handling | Implemented (desktop estimates/simulations) |
| 07 | [Inference Runtime](07-inference-runtime/) | Interpreter lifecycle, operator registration, scheduling, RTOS | Implemented (desktop + simulation) |
| 08 | [Input Preprocessing](08-input-preprocessing/) | Normalisation, image transforms, FFT/MFCC, parity | Implemented (desktop) |
| 09 | [Sensor Acquisition](09-sensor-acquisition/) | ADC sampling, calibration, noise, sampling jitter | Implemented (simulated hardware) |
| 10 | [Streaming Inference](10-streaming-inference/) | Sliding/tumbling windows, circular buffers, continuous inference | Implemented (desktop) |
| 11 | [Sensor Fusion](11-sensor-fusion/) | Early/late fusion, complementary and Kalman filters | Implemented (desktop / simulated hardware) |
| 12 | [Latency Profiling](12-latency-profiling/) | P50/P90/P99, cold start, throughput, layer profiles | Implemented (desktop) |
| 13 | [Power Profiling](13-power-profiling/) | Energy per inference, sleep/wake, duty cycling, battery life | Implemented (simulated hardware) |
| 14 | [Thermal Characterization](14-thermal-characterization/) | Frequency scaling, throttling, sustained performance | Implemented (simulated hardware) |
| 15 | [Numerical Correctness](15-numerical-correctness/) | FP32 vs integer parity, accumulation error, saturation | Implemented (desktop) |
| 16 | [Functional Testing](16-functional-testing/) | Unit/integration tests, golden datasets, regression reports | Implemented (desktop) |
| 17 | [Robustness Testing](17-robustness-testing/) | Noise, missing data, OOD inputs, drift, confidence degradation | Implemented (desktop) |
| 18 | [Stress, Fuzz & Endurance](18-stress-fuzz-endurance/) | Soak tests, fuzzing, leak detection, resource exhaustion | Implemented (desktop) |
| 19 | [Fault Tolerance](19-fault-tolerance/) | Watchdogs, fault injection, brownout, safe states, recovery time | Implemented (simulated hardware + desktop) |
| 20 | [Deployment & Security](20-deployment-portability-security/) | TFLM, CMSIS-NN, ESP-NN, OTA, signing, rollback | Implemented (desktop) |

**Status legend:** Planned → In progress → Implemented (desktop) → Hardware
validated. A domain is never marked implemented before its experiments, tests,
results and documentation are committed. See [`ROADMAP.md`](ROADMAP.md).

> **Measurement note.** Most experiments run on a desktop CPU and are labelled
> `desktop`. They test algorithms, numerics, memory models and methodology —
> not microcontroller speed. Hardware results are only published with board,
> clock, framework, compiler flags and measurement method recorded.

## Repository map

```text
mica/
├── src/mica/                  Shared Python package (experiment lifecycle, metrics, data)
├── docs/                      Setup, architecture, methodology, glossary, references
├── 01-model-architecture/     Domain directories, each with experiments/
├── ...
├── 20-deployment-portability-security/
├── shared/
│   ├── reference-models/      Small models used by more than one domain
│   ├── synthetic-data/        Deterministic data generators and samples
│   ├── test-utilities/        Golden files and test helpers
│   ├── firmware-common/       Portable C helpers for embedded examples
│   └── benchmark-schema/      JSON Schema for result documents
├── tools/                     CLI, inspector, estimators and report generator
├── benchmarks/                Hardware profiles, model catalogues, raw results, reports
└── examples/                  End-to-end audio, image and sensor applications
```

Each experiment follows the same layout:

```text
<domain>/experiments/<experiment>/
├── README.md          Objective, theory, method, results, limitations, references
├── experiment.py      Runnable implementation using mica.experiment
├── config.json        Seeds and parameters
├── tests/             Independent correctness checks
└── results/           latest.json, runs/, metrics.csv, figures/
```

## Quick start

MICA uses the project's existing Python virtual environment. No dependency is
installed globally.

```powershell
# Windows PowerShell
.\.venv\Scripts\python.exe -m mica doctor
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m mica verify
.\.venv\Scripts\python.exe -m mica list
```

```bash
# POSIX
.venv/bin/python -m mica doctor
.venv/bin/python -m pytest
.venv/bin/python -m mica verify
.venv/bin/python -m mica list
```

Install the pinned core dependencies if needed:

```bash
uv pip install --python .venv/bin/python -r requirements.txt
```

Optional dependencies (ONNX, TensorFlow, PyTorch) are intentionally separate;
install only what an experiment requires. See
[`docs/software-setup.md`](docs/software-setup.md).

## Running experiments

```bash
# Discover domains and their implementation status
mica list

# Inspect one domain
mica info quantization

# Run a specific experiment
mica run quantization --experiment int8-affine

# Override the seed or configuration
mica run latency-profiling --experiment steady-state --seed 123
```

When the `mica` console script is not on `PATH`, use
`python -m mica <command>`.

Every run writes:

| File | Purpose |
|---|---|
| `results/latest.json` | Complete record: config, environment, metrics, measurements |
| `results/runs/<run-id>.json` | Immutable per-run copy |
| `results/metrics.csv` | Long-format scalar metrics for analysis and regression |
| `results/figures/` | Generated plots (where applicable) |

## Measurement policy

MICA distinguishes three measurement classes:

| Class | Meaning | What it can support |
|---|---|---|
| `desktop` | Host CPU, NumPy/Python or a desktop runtime | Algorithmic, numerical and methodology comparisons |
| `simulated-hardware` | An explicit target model (clock, memory, energy) | Budget exploration; not silicon data |
| `hardware` | Physical board with recorded provenance | Deployment claims for that board and configuration |

Minimum reporting for latency: sample count, mean, standard deviation, P50,
P90, P99, minimum, maximum, clock or frequency, input shape and iteration
count. Full methodology: [`docs/benchmark-methodology.md`](docs/benchmark-methodology.md).

## Hardware compatibility

MICA's core experiments require no hardware. Embedded examples target common,
freely supported boards:

| Board family | Core | Typical use |
|---|---|---|
| Arduino Nano 33 BLE Sense | nRF52840 (Cortex-M4F) | TFLM, CMSIS-NN, sensors |
| ESP32-S3 DevKit | Xtensa LX7 dual-core | ESP-NN, ESP-IDF, Wi-Fi OTA |
| STM32 Nucleo-F411RE | Cortex-M4F | CMSIS-NN, bare-metal timing |
| Raspberry Pi Pico | RP2040 (dual Cortex-M0+) | Portable C kernels, streaming |
| Desktop / CI | x86-64 or ARM64 | Reference behaviour, simulation |

No purchase is required to use the repository. Hardware setup, wiring and
safety notes: [`docs/hardware-setup.md`](docs/hardware-setup.md).

## Documentation

| Document | Contents |
|---|---|
| [Getting started](docs/getting-started.md) | Environment, first experiment, troubleshooting |
| [Cheat sheet](docs/cheat-sheet.md) | "I want to know X" → the experiment that answers it |
| [Architecture](docs/architecture.md) | Package layout, experiment lifecycle, result schema |
| [Software setup](docs/software-setup.md) | Pinned dependencies, optional toolchains, licenses |
| [Hardware setup](docs/hardware-setup.md) | Boards, wiring, serial capture, current measurement |
| [Experiment guidelines](docs/experiment-guidelines.md) | Required files, review checklist, reproducibility |
| [Benchmark methodology](docs/benchmark-methodology.md) | Timing, memory, power and reporting rules |
| [Glossary](docs/glossary.md) | Embedded ML terminology |
| [References](docs/references.md) | Papers, specifications and tool documentation |
| [Headline results](RESULTS.md) | Twelve measured findings with run ids and measurement classes |
| [Experiment index](benchmarks/reports/experiment-index.md) | Every experiment, run id and key metric (generated) |

## Shared tools

The `mica` CLI also exposes the tools used across domains. They read committed
artefacts and compute from explicit inputs; none of them measures a target.

```bash
# Model metadata, layers, operators and digest (.npz or ONNX)
python -m mica inspect shared/reference-models/image-tiny-cnn.npz

# Parameter, activation and arena estimates at 4/8/16/32 bits
python -m mica estimate image-tiny-cnn --bits 8

# Latency percentiles from a committed result, JSON or CSV
python -m mica analyze 12-latency-profiling/experiments/steady-state/results/latest.json

# Duty-cycle current, energy per cycle and battery life
python -m mica power --active-current 25 --sleep-current 0.02 \
  --active-ms 20 --period-ms 1000 --battery-mah 200 --derating 0.85

# Regenerate benchmarks/reports/ and benchmarks/models/model-catalog.json
python -m mica report
python -m mica catalog

# Verify every committed result: required files, run copies, measurement
# kind, and hardware provenance where a hardware result exists
python -m mica verify

# One table of all experiments: domain, kind, run id and metric count
python -m mica benchmark
python -m mica benchmark --domain quantization --json
```

Continuous integration runs the test suite, `mica verify` and
[`tools/check_links.py`](tools/check_links.py) (an offline relative-link
check over every Markdown file) on every push.

Thin scripts with the same behaviour live in [`tools/`](tools/). Runnable
end-to-end examples live in [`examples/`](examples/): image classification with
the reference CNN, tone classification from FFT features, and vibration anomaly
detection. Cross-experiment indexes, the model catalogue and hardware profiles
are in [`benchmarks/`](benchmarks/).

## Implementation status

All twenty domains are implemented as desktop or simulated-hardware experiments
with committed results, figures where applicable, and regression tests. The
shared tooling, model catalogue, experiment index and three end-to-end examples
are also in place. No domain is marked hardware validated: that requires a
physical board and recorded provenance. See [`ROADMAP.md`](ROADMAP.md).

## Contributing

Contributions are welcome. Read [`CONTRIBUTING.md`](CONTRIBUTING.md) and
[`docs/experiment-guidelines.md`](docs/experiment-guidelines.md) first. The
short version: keep experiments small, measured, tested and reproducible; do
not add paid services, hidden network dependencies or unverified numbers.

## License

MIT — see [`LICENSE`](LICENSE).

## Acknowledgements

MICA builds on openly documented work from the TinyML community, including
TensorFlow Lite Micro, CMSIS-NN, ESP-NN, ONNX and the research cited in
[`docs/references.md`](docs/references.md). Those projects remain under their
own licenses; MICA does not redistribute their code.
