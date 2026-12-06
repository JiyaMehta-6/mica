"""Registry of the twenty MICA technical domains.

The registry is intentionally a plain Python table: it is small, reviewable,
and importable without third-party packages. Statuses are updated only when
the corresponding implementation, tests and documentation exist.

Status vocabulary
-----------------
``planned``
    Scope documented; no experiment implemented.
``in-progress``
    At least one experiment implemented, not yet fully validated.
``implemented``
    Domain experiments, tests and analysis complete for the desktop target.
``hardware-validated``
    At least one experiment reproduced on physical hardware with recorded
    board, clock, toolchain and measurement method.
"""

from __future__ import annotations

from dataclasses import dataclass

VALID_STATUSES = ("planned", "in-progress", "implemented", "hardware-validated")


@dataclass(frozen=True)
class Domain:
    number: str
    slug: str
    title: str
    summary: str
    status: str = "planned"

    @property
    def directory(self) -> str:
        return f"{self.number}-{self.slug}"

    @property
    def experiment_root(self) -> str:
        return f"{self.directory}/experiments"


DOMAINS: tuple[Domain, ...] = (
    Domain(
        "01",
        "model-architecture",
        "Model Architecture & Design",
        "Lightweight CNNs, depthwise separable convolutions, parameter/MAC "
        "accounting and accuracy-versus-cost architecture selection.",
        status="implemented",
    ),
    Domain(
        "02",
        "model-graphs",
        "Model Graphs & Interoperability",
        "ONNX/TFLite inspection, graph visualisation, static shape inference, "
        "unsupported-operator detection and conversion checks.",
        status="implemented",
    ),
    Domain(
        "03",
        "quantization",
        "Quantization & Numerical Representation",
        "FP32/FP16/INT8/INT4 representations, post-training and "
        "quantization-aware methods, calibration and error analysis.",
        status="implemented",
    ),
    Domain(
        "04",
        "model-compression",
        "Model Compression & Reduction",
        "Structured/unstructured pruning, sparsity, distillation, weight "
        "sharing and low-rank factorisation with accuracy accounting.",
        status="implemented",
    ),
    Domain(
        "05",
        "kernel-optimization",
        "Operator & Kernel Optimization",
        "Reference versus im2col convolution, fixed-point arithmetic, SIMD "
        "concepts, operator fusion and CMSIS-NN/ESP-NN mappings.",
        status="implemented",
    ),
    Domain(
        "06",
        "memory-management",
        "Memory Management",
        "SRAM/flash budgeting, tensor arenas, peak activation memory, buffer "
        "reuse, fragmentation and out-of-memory behaviour.",
        status="implemented",
    ),
    Domain(
        "07",
        "inference-runtime",
        "Inference Runtime & Scheduling",
        "Interpreter lifecycle, operator registration, scheduling, RTOS "
        "integration patterns, concurrency and deadline analysis.",
        status="implemented",
    ),
    Domain(
        "08",
        "input-preprocessing",
        "Input Pipeline & Preprocessing",
        "Normalisation, image transforms, FFT/MFCC, integer preprocessing and "
        "training/deployment parity.",
        status="implemented",
    ),
    Domain(
        "09",
        "sensor-acquisition",
        "Sensor Acquisition & Calibration",
        "ADC sampling, rates and jitter, calibration, offset correction, "
        "noise characterisation and bus-level considerations.",
        status="implemented",
    ),
    Domain(
        "10",
        "streaming-inference",
        "Streaming Inference",
        "Sliding/tumbling windows, circular buffers, continuous inference, "
        "segmentation and missing-sample behaviour.",
        status="implemented",
    ),
    Domain(
        "11",
        "sensor-fusion",
        "Sensor Fusion",
        "Early/late fusion, accelerometer-gyroscope fusion, complementary and "
        "Kalman filters, synchronisation and computational cost.",
        status="implemented",
    ),
    Domain(
        "12",
        "latency-profiling",
        "Latency & Throughput Profiling",
        "P50/P90/P99 latency, cold versus steady state, throughput, layer "
        "profiles, worst-case execution and deadline analysis.",
        status="implemented",
    ),
    Domain(
        "13",
        "power-profiling",
        "Power & Energy Profiling",
        "Active/idle power, energy per inference, sleep/wake costs, duty "
        "cycling, current measurement and battery-life estimation.",
        status="implemented",
    ),
    Domain(
        "14",
        "thermal-characterization",
        "Thermal & Frequency Characterization",
        "Frequency scaling, thermal behaviour, throttling, clock "
        "configuration and sustained inference performance.",
        status="implemented",
    ),
    Domain(
        "15",
        "numerical-correctness",
        "Numerical Correctness & Model Parity",
        "Desktop/embedded parity, integer versus float comparison, "
        "accumulation error, overflow, rounding and saturation.",
        status="implemented",
    ),
    Domain(
        "16",
        "functional-testing",
        "Functional & Regression Testing",
        "Unit/integration tests, known-input/known-output cases, boundary "
        "tests, golden datasets and firmware regression reporting.",
        status="implemented",
    ),
    Domain(
        "17",
        "robustness-testing",
        "Robustness & Distribution Shift",
        "Noise injection, missing data, out-of-distribution inputs, drift "
        "detection, confidence degradation and robustness evaluation.",
        status="implemented",
    ),
    Domain(
        "18",
        "stress-fuzz-endurance",
        "Stress, Fuzz & Endurance Testing",
        "Soak tests, randomised inputs, protocol fuzzing, leak detection, "
        "resource exhaustion, re-initialisation and failure rates.",
        status="implemented",
    ),
    Domain(
        "19",
        "fault-tolerance",
        "Fault Tolerance & Recovery",
        "Watchdogs, fault injection, reset/brownout handling, inference "
        "timeouts, safe states and recovery-time measurement.",
        status="implemented",
    ),
    Domain(
        "20",
        "deployment-portability-security",
        "Deployment, Portability & Security",
        "TFLM/CMSIS-NN/ESP-NN deployment, portable builds, model versioning, "
        "OTA updates, integrity, signing, rollback and compatibility.",
        status="implemented",
    ),
)


def find_domain(query: str) -> Domain | None:
    """Resolve a domain by number, slug, directory name or title prefix."""
    query = query.strip().lower()
    for domain in DOMAINS:
        candidates = {
            domain.number,
            domain.slug,
            domain.directory.lower(),
            domain.title.lower(),
            f"{domain.number}-{domain.slug}",
        }
        if query in candidates:
            return domain
    matches = [
        domain
        for domain in DOMAINS
        if domain.slug.startswith(query) or domain.title.lower().startswith(query)
    ]
    return matches[0] if len(matches) == 1 else None
