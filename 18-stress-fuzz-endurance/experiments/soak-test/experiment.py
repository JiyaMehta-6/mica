"""Short soak test with a clean run and a controlled-leak control.

Both modes run the reference CNN continuously over a rotating fixed input set,
checking output digests and drift. The second mode retains a 4 KiB array per
iteration to prove that the heap signal can detect growth of a known size. The
clean mode's growth is the actual observation.

This is a desktop software soak of a few seconds, not an hours-long firmware
endurance test. The heap signal is Python ``tracemalloc``, not process RSS.
"""

from __future__ import annotations

import gc
import time
import tracemalloc

import numpy as np

from mica.experiment import ExperimentSpec, RunOutput, main
from mica.plotting import plot_series
from mica.reference_models import load_reference_model
from mica.testing import sha256_arrays

SPEC = ExperimentSpec(
    domain="18-stress-fuzz-endurance",
    slug="soak-test",
    title="Short soak test with a controlled-leak control",
    description=(
        "Run continuous inference over rotating inputs, check output digests "
        "and drift, and compare clean heap growth with a known controlled leak."
    ),
    kind="desktop",
    default_seed=2026,
)


def run_mode(
    model,
    inputs: list[np.ndarray],
    *,
    iterations: int,
    block_size: int,
    warmup: int,
    leak_elements: int,
) -> dict:
    retained: list[np.ndarray] = []
    expected_digests: dict[int, str] = {}
    first_logits: dict[int, np.ndarray] = {}
    digest_mismatches = 0
    max_drift = 0.0
    times_ms: list[float] = []
    heap_samples: list[int] = []
    block_latencies: list[float] = []

    tracemalloc.start()
    for index in range(warmup):
        model.forward(inputs[index % len(inputs)], cache=False)
    gc.collect()
    baseline_heap, _ = tracemalloc.get_traced_memory()

    for iteration in range(iterations):
        input_index = iteration % len(inputs)
        sample = inputs[input_index]
        started = time.perf_counter()
        logits = model.forward(sample, cache=False)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        times_ms.append(elapsed_ms)

        digest = sha256_arrays({"logits": logits})
        if input_index not in expected_digests:
            expected_digests[input_index] = digest
            first_logits[input_index] = logits.copy()
        else:
            if digest != expected_digests[input_index]:
                digest_mismatches += 1
            drift = float(np.max(np.abs(logits - first_logits[input_index])))
            max_drift = max(max_drift, drift)

        if leak_elements > 0:
            retained.append(np.zeros(leak_elements, dtype=np.float32))

        if (iteration + 1) % block_size == 0 or iteration == iterations - 1:
            gc.collect()
            current, _ = tracemalloc.get_traced_memory()
            heap_samples.append(current)

    gc.collect()
    final_heap, peak_heap = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # Compute block statistics after tracing stops: the first NumPy median call
    # allocates a large internal buffer, which would otherwise appear as heap
    # growth caused by the model.
    block_latencies = []
    for start in range(0, len(times_ms), block_size):
        block = np.asarray(times_ms[start : start + block_size], dtype=np.float64)
        block_latencies.append(float(np.median(block)))

    heap_growth = final_heap - baseline_heap
    return {
        "heap_growth_bytes": int(heap_growth),
        "baseline_heap_bytes": int(baseline_heap),
        "final_heap_bytes": int(final_heap),
        "peak_heap_bytes": int(peak_heap),
        "digest_mismatches": int(digest_mismatches),
        "max_output_drift": max_drift,
        "heap_samples": heap_samples,
        "block_p50_ms": block_latencies,
        "retained_arrays": len(retained),
        "iteration_p50_ms": float(np.median(times_ms)),
        "iteration_p99_ms": float(np.percentile(times_ms, 99)),
        "retained": retained,
    }


def run(context):
    config = context.config
    iterations = int(config.get("iterations", 800))
    block_size = int(config.get("block_size", 50))
    n_inputs = int(config.get("n_inputs", 8))
    warmup = int(config.get("warmup", 20))
    leak_elements = int(config.get("leak_buffer_elements", 1024))

    model, metadata = load_reference_model(str(config.get("model", "image-tiny-cnn")))
    inputs = [
        context.rng.standard_normal((1, 1, 8, 8)).astype(np.float32)
        for _ in range(n_inputs)
    ]

    clean = run_mode(
        model,
        inputs,
        iterations=iterations,
        block_size=block_size,
        warmup=warmup,
        leak_elements=0,
    )
    clean_retained = clean.pop("retained")
    del clean_retained

    leaky = run_mode(
        model,
        inputs,
        iterations=iterations,
        block_size=block_size,
        warmup=warmup,
        leak_elements=leak_elements,
    )
    retained = leaky.pop("retained")
    expected_leak_bytes = len(retained) * leak_elements * 4
    del retained
    gc.collect()

    rows = [
        {
            "mode": "clean",
            "iterations": iterations,
            "heap_growth_bytes": clean["heap_growth_bytes"],
            "expected_leak_bytes": 0,
            "digest_mismatches": clean["digest_mismatches"],
            "max_output_drift": clean["max_output_drift"],
            "iteration_p50_ms": clean["iteration_p50_ms"],
            "iteration_p99_ms": clean["iteration_p99_ms"],
        },
        {
            "mode": "controlled-leak",
            "iterations": iterations,
            "heap_growth_bytes": leaky["heap_growth_bytes"],
            "expected_leak_bytes": int(expected_leak_bytes),
            "digest_mismatches": leaky["digest_mismatches"],
            "max_output_drift": leaky["max_output_drift"],
            "iteration_p50_ms": leaky["iteration_p50_ms"],
            "iteration_p99_ms": leaky["iteration_p99_ms"],
        },
    ]

    blocks = list(range(block_size, iterations + 1, block_size))
    heap_figure = plot_series(
        blocks,
        {
            "clean": clean["heap_samples"],
            "controlled leak": leaky["heap_samples"],
        },
        context.figure_path("heap-growth.png"),
        title="Python heap during continuous inference (desktop)",
        xlabel="iteration",
        ylabel="tracemalloc current (bytes)",
    )
    latency_figure = plot_series(
        blocks,
        {"clean block median": clean["block_p50_ms"]},
        context.figure_path("block-latency.png"),
        title="Median inference latency by block (desktop)",
        xlabel="iteration",
        ylabel="median latency (ms)",
    )

    detector_sensitivity = (
        leaky["heap_growth_bytes"] / clean["heap_growth_bytes"]
        if clean["heap_growth_bytes"] > 0
        else None
    )

    metrics = {
        "iterations_per_mode": {
            "value": iterations,
            "unit": "iterations",
            "direction": "neutral",
        },
        "clean_heap_growth_bytes": {
            "value": clean["heap_growth_bytes"],
            "unit": "bytes (Python heap)",
            "direction": "lower",
        },
        "controlled_leak_growth_bytes": {
            "value": leaky["heap_growth_bytes"],
            "unit": "bytes (Python heap)",
            "direction": "lower",
        },
        "controlled_leak_expected_bytes": {
            "value": int(expected_leak_bytes),
            "unit": "bytes",
            "direction": "neutral",
        },
        "leak_recovery_ratio": {
            "value": leaky["heap_growth_bytes"] / max(1, expected_leak_bytes),
            "unit": "ratio",
            "direction": "higher",
        },
        "detector_ratio": {
            "value": detector_sensitivity,
            "unit": "ratio",
            "direction": "higher",
        },
        "clean_digest_mismatches": {
            "value": clean["digest_mismatches"],
            "unit": "count",
            "direction": "lower",
        },
        "clean_max_output_drift": {
            "value": clean["max_output_drift"],
            "unit": "logit units",
            "direction": "lower",
        },
        "clean_iteration_p50_ms": {
            "value": clean["iteration_p50_ms"],
            "unit": "ms (desktop)",
            "direction": "lower",
        },
        "clean_iteration_p99_ms": {
            "value": clean["iteration_p99_ms"],
            "unit": "ms (desktop)",
            "direction": "lower",
        },
    }

    notes = [
        "Short desktop soak: hundreds of iterations over seconds, not an hours-long firmware endurance run.",
        "Inputs rotate over a fixed seeded set; every input has a recorded first output digest and drift is measured against it.",
        "The controlled-leak mode retains one 4 KiB float32 array per iteration. Its heap growth validates that tracemalloc sees a leak of known size.",
        "The clean mode is the observation; a small residual growth can be interpreter or allocator behaviour and is not by itself proof of a model leak.",
        "tracemalloc covers Python allocations only. Native NumPy buffers, file mappings and allocator arenas may not appear; process RSS was not measured.",
        "timing is a desktop host measurement and is not MCU latency or a worst-case bound.",
        f"Reference model SHA-256: {metadata['sha256'][:16]}...",
    ]

    return RunOutput(
        metrics=metrics,
        measurements=rows,
        artifacts=[heap_figure, latency_figure],
        notes=notes,
        config={
            "iterations": iterations,
            "block_size": block_size,
            "n_inputs": n_inputs,
            "warmup": warmup,
            "leak_buffer_elements": leak_elements,
            "reference_model_sha256": metadata["sha256"],
        },
    )


if __name__ == "__main__":
    main(SPEC, run, __file__)
