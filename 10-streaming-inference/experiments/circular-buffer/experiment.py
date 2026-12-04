"""Validate a fixed-capacity ring buffer and measure its push cost.

The buffer is compared with ``collections.deque(maxlen=capacity)`` on several
random streams. Both must retain exactly the same newest samples and count the
same number of overwritten values. The push cost is then measured in a steady
full-buffer state, where every push also advances the start index.

This is a host Python measurement. The point is the semantics and the absence
of allocation, not an MCU cycle count.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from mica.benchmarking import measure_latency_ns, summarize_latency_ms
from mica.experiment import ExperimentSpec, RunOutput, main
from mica.plotting import plot_bars
from mica.streaming import CircularBuffer

SPEC = ExperimentSpec(
    domain="10-streaming-inference",
    slug="circular-buffer",
    title="Fixed-capacity circular buffer semantics and cost",
    description=(
        "Compare a preallocated ring buffer with deque(maxlen) on random "
        "streams, then measure steady-state push cost and footprint."
    ),
    kind="desktop",
    default_seed=2026,
)


def run(context):
    config = context.config
    capacity = int(config.get("capacity", 256))
    pushes = int(config.get("pushes", 10000))
    sequences = int(config.get("sequences", 5))
    iterations = int(config.get("iterations", 120))
    warmup = int(config.get("warmup", 10))
    inner_loops = int(config.get("inner_loops", 500))

    rng = np.random.default_rng(context.seed)
    rows = []
    total_mismatches = 0
    for sequence in range(sequences):
        values = rng.normal(0.0, 1.0, size=pushes)
        buffer = CircularBuffer(capacity)
        reference: deque[float] = deque(maxlen=capacity)
        overwritten = 0
        for value in values:
            overwritten += int(buffer.push(float(value)))
            reference.append(float(value))
        mismatches = int(
            np.sum(
                np.abs(
                    buffer.to_array()
                    - np.asarray(reference, dtype=np.float32).astype(np.float64)
                )
                > 1e-6
            )
        )
        total_mismatches += mismatches
        rows.append(
            {
                "kind": "sequence",
                "sequence": sequence,
                "pushes": pushes,
                "capacity": capacity,
                "overwritten": overwritten,
                "final_count": buffer.count,
                "mismatches": mismatches,
                "dropped_counter_matches": buffer.dropped == overwritten,
            }
        )

    steady = CircularBuffer(capacity)
    steady.push_many(rng.normal(0.0, 1.0, size=capacity))
    samples = measure_latency_ns(
        lambda: steady.push(1.0),
        iterations=iterations,
        warmup=warmup,
        inner_loops=inner_loops,
    )
    summary = summarize_latency_ms(samples)
    p50_ns = summary["p50_ms"] * 1e6

    # Underrun and overwrite probes, reported as explicit values.
    short = CircularBuffer(8)
    short.push_many(np.arange(5, dtype=np.float64))
    underrun_values = short.latest(8)
    short.push_many(np.arange(5, 11, dtype=np.float64))
    overwrite_values = short.to_array()

    figure = plot_bars(
        ["p50", "p90", "p99"],
        [summary["p50_ms"], summary["p90_ms"], summary["p99_ms"]],
        context.figure_path("push-latency.png"),
        title="Steady-state circular buffer push cost (desktop)",
        ylabel="latency (ms)",
    )

    metrics = {
        "capacity": {
            "value": capacity,
            "unit": "samples",
            "direction": "neutral",
        },
        "pushes_per_sequence": {
            "value": pushes,
            "unit": "pushes",
            "direction": "neutral",
        },
        "sequences": {
            "value": sequences,
            "unit": "sequences",
            "direction": "neutral",
        },
        "total_mismatches": {
            "value": total_mismatches,
            "unit": "samples",
            "direction": "lower",
        },
        "expected_overwrites": {
            "value": max(0, pushes - capacity) * sequences,
            "unit": "pushes",
            "direction": "neutral",
        },
        "buffer_bytes": {
            "value": capacity * 4,
            "unit": "bytes",
            "direction": "lower",
        },
        "p50_push_ns": {
            "value": p50_ns,
            "unit": "ns (desktop)",
            "direction": "lower",
        },
        "p99_push_ns": {
            "value": summary["p99_ms"] * 1e6,
            "unit": "ns (desktop)",
            "direction": "lower",
        },
        "pushes_per_second": {
            "value": 1e9 / p50_ns,
            "unit": "pushes/s (desktop)",
            "direction": "higher",
        },
        "underrun_returns_available": {
            "value": int(underrun_values.size),
            "unit": "samples",
            "direction": "neutral",
        },
        "overwrite_head_value": {
            "value": float(overwrite_values[0]),
            "unit": "sample value",
            "direction": "neutral",
        },
        "overwrite_tail_value": {
            "value": float(overwrite_values[-1]),
            "unit": "sample value",
            "direction": "neutral",
        },
    }

    notes = [
        "The ring buffer allocates its backing array once; push and latest use modular indexing and copies only when the caller asks for a contiguous view.",
        "Overwrite-oldest semantics are compared against collections.deque(maxlen=capacity) on five independent random streams.",
        "The measured push cost is a Python method call in steady state where the buffer is already full; it includes the overwrite bookkeeping.",
        "The 4-byte element size assumes float32 sample storage. The Python object overhead is not included.",
        "No interrupt, DMA, lock, ISR-to-thread hand-off or MCU memory model is modelled.",
        "This is a host measurement, not an embedded cycle count.",
    ]

    return RunOutput(
        metrics=metrics,
        measurements=rows,
        artifacts=[figure],
        notes=notes,
        config={
            "capacity": capacity,
            "pushes": pushes,
            "sequences": sequences,
            "iterations": iterations,
            "warmup": warmup,
            "inner_loops": inner_loops,
        },
    )


if __name__ == "__main__":
    main(SPEC, run, __file__)
