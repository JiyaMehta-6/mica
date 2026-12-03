"""Repeat model load/forward/destroy cycles and check reset and leak signals.

Each cycle loads the reference model from disk, runs one fixed inference,
compares the output with the first cycle, and releases the model. ``tracemalloc``
records the Python heap after periodic collections. A separate state-reset case
mutates a loaded model and confirms that a fresh load restores the baseline.

The heap signal is Python allocation only; it is not process RSS, native NumPy
buffers, or a target heap.
"""

from __future__ import annotations

import gc
import statistics
import time
import tracemalloc

import numpy as np

from mica.experiment import ExperimentSpec, RunOutput, main
from mica.plotting import plot_series
from mica.reference_models import load_reference_model

SPEC = ExperimentSpec(
    domain="18-stress-fuzz-endurance",
    slug="reinitialization",
    title="Repeated model re-initialisation: reset and leak checks",
    description=(
        "Load, run and destroy the reference model repeatedly; verify "
        "identical outputs and track the Python heap across cycles."
    ),
    kind="desktop",
    default_seed=2026,
)


def run(context):
    config = context.config
    cycles = int(config.get("cycles", 200))
    warmup_cycles = int(config.get("warmup_cycles", 10))
    x = context.rng.standard_normal((1, 1, 8, 8)).astype(np.float32)

    reference_model, metadata = load_reference_model(str(config.get("model", "image-tiny-cnn")))
    reference_logits = reference_model.forward(x, cache=False)
    del reference_model

    gc.collect()
    tracemalloc.start()
    gc.collect()
    heap_start, _ = tracemalloc.get_traced_memory()

    rows: list[dict] = []
    max_output_diff = 0.0
    load_times_ms: list[float] = []

    for cycle in range(cycles):
        started = time.perf_counter()
        model, _ = load_reference_model(str(config.get("model", "image-tiny-cnn")))
        load_ms = (time.perf_counter() - started) * 1000.0
        logits = model.forward(x, cache=False)
        difference = float(np.max(np.abs(logits - reference_logits)))
        max_output_diff = max(max_output_diff, difference)
        load_times_ms.append(load_ms)

        # Release the model before sampling so every heap reading excludes a
        # live model. Otherwise the last sample includes a model that the final
        # reading does not, which fakes a one-model drop.
        del model
        del logits

        if cycle % 10 == 0 or cycle == cycles - 1:
            gc.collect()
            current, peak = tracemalloc.get_traced_memory()
            rows.append(
                {
                    "cycle": cycle,
                    "load_ms": load_ms,
                    "max_abs_output_diff": difference,
                    "heap_current_bytes": current,
                    "heap_peak_bytes": peak,
                }
            )

    gc.collect()
    heap_end, heap_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # State reset: mutate one weight of a fresh model, then reload and compare.
    mutated, _ = load_reference_model(str(config.get("model", "image-tiny-cnn")))
    state = {name: value.copy() for name, value in mutated.state_dict().items()}
    first = next(name for name in state if name.endswith(".weight"))
    index = tuple(0 for _ in state[first].shape)
    state[first][index] += np.float32(0.5)
    mutated.load_state_dict(state)
    mutated_logits = mutated.forward(x, cache=False)
    del mutated
    fresh, _ = load_reference_model(str(config.get("model", "image-tiny-cnn")))
    fresh_logits = fresh.forward(x, cache=False)
    reset_diff = float(np.max(np.abs(fresh_logits - reference_logits)))
    mutation_effect = float(np.max(np.abs(mutated_logits - reference_logits)))
    del fresh

    steady_start = next(
        (row["heap_current_bytes"] for row in rows if row["cycle"] >= warmup_cycles),
        heap_start,
    )
    heap_growth = heap_end - steady_start
    bytes_per_cycle = heap_growth / max(1, cycles - warmup_cycles)
    sampled_cycles = [row["cycle"] for row in rows]
    heap_values = [row["heap_current_bytes"] for row in rows]

    heap_figure = plot_series(
        sampled_cycles,
        {"heap current": heap_values},
        context.figure_path("heap-across-cycles.png"),
        title="Python heap across re-initialisation cycles (desktop)",
        xlabel="cycle",
        ylabel="tracemalloc current (bytes)",
    )
    load_figure = plot_series(
        sampled_cycles,
        {"load time": [row["load_ms"] for row in rows]},
        context.figure_path("load-time-across-cycles.png"),
        title="Reference model load time per sampled cycle",
        xlabel="cycle",
        ylabel="load time (ms)",
    )

    metrics = {
        "cycles": {"value": cycles, "unit": "cycles", "direction": "neutral"},
        "max_abs_output_diff": {
            "value": max_output_diff,
            "unit": "logit units",
            "direction": "lower",
        },
        "reset_max_abs_diff": {
            "value": reset_diff,
            "unit": "logit units",
            "direction": "lower",
        },
        "mutation_effect": {
            "value": mutation_effect,
            "unit": "logit units",
            "direction": "neutral",
        },
        "heap_growth_bytes": {
            "value": int(heap_growth),
            "unit": "bytes (Python heap)",
            "direction": "lower",
        },
        "heap_growth_per_cycle_bytes": {
            "value": int(bytes_per_cycle),
            "unit": "bytes/cycle (Python heap)",
            "direction": "lower",
        },
        "heap_peak_bytes": {
            "value": int(heap_peak),
            "unit": "bytes (Python heap)",
            "direction": "lower",
        },
        "median_load_ms": {
            "value": float(statistics.median(load_times_ms)),
            "unit": "ms (desktop)",
            "direction": "lower",
        },
        "max_load_ms": {
            "value": float(max(load_times_ms)),
            "unit": "ms (desktop)",
            "direction": "lower",
        },
    }

    notes = [
        "Desktop software test of repeated load/forward/destroy cycles; it is not a firmware init/deinit test.",
        "tracemalloc covers Python allocations only. Native NumPy buffers, file mappings and allocator arenas may not appear.",
        "Outputs are compared with the first cycle in the same process; identical values show deterministic reload, not cross-platform equivalence.",
        "The reset case mutates one weight by 0.5, shows the resulting output change, then reloads and verifies a zero difference from the baseline.",
        "A small non-zero heap growth over hundreds of cycles is not proof of a leak; it can be allocator behaviour or tracing overhead. A monotonic slope would require investigation.",
        f"Reference model SHA-256: {metadata['sha256'][:16]}...",
    ]

    return RunOutput(
        metrics=metrics,
        measurements=rows,
        artifacts=[heap_figure, load_figure],
        notes=notes,
        config={
            "cycles": cycles,
            "warmup_cycles": warmup_cycles,
            "reference_model_sha256": metadata["sha256"],
        },
    )


if __name__ == "__main__":
    main(SPEC, run, __file__)
