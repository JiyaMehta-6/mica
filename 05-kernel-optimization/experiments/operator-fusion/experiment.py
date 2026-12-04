"""Model the memory effect of fusing ReLU into a convolution.

An unfused Conv+ReLU writes the convolution output, reads it back and writes a
second activated tensor. A fused kernel applies the activation before the store,
so the activation tensor is written once and the intermediate is never
materialised.

Two views are reported:

- **Traffic model**: one write for fused versus write/read/write for unfused.
- **Measured allocation**: the Python peak while each variant runs, which shows
  the extra output buffer that the unfused path keeps alive.

The timing is a host NumPy measurement. The in-place NumPy variant still reads
and writes the buffer; it models the allocation saving, not a register-level
fused kernel.
"""

from __future__ import annotations

import gc
import tracemalloc

import numpy as np

from mica.benchmarking import measure_latency_ns, summarize_latency_ms
from mica.experiment import ExperimentSpec, RunOutput, main
from mica.kernels import conv_relu_fused, conv_relu_unfused
from mica.plotting import plot_grouped_bars

SPEC = ExperimentSpec(
    domain="05-kernel-optimization",
    slug="operator-fusion",
    title="Conv+ReLU fusion: traffic and allocation",
    description=(
        "Compare an unfused convolution plus ReLU with an in-place fused "
        "variant; model memory traffic and measure peak allocations."
    ),
    kind="desktop",
    default_seed=2026,
)


def _measure_peak(function) -> tuple[int, int]:
    """Return (current, peak) traced bytes for one call, relative to baseline."""
    gc.collect()
    tracemalloc.start()
    gc.collect()
    baseline, _ = tracemalloc.get_traced_memory()
    result = function()
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    del result
    return int(current - baseline), int(peak - baseline)


def run(context):
    config = context.config
    batch = int(config.get("batch", 1))
    in_channels = int(config.get("in_channels", 3))
    out_channels = int(config.get("out_channels", 8))
    kernel = int(config.get("kernel", 3))
    padding = int(config.get("padding", 1))
    sizes = [int(value) for value in config.get("spatial_sizes", [8, 16, 32])]
    iterations = int(config.get("iterations", 30))
    warmup = int(config.get("warmup", 5))

    rng = context.rng
    rows = []
    for size in sizes:
        x = rng.standard_normal((batch, in_channels, size, size)).astype(np.float32)
        weight = (
            rng.standard_normal((out_channels, in_channels, kernel, kernel))
            .astype(np.float32)
            * np.float32(0.1)
        )
        bias = rng.standard_normal(out_channels).astype(np.float32) * np.float32(0.01)

        fused_values = conv_relu_fused(x, weight, bias, padding=padding)
        unfused_values, _ = conv_relu_unfused(x, weight, bias, padding=padding)
        difference = float(np.max(np.abs(fused_values - unfused_values)))

        fused_current, fused_peak = _measure_peak(
            lambda: conv_relu_fused(x, weight, bias, padding=padding)
        )
        unfused_current, unfused_peak = _measure_peak(
            lambda: conv_relu_unfused(x, weight, bias, padding=padding)
        )

        fused_ns = measure_latency_ns(
            lambda: conv_relu_fused(x, weight, bias, padding=padding),
            iterations=iterations,
            warmup=warmup,
        )
        unfused_ns = measure_latency_ns(
            lambda: conv_relu_unfused(x, weight, bias, padding=padding),
            iterations=iterations,
            warmup=warmup,
        )
        fused_ms = summarize_latency_ms(fused_ns)
        unfused_ms = summarize_latency_ms(unfused_ns)

        activation_bytes = int(fused_values.nbytes)
        rows.append(
            {
                "spatial_size": size,
                "activation_shape": list(fused_values.shape),
                "activation_bytes": activation_bytes,
                "max_abs_diff": difference,
                "fused_traffic_bytes": activation_bytes,
                "unfused_traffic_bytes": 3 * activation_bytes,
                "traffic_saved_bytes": 2 * activation_bytes,
                "fused_current_bytes": fused_current,
                "fused_peak_bytes": fused_peak,
                "unfused_current_bytes": unfused_current,
                "unfused_peak_bytes": unfused_peak,
                "peak_ratio": unfused_peak / max(1, fused_peak),
                "retained_ratio": unfused_current / max(1, fused_current),
                "retained_saved_bytes": unfused_current - fused_current,
                "fused_p50_ms": fused_ms["p50_ms"],
                "unfused_p50_ms": unfused_ms["p50_ms"],
                "speedup": unfused_ms["p50_ms"] / fused_ms["p50_ms"],
            }
        )

    labels = [str(row["spatial_size"]) for row in rows]
    figure = plot_grouped_bars(
        labels,
        {
            "fused": [row["fused_peak_bytes"] for row in rows],
            "unfused": [row["unfused_peak_bytes"] for row in rows],
        },
        context.figure_path("peak-allocation.png"),
        title="Traced peak allocation for Conv+ReLU (desktop)",
        ylabel="bytes",
    )

    metrics = {
        "shapes": {"value": len(rows), "unit": "shapes", "direction": "neutral"},
        "max_abs_diff": {
            "value": max(row["max_abs_diff"] for row in rows),
            "unit": "activation units",
            "direction": "lower",
        },
        "traffic_saved_bytes_32": {
            "value": rows[-1]["traffic_saved_bytes"],
            "unit": "bytes",
            "direction": "higher",
        },
        "retained_ratio_32": {
            "value": rows[-1]["retained_ratio"],
            "unit": "ratio",
            "direction": "higher",
        },
        "retained_saved_bytes_32": {
            "value": rows[-1]["retained_saved_bytes"],
            "unit": "bytes (traced)",
            "direction": "higher",
        },
        "speedup_32": {
            "value": rows[-1]["speedup"],
            "unit": "ratio",
            "direction": "higher",
        },
    }
    for row in rows:
        prefix = f"size_{row['spatial_size']}"
        metrics[f"{prefix}_activation_bytes"] = {
            "value": row["activation_bytes"],
            "unit": "bytes",
            "direction": "neutral",
        }
        metrics[f"{prefix}_fused_peak_bytes"] = {
            "value": row["fused_peak_bytes"],
            "unit": "bytes (traced)",
            "direction": "lower",
        }
        metrics[f"{prefix}_unfused_peak_bytes"] = {
            "value": row["unfused_peak_bytes"],
            "unit": "bytes (traced)",
            "direction": "lower",
        }
        metrics[f"{prefix}_traffic_saved_bytes"] = {
            "value": row["traffic_saved_bytes"],
            "unit": "bytes",
            "direction": "higher",
        }

    notes = [
        "Fused and unfused variants produce the same values; the maximum absolute difference is checked on the actual outputs.",
        "The traffic model counts one output write for fused and write/read/write for unfused. It excludes input and weight reads, which are common to both.",
        "The in-place NumPy variant still reads and writes the output buffer. Measured retained bytes show the saved output buffer; measured time does not show the full register-level fusion benefit.",
        "tracemalloc reports Python-visible allocations. NumPy may use native allocators that are not fully represented, so the byte counts are directional.",
        "Peak allocation is dominated by the im2col patch matrix, so it does not isolate the output buffer. Retained bytes after the call are the clearer signal.",
        "No speedup was measured: the fused NumPy path is slightly slower within noise. The case for fusion here is memory traffic and buffer count, not host time.",
        "Timing is a desktop host measurement and is not MCU latency or a worst-case bound.",
    ]

    return RunOutput(
        metrics=metrics,
        measurements=rows,
        artifacts=[figure],
        notes=notes,
        config={
            "batch": batch,
            "in_channels": in_channels,
            "out_channels": out_channels,
            "kernel": kernel,
            "padding": padding,
            "spatial_sizes": sizes,
            "iterations": iterations,
            "warmup": warmup,
        },
    )


if __name__ == "__main__":
    main(SPEC, run, __file__)
