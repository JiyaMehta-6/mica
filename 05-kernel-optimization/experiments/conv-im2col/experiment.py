"""Compare direct convolution with im2col plus matrix multiplication.

Both implementations compute the same convolution. The direct version uses an
explicit loop nest over output positions; the im2col version materialises a
patch matrix and multiplies it by the flattened weights. The experiment checks
equality and measures host time and workspace size at two spatial sizes.

The workspace is the real cost of im2col: it is proportional to
``output_positions × kernel_elements`` and can be much larger than the output.
Timing is a desktop NumPy/BLAS measurement, not MCU performance.
"""

from __future__ import annotations

import numpy as np

from mica.benchmarking import measure_latency_ns, summarize_latency_ms
from mica.experiment import ExperimentSpec, RunOutput, main
from mica.kernels import (
    conv2d_direct,
    conv2d_im2col,
    conv_output_bytes,
    im2col_workspace_bytes,
)
from mica.plotting import plot_grouped_bars

SPEC = ExperimentSpec(
    domain="05-kernel-optimization",
    slug="conv-im2col",
    title="Direct convolution versus im2col",
    description=(
        "Compute the same convolution with a direct loop nest and with "
        "im2col plus GEMM; verify equality, compare host time and workspace."
    ),
    kind="desktop",
    default_seed=2026,
)


def run(context):
    config = context.config
    batch = int(config.get("batch", 1))
    in_channels = int(config.get("in_channels", 3))
    out_channels = int(config.get("out_channels", 8))
    kernel = int(config.get("kernel", 3))
    padding = int(config.get("padding", 1))
    sizes = [int(value) for value in config.get("spatial_sizes", [8, 16])]
    iterations = int(config.get("iterations", 25))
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

        direct = conv2d_direct(x, weight, bias, padding=padding)
        lowered = conv2d_im2col(x, weight, bias, padding=padding)
        difference = float(np.max(np.abs(direct - lowered)))

        direct_ns = measure_latency_ns(
            lambda: conv2d_direct(x, weight, bias, padding=padding),
            iterations=iterations,
            warmup=warmup,
        )
        im2col_ns = measure_latency_ns(
            lambda: conv2d_im2col(x, weight, bias, padding=padding),
            iterations=iterations,
            warmup=warmup,
        )
        direct_ms = summarize_latency_ms(direct_ns)
        im2col_ms = summarize_latency_ms(im2col_ns)
        workspace = im2col_workspace_bytes(
            x, (kernel, kernel), padding=padding
        )
        output_bytes = conv_output_bytes(direct.shape)
        output_positions = int(np.prod(direct.shape[2:]))
        macs = int(
            output_positions
            * out_channels
            * in_channels
            * kernel
            * kernel
        )

        rows.append(
            {
                "spatial_size": size,
                "input_shape": list(x.shape),
                "output_shape": list(direct.shape),
                "macs": macs,
                "max_abs_diff": difference,
                "direct_p50_ms": direct_ms["p50_ms"],
                "direct_p99_ms": direct_ms["p99_ms"],
                "im2col_p50_ms": im2col_ms["p50_ms"],
                "im2col_p99_ms": im2col_ms["p99_ms"],
                "speedup": direct_ms["p50_ms"] / im2col_ms["p50_ms"],
                "im2col_workspace_bytes": workspace,
                "output_bytes": output_bytes,
                "workspace_to_output_ratio": workspace / output_bytes,
            }
        )

    sizes_axis = [str(row["spatial_size"]) for row in rows]
    figure = plot_grouped_bars(
        sizes_axis,
        {
            "direct loop": [row["direct_p50_ms"] for row in rows],
            "im2col + GEMM": [row["im2col_p50_ms"] for row in rows],
        },
        context.figure_path("conv-time-by-size.png"),
        title="Convolution time: direct loop vs im2col (desktop)",
        ylabel="median latency (ms)",
    )

    max_difference = max(row["max_abs_diff"] for row in rows)
    metrics = {
        "sizes": {"value": len(rows), "unit": "shapes", "direction": "neutral"},
        "max_abs_diff": {
            "value": max_difference,
            "unit": "activation units",
            "direction": "lower",
        },
        "equivalence_pass": {
            "value": int(max_difference <= 1e-5),
            "unit": "boolean",
            "direction": "higher",
        },
    }
    for row in rows:
        prefix = f"size_{row['spatial_size']}"
        metrics[f"{prefix}_macs"] = {
            "value": row["macs"],
            "unit": "MACs",
            "direction": "neutral",
        }
        metrics[f"{prefix}_direct_p50_ms"] = {
            "value": row["direct_p50_ms"],
            "unit": "ms (desktop)",
            "direction": "lower",
        }
        metrics[f"{prefix}_im2col_p50_ms"] = {
            "value": row["im2col_p50_ms"],
            "unit": "ms (desktop)",
            "direction": "lower",
        }
        metrics[f"{prefix}_speedup"] = {
            "value": row["speedup"],
            "unit": "ratio",
            "direction": "higher",
        }
        metrics[f"{prefix}_workspace_bytes"] = {
            "value": row["im2col_workspace_bytes"],
            "unit": "bytes",
            "direction": "lower",
        }
        metrics[f"{prefix}_workspace_ratio"] = {
            "value": row["workspace_to_output_ratio"],
            "unit": "ratio",
            "direction": "lower",
        }

    notes = [
        "Both kernels compute the same convolution; the maximum absolute difference is checked on the actual outputs.",
        "The direct kernel is a Python loop nest with a NumPy reduction per output position. It is a reference, not an optimised C kernel.",
        "The im2col kernel materialises a patch matrix and uses NumPy's BLAS-backed matrix multiply. The speedup is a host library effect.",
        "im2col workspace is proportional to output positions times kernel elements; it can exceed the output tensor and must be budgeted.",
        "Timing is desktop only. A microcontroller would use a fixed-point kernel with a much smaller workspace or a streaming convolution.",
        "The two implementations are not compared at equal numerical precision beyond float32; no quantized kernel is involved here.",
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
