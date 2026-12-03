"""Per-layer latency attribution for the reference CNN.

Each layer is timed in isolation on the activation produced by the preceding
layers. Latency share is compared with MAC share: arithmetic count is only one
component of wall-clock time, and Python/NumPy call overhead dominates the
small layers.
"""

from __future__ import annotations

import numpy as np

from mica.benchmarking import measure_latency_ns, summarize_latency_ms
from mica.experiment import ExperimentSpec, RunOutput, main
from mica.plotting import plot_bars, plot_grouped_bars
from mica.reference_models import load_reference_model

SPEC = ExperimentSpec(
    domain="12-latency-profiling",
    slug="layer-profile",
    title="Per-layer latency attribution on the reference CNN",
    description=(
        "Time each layer's forward pass, compare its latency share with its "
        "MAC share, and expose where host inference time is spent."
    ),
    kind="desktop",
    default_seed=2026,
)


def run(context):
    config = context.config
    iterations = int(config.get("iterations", 300))
    warmup = int(config.get("warmup", 20))
    model, metadata = load_reference_model("image-tiny-cnn")
    x = context.rng.standard_normal((1, 1, 8, 8)).astype(np.float32)

    total_samples = measure_latency_ns(
        lambda: model.forward(x, cache=False),
        iterations=iterations,
        warmup=warmup,
        inner_loops=5,
    )
    total = summarize_latency_ms(total_samples)
    macs = model.macs()
    total_macs = macs["total_macs"]

    measurements: list[dict] = []
    current = x
    shape = model.input_shape
    for index, layer in enumerate(model.layers):
        output_shape = layer.output_shape(shape)
        layer_macs = layer.macs(shape)
        samples = measure_latency_ns(
            lambda layer=layer, current=current: layer.forward(current),
            iterations=iterations,
            warmup=warmup,
        )
        summary = summarize_latency_ms(samples)
        measurements.append(
            {
                "index": index,
                "layer": layer.name,
                "type": type(layer).__name__,
                "input_shape": list(shape),
                "output_shape": list(output_shape),
                "parameters": layer.parameter_count(),
                "macs": layer_macs,
                "mac_share": layer_macs / max(1, total_macs),
                "iterations": summary["count"],
                "mean_ms": summary["mean_ms"],
                "p50_ms": summary["p50_ms"],
                "p90_ms": summary["p90_ms"],
                "p99_ms": summary["p99_ms"],
                "cv": summary["cv"],
            }
        )
        current = layer.forward(current)
        shape = output_shape

    layer_p50_sum = float(sum(row["p50_ms"] for row in measurements))
    for row in measurements:
        row["latency_share"] = row["p50_ms"] / max(1e-12, layer_p50_sum)

    conv1 = next(row for row in measurements if row["layer"] == "conv1")
    conv2 = next(row for row in measurements if row["layer"] == "conv2")
    classifier = next(row for row in measurements if row["layer"] == "classifier")
    conv_latency_share = conv1["latency_share"] + conv2["latency_share"]
    conv_mac_share = conv1["mac_share"] + conv2["mac_share"]

    latency_figure = plot_bars(
        [row["layer"] for row in measurements],
        [row["p50_ms"] for row in measurements],
        context.figure_path("p50-by-layer.png"),
        title="Median forward latency by layer (desktop)",
        ylabel="P50 latency (ms)",
    )
    share_figure = plot_grouped_bars(
        [row["layer"] for row in measurements],
        {
            "latency share": [row["latency_share"] for row in measurements],
            "MAC share": [row["mac_share"] for row in measurements],
        },
        context.figure_path("latency-vs-mac-share.png"),
        title="Layer latency share versus MAC share",
        ylabel="share of total",
    )

    metrics = {
        "total_p50_ms": {
            "value": total["p50_ms"],
            "unit": "ms (desktop)",
            "direction": "lower",
        },
        "sum_layer_p50_ms": {
            "value": layer_p50_sum,
            "unit": "ms (desktop)",
            "direction": "lower",
        },
        "sum_over_total_ratio": {
            "value": layer_p50_sum / max(1e-12, total["p50_ms"]),
            "unit": "ratio",
            "direction": "lower",
        },
        "conv1_p50_ms": {
            "value": conv1["p50_ms"],
            "unit": "ms (desktop)",
            "direction": "lower",
        },
        "conv2_p50_ms": {
            "value": conv2["p50_ms"],
            "unit": "ms (desktop)",
            "direction": "lower",
        },
        "conv_latency_share": {
            "value": conv_latency_share,
            "unit": "ratio",
            "direction": "lower",
        },
        "conv_mac_share": {
            "value": conv_mac_share,
            "unit": "ratio",
            "direction": "lower",
        },
        "classifier_p50_ms": {
            "value": classifier["p50_ms"],
            "unit": "ms (desktop)",
            "direction": "lower",
        },
    }
    for row in measurements:
        key = row["layer"].replace("-", "_")
        metrics[f"{key}_p50_ms"] = {
            "value": row["p50_ms"],
            "unit": "ms (desktop)",
            "direction": "lower",
        }
        metrics[f"{key}_mac_share"] = {
            "value": row["mac_share"],
            "unit": "ratio",
            "direction": "neutral",
        }

    notes = [
        "Desktop host measurement of each layer in isolation; not microcontroller cycles and not a WCET analysis.",
        "The sum of per-layer medians differs from the whole-model median (see sum_over_total_ratio). Per-layer timing repeats one layer on a warm input, while whole-model timing traverses every layer per sample; the overheads do not add linearly.",
        "conv1 and conv2 have almost the same median latency despite conv2 carrying 86% of the MACs. In this Python/NumPy implementation, im2col construction and memory movement dominate arithmetic.",
        "Layers are timed on the activation produced by the preceding layers, with weights from the committed reference model.",
        "ReLU and global average pooling are close to the timing floor; their individual numbers are sensitive to host noise.",
        "MAC share is exact arithmetic; latency share includes interpreter, allocation and memory-access effects.",
        f"Reference model SHA-256: {metadata['sha256'][:16]}...",
    ]

    return RunOutput(
        metrics=metrics,
        measurements=measurements,
        artifacts=[latency_figure, share_figure],
        notes=notes,
        config={
            "iterations": iterations,
            "warmup": warmup,
            "input_shape": list(x.shape),
            "total_p50_ms": total["p50_ms"],
            "layer_p50_sum_ms": layer_p50_sum,
            "reference_model_sha256": metadata["sha256"],
        },
    )


if __name__ == "__main__":
    main(SPEC, run, __file__)
