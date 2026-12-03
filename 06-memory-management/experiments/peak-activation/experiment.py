"""Layer-wise activation memory estimates for three small models.

For each model and precision this computes every activation tensor size, the
naive sum of all tensors, the peak under sequential liveness, and the high-water
mark of a best-fit arena allocator. The result is an analytic **estimate**, not
a measured SRAM watermark.
"""

from __future__ import annotations

from mica.experiment import ExperimentSpec, RunOutput, main
from mica.memory import (
    estimate_parameter_bytes,
    estimate_peak_activation_bytes,
    simulate_sequential_arena,
    tensor_bytes,
)
from mica.nn import TinyCNN, TinyDepthwiseCNN, TinyMLP
from mica.plotting import plot_bars, plot_series

SPEC = ExperimentSpec(
    domain="06-memory-management",
    slug="peak-activation",
    title="Weight and activation memory estimates by precision",
    description=(
        "Compute per-layer activation sizes, sequential-liveness peak, arena "
        "high-water and weight storage for three models at FP32, FP16 and INT8."
    ),
    kind="desktop",
    default_seed=2026,
)

BUILDERS = {
    "mlp": TinyMLP,
    "cnn": TinyCNN,
    "depthwise-cnn": TinyDepthwiseCNN,
}


def run(context):
    config = context.config
    seed = context.seed
    alignment = int(config.get("alignment", 8))
    budgets = [int(value) for value in config.get("sram_budgets_bytes", [2048, 8192])]
    precisions = [int(value) for value in config.get("precision_bits", [32, 16, 8])]
    models = {
        name: BUILDERS[name](seed=seed) for name in config.get("models", list(BUILDERS))
    }

    measurements: list[dict] = []
    peak_curves: dict[str, dict[int, float]] = {name: {} for name in models}
    metrics: dict[str, dict] = {}

    for name, model in models.items():
        for bits in precisions:
            bytes_per_element = max(1, bits // 8)
            peak = estimate_peak_activation_bytes(
                model,
                bytes_per_element=bytes_per_element,
                alignment=alignment,
            )
            arena = simulate_sequential_arena(
                model,
                bytes_per_element=bytes_per_element,
                alignment=alignment,
                strategy="best-fit",
            )
            naive_sum = int(sum(entry["output_bytes"] for entry in peak["layers"]))
            parameter_bytes = estimate_parameter_bytes(model, bits=bits)
            total_bytes = parameter_bytes + arena["high_water_bytes"]

            fits = {
                f"fits_combined_{budget}B": int(total_bytes <= budget)
                for budget in budgets
            }
            fits.update(
                {
                    f"fits_activation_{budget}B": int(arena["high_water_bytes"] <= budget)
                    for budget in budgets
                }
            )
            fits.update(
                {
                    f"fits_parameters_{budget}B": int(parameter_bytes <= budget)
                    for budget in budgets
                }
            )
            measurements.append(
                {
                    "model": name,
                    "precision_bits": bits,
                    "parameters": model.parameter_count(),
                    "parameter_bytes": parameter_bytes,
                    "input_bytes": tensor_bytes(
                        model.input_shape,
                        bytes_per_element=bytes_per_element,
                        alignment=alignment,
                    ),
                    "naive_activation_sum_bytes": naive_sum,
                    "peak_liveness_bytes": int(peak["peak_bytes"]),
                    "peak_layer": peak["peak_layer"]["layer"] if peak["peak_layer"] else None,
                    "arena_high_water_bytes": int(arena["high_water_bytes"]),
                    "arena_peak_live_bytes": int(arena["peak_live_bytes"]),
                    "total_parameter_plus_activation_bytes": int(total_bytes),
                    "peak_to_naive_ratio": peak["peak_bytes"] / max(1, naive_sum),
                    **fits,
                }
            )
            peak_curves[name][bits] = float(peak["peak_bytes"])

        # Highlight one precision per model in the summary metrics.
        row32 = next(
            item for item in measurements if item["model"] == name and item["precision_bits"] == 32
        )
        row8 = next(
            item for item in measurements if item["model"] == name and item["precision_bits"] == 8
        )
        metrics[f"{name}_fp32_peak_activation_bytes"] = {
            "value": row32["peak_liveness_bytes"],
            "unit": "bytes (estimate)",
            "direction": "lower",
        }
        metrics[f"{name}_fp32_naive_activation_sum_bytes"] = {
            "value": row32["naive_activation_sum_bytes"],
            "unit": "bytes (estimate)",
            "direction": "lower",
        }
        metrics[f"{name}_fp32_reuse_saving"] = {
            "value": 1.0 - row32["peak_liveness_bytes"] / max(1, row32["naive_activation_sum_bytes"]),
            "unit": "ratio",
            "direction": "higher",
        }
        metrics[f"{name}_int8_parameter_bytes"] = {
            "value": row8["parameter_bytes"],
            "unit": "bytes (estimate)",
            "direction": "lower",
        }
        metrics[f"{name}_int8_total_bytes"] = {
            "value": row8["total_parameter_plus_activation_bytes"],
            "unit": "bytes (estimate)",
            "direction": "lower",
        }
        for budget, value in row8.items():
            if budget.startswith("fits_"):
                metrics[f"{name}_int8_{budget}"] = {
                    "value": value,
                    "unit": "boolean",
                    "direction": "higher",
                }

    precision_axis = sorted(precisions)
    memory_figure = plot_series(
        precision_axis,
        {
            f"{name}": [peak_curves[name][bits] for bits in precision_axis]
            for name in models
        },
        context.figure_path("peak-activation-vs-precision.png"),
        title="Peak live activation estimate vs precision",
        xlabel="bits per element",
        ylabel="bytes (estimate, 8-byte alignment)",
    )

    int8_names = list(models)
    int8_totals = [
        next(
            item["total_parameter_plus_activation_bytes"]
            for item in measurements
            if item["model"] == name and item["precision_bits"] == 8
        )
        for name in int8_names
    ]
    total_figure = plot_bars(
        int8_names,
        int8_totals,
        context.figure_path("int8-total-bytes.png"),
        title="Parameter + activation estimate at INT8",
        ylabel="bytes (estimate)",
    )

    largest = max(
        (
            item
            for item in measurements
            if item["precision_bits"] == 32
        ),
        key=lambda item: item["peak_liveness_bytes"],
    )

    notes = [
        "All values are analytic estimates from tensor shapes and declared dtypes; no SRAM watermark was measured.",
        "Peak liveness assumes sequential inference with an input released after the consuming layer.",
        "The arena high-water uses a best-fit allocator with the stated alignment; it excludes allocator metadata and operator workspaces (for example im2col buffers).",
        "Naive sum adds every layer output and ignores reuse; it is an upper bound, not a recommendation.",
        "INT8 totals assume 8-bit weights and activations with no scale or metadata overhead.",
        "fits_combined_* compares parameter plus activation bytes with one budget. On a Harvard-style MCU weights normally live in flash and activations in SRAM; use fits_parameters_* and fits_activation_* for those separate budgets.",
        f"Largest FP32 activation peak among tested models: {largest['model']} at {largest['peak_liveness_bytes']} bytes ({largest['peak_layer']}).",
    ]

    return RunOutput(
        metrics=metrics,
        measurements=measurements,
        artifacts=[memory_figure, total_figure],
        notes=notes,
        config={
            "alignment": alignment,
            "precision_bits": precisions,
            "sram_budgets_bytes": budgets,
            "peak_bytes_formula": "max over layers of (input_bytes + output_bytes), 4-byte or fewer elements",
        },
    )


if __name__ == "__main__":
    main(SPEC, run, __file__)
