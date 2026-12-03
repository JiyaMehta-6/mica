"""Verify parameter and MAC accounting against independent explicit loops.

The library reports parameters from actual array sizes and MACs from layer
shapes. This experiment re-derives the same quantities with straightforward
loop-based routines that do not call the layer accounting code, then compares.
"""

from __future__ import annotations

from mica.experiment import ExperimentSpec, RunOutput, main
from mica.nn import TinyCNN, TinyDepthwiseCNN, TinyMLP
from mica.nn.layers import Conv2D, Dense, DepthwiseConv2D

SPEC = ExperimentSpec(
    domain="01-model-architecture",
    slug="parameter-mac-accounting",
    title="Parameter and MAC accounting for small models",
    description=(
        "Compare library parameter/MAC reports with independent explicit "
        "counting for convolution, depthwise convolution and dense layers."
    ),
    kind="desktop",
    default_seed=2026,
)


def explicit_conv_macs(layer: Conv2D, input_shape: tuple[int, ...]) -> int:
    _, in_channels, height, width = input_shape
    kh, kw = layer.kernel
    oh = (height + 2 * layer.padding - kh) // layer.stride + 1
    ow = (width + 2 * layer.padding - kw) // layer.stride + 1
    multiplications = 0
    for _ in range(oh):
        for _ in range(ow):
            for _ in range(layer.out_channels):
                for _ in range(in_channels):
                    for _ in range(kh):
                        for _ in range(kw):
                            multiplications += 1
    additions = oh * ow * layer.out_channels  # bias add per output element
    return multiplications + additions


def explicit_depthwise_macs(
    layer: DepthwiseConv2D, input_shape: tuple[int, ...]
) -> int:
    _, channels, height, width = input_shape
    kh, kw = layer.kernel
    oh = (height + 2 * layer.padding - kh) // layer.stride + 1
    ow = (width + 2 * layer.padding - kw) // layer.stride + 1
    multiplications = 0
    for _ in range(channels):
        for _ in range(oh):
            for _ in range(ow):
                for _ in range(kh):
                    for _ in range(kw):
                        multiplications += 1
    return multiplications + channels * oh * ow


def explicit_dense_macs(layer: Dense, input_shape: tuple[int, ...]) -> int:
    features = 1
    for dimension in input_shape[:-1]:
        features *= dimension
    multiplications = features * layer.in_features * layer.out_features
    additions = features * layer.out_features
    return multiplications + additions


EXPLICIT = {
    Conv2D: explicit_conv_macs,
    DepthwiseConv2D: explicit_depthwise_macs,
    Dense: explicit_dense_macs,
}


def run(context):
    models = {
        "mlp": TinyMLP(seed=context.seed),
        "cnn": TinyCNN(seed=context.seed),
        "depthwise-cnn": TinyDepthwiseCNN(seed=context.seed),
    }
    measurements: list[dict] = []
    metrics: dict[str, dict] = {}
    total_mismatches = 0

    for model_name, model in models.items():
        report = model.macs()
        shape = model.input_shape
        explicit_total = 0
        for index, layer in enumerate(model.layers):
            explicit = EXPLICIT.get(type(layer))
            if explicit is None:
                explicit_macs = 0
            else:
                explicit_macs = explicit(layer, shape)
            reported = layer.macs(shape)
            explicit_total += explicit_macs
            mismatch = int(reported != explicit_macs)
            total_mismatches += mismatch
            measurements.append(
                {
                    "model": model_name,
                    "layer_index": index,
                    "layer": layer.name,
                    "input_shape": list(shape),
                    "parameters": layer.parameter_count(),
                    "reported_macs": reported,
                    "explicit_macs": explicit_macs,
                    "mismatch": mismatch,
                }
            )
            shape = layer.output_shape(shape)

        reported_total = report["total_macs"]
        measurements.append(
            {
                "model": model_name,
                "layer_index": -1,
                "layer": "TOTAL",
                "input_shape": list(model.input_shape),
                "parameters": model.parameter_count(),
                "reported_macs": reported_total,
                "explicit_macs": explicit_total,
                "mismatch": int(reported_total != explicit_total),
            }
        )
        total_mismatches += int(reported_total != explicit_total)
        metrics[f"{model_name}_parameters"] = {
            "value": model.parameter_count(),
            "unit": "count",
            "direction": "lower",
        }
        metrics[f"{model_name}_macs"] = {
            "value": reported_total,
            "unit": "MACs/inference",
            "direction": "lower",
        }

    metrics["mismatches"] = {
        "value": total_mismatches,
        "unit": "count",
        "direction": "lower",
    }
    metrics["layers_checked"] = {
        "value": sum(1 for row in measurements if row["layer"] != "TOTAL"),
        "unit": "count",
        "direction": "neutral",
    }

    notes = [
        "MAC convention: one multiply-accumulate counts as one MAC; bias additions are counted separately.",
        "Explicit counters use nested loops over output positions and kernel elements, independent of layer.macs().",
        "No timing is measured here. Cost is exact integer arithmetic for the declared shapes.",
    ]
    if total_mismatches:
        raise AssertionError(f"accounting mismatch detected: {total_mismatches}")

    return RunOutput(metrics=metrics, measurements=measurements, notes=notes)


if __name__ == "__main__":
    main(SPEC, run, __file__)
