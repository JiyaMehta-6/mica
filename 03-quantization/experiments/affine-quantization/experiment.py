"""Implement and inspect affine quantisation from scratch.

The experiment quantises a synthetic weight matrix and an activation vector
with symmetric/asymmetric INT8, per-channel INT8 and INT4, then reports the
round-trip error. No framework quantiser is involved.
"""

from __future__ import annotations

import numpy as np

from mica.experiment import ExperimentSpec, RunOutput, main
from mica.plotting import plot_bars, plot_histogram
from mica.quantization import (
    asymmetric_params,
    fake_quantize,
    quantization_error,
    symmetric_params,
)

SPEC = ExperimentSpec(
    domain="03-quantization",
    slug="affine-quantization",
    title="Affine quantisation from scratch: INT8 and INT4",
    description=(
        "Apply the affine quantisation equation directly to weights and "
        "activations; quantify round-trip error and saturation."
    ),
    kind="desktop",
    default_seed=2026,
)


def evaluate(values: np.ndarray, params, label: str) -> tuple[dict, dict]:
    quantized = params.quantize(values)
    reconstructed = params.dequantize(quantized)
    error = quantization_error(values, reconstructed)
    scale = np.asarray(params.scale)
    record = {
        "scheme": label,
        "bits": params.bits,
        "qmin": params.qmin,
        "qmax": params.qmax,
        "symmetric": bool(params.symmetric),
        "per_channel": params.axis is not None,
        "scale_count": int(scale.size),
        "scale_min": float(np.min(scale)),
        "scale_max": float(np.max(scale)),
        "zero_point": int(np.asarray(params.zero_point).ravel()[0]),
        "mae": error["mae"],
        "rmse": error["rmse"],
        "max_abs": error["max_abs"],
        "relative_mae": error["relative_mae"],
        "snr_db": error["snr_db"],
        "cosine_similarity": error["cosine_similarity"],
        "half_scale_bound_satisfied": bool(error["max_abs"] <= float(np.max(scale)) / 2 + 1e-12),
    }
    return record, {"values": values, "reconstructed": reconstructed}


def run(context):
    rng = context.rng
    weight_shape = tuple(context.config.get("weight_shape", (16, 8)))
    weights = rng.normal(0.0, 0.08, size=weight_shape)
    outlier_index = tuple(context.config.get("outlier_index", (0, 0)))
    outlier_scale = float(context.config.get("outlier_scale", 12.0))
    weights[outlier_index] *= outlier_scale

    activations = rng.gamma(shape=2.0, scale=1.5, size=int(context.config["activation_samples"]))
    activations -= activations.mean()

    schemes = [
        ("int8-symmetric-per-tensor", lambda: symmetric_params(weights, qmin=-127, qmax=127)),
        ("int8-asymmetric-per-tensor", lambda: asymmetric_params(weights, qmin=-128, qmax=127)),
        ("int8-symmetric-per-channel", lambda: symmetric_params(weights, qmin=-127, qmax=127, axis=0)),
        ("int4-symmetric-per-channel", lambda: symmetric_params(weights, qmin=-7, qmax=7, axis=0)),
        ("int8-activation-asymmetric", lambda: asymmetric_params(activations, qmin=-128, qmax=127)),
        ("int4-activation-symmetric", lambda: symmetric_params(activations, qmin=-7, qmax=7)),
    ]

    measurements: list[dict] = []
    errors: dict[str, np.ndarray] = {}
    for label, factory in schemes:
        values = activations if "activation" in label else weights
        record, payload = evaluate(values, factory(), label)
        measurements.append({"tensor": "activation" if "activation" in label else "weight", **record})
        errors[label] = np.abs(payload["reconstructed"].ravel() - payload["values"].ravel())

    metrics = {}
    for record in measurements:
        key = record["scheme"].replace("-", "_")
        metrics[f"{key}_mae"] = {
            "value": record["mae"],
            "unit": "abs",
            "direction": "lower",
        }
        metrics[f"{key}_snr_db"] = {
            "value": record["snr_db"],
            "unit": "dB",
            "direction": "higher",
        }
    metrics["weight_per_channel_improvement"] = {
        "value": (
            measurements[0]["mae"] - measurements[2]["mae"]
        ) / measurements[0]["mae"],
        "unit": "ratio",
        "direction": "higher",
    }
    metrics["all_half_scale_bounds_satisfied"] = {
        "value": int(all(record["half_scale_bound_satisfied"] for record in measurements)),
        "unit": "boolean",
        "direction": "higher",
    }

    histogram_path = plot_histogram(
        errors["int8-symmetric-per-tensor"],
        context.figure_path("int8-weight-error-histogram.png"),
        title="INT8 per-tensor weight error (with outlier)",
        xlabel="absolute error",
    )
    snr_path = plot_bars(
        [record["scheme"] for record in measurements],
        [record["snr_db"] for record in measurements],
        context.figure_path("snr-by-scheme.png"),
        title="Signal-to-noise ratio after quantisation",
        ylabel="SNR (dB)",
    )

    notes = [
        "Affine equation: q = clamp(round_half_away_from_zero(x/s) + z); x_hat = s(q-z).",
        "Rounding is implemented explicitly; no framework quantiser is used.",
        "Symmetric weights use qmin=-127 to give a symmetric representable range.",
        "INT4 is packed only for the storage estimate in the PTQ experiment; this experiment measures numerical error.",
        "The outlier is synthetic and intentionally stresses per-tensor scaling.",
    ]

    return RunOutput(
        metrics=metrics,
        measurements=measurements,
        artifacts=[histogram_path, snr_path],
        notes=notes,
        config={
            "weight_shape": list(weight_shape),
            "outlier_index": list(outlier_index),
            "outlier_scale": outlier_scale,
            "activation_samples": int(context.config["activation_samples"]),
        },
    )


if __name__ == "__main__":
    main(SPEC, run, __file__)
