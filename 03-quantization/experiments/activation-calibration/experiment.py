"""Activation-range calibration methods for INT8 post-training quantisation.

Weights are quantised per channel in every scheme. Only the activation clipping
threshold changes:

* **min-max** — use the largest absolute activation seen during calibration;
* **percentile-99.9** — clip the extreme tail and use the 99.9th percentile;
* **MSE-optimal** — search clipping fractions between 0.5x and 1.0x of the
  observed maximum and choose the one that minimises reconstruction MSE.

Each method is evaluated at three calibration-set sizes. The output reports task
accuracy, logit drift from FP32, activation MSE and the fraction of activations
clipped. This isolates calibration choice from weight quantisation, which is
identical across rows.
"""

from __future__ import annotations

import numpy as np

from mica.datasets import make_synthetic_images, train_test_split_arrays
from mica.experiment import ExperimentSpec, RunOutput, main
from mica.metrics import accuracy
from mica.plotting import plot_series
from mica.quantization import (
    activation_params,
    collect_layer_inputs,
    quantization_error,
    quantize_weights_,
    quantized_forward,
)
from mica.reference_models import load_reference_model

SPEC = ExperimentSpec(
    domain="03-quantization",
    slug="activation-calibration",
    title="Activation-range calibration methods for INT8 post-training quantisation",
    description=(
        "Compare min-max, percentile and MSE-optimal activation clipping at "
        "three calibration-set sizes, with identical per-channel weight "
        "quantisation."
    ),
    kind="desktop",
    default_seed=2026,
)

METHODS = ["minmax", "percentile", "mse"]


def run(context):
    config = context.config
    seed = context.seed
    model, metadata = load_reference_model(config.get("model", "image-tiny-cnn"))

    per_class = int(config.get("n_per_class", 80))
    sample_sizes = [int(value) for value in config.get("calibration_sizes", [16, 40, 80])]
    percentile = float(config.get("percentile", 99.9))
    mse_fractions = int(config.get("mse_fractions", 101))
    if not sample_sizes or any(size < 1 for size in sample_sizes):
        raise ValueError("calibration sizes must be positive")
    if sorted(set(sample_sizes)) != sorted(sample_sizes):
        raise ValueError("calibration sizes must be strictly increasing")

    images, labels = make_synthetic_images(per_class, noise=0.15, seed=seed)
    images = images[:, None, :, :]
    x_train, y_train, x_test, y_test = train_test_split_arrays(
        [images, labels], test_fraction=0.25, seed=seed
    )
    if max(sample_sizes) > len(x_train):
        raise ValueError("calibration size exceeds the training split")

    baseline_logits = model.forward(x_test, cache=False)
    baseline_accuracy = accuracy(np.argmax(baseline_logits, axis=1), y_test)

    quantized_model = model.copy()
    weight_records = quantize_weights_(
        quantized_model, bits=8, per_channel=True
    )

    rows = []
    for size in sample_sizes:
        calibration = x_train[:size]
        layer_inputs = collect_layer_inputs(model, calibration)
        for method in METHODS:
            params_records = [
                activation_params(
                    samples,
                    method=method,
                    percentile=percentile,
                    mse_fractions=mse_fractions,
                )
                for samples in layer_inputs
            ]
            params = [record[0] for record in params_records]
            info = [record[1] for record in params_records]
            logits = quantized_forward(quantized_model, x_test, params)
            error = quantization_error(baseline_logits, logits)
            rows.append(
                {
                    "method": method,
                    "calibration_samples": size,
                    "accuracy": accuracy(np.argmax(logits, axis=1), y_test),
                    "accuracy_delta": accuracy(
                        np.argmax(logits, axis=1), y_test
                    )
                    - baseline_accuracy,
                    "logit_mae": error["mae"],
                    "logit_rmse": error["rmse"],
                    "logit_cosine_similarity": error["cosine_similarity"],
                    "mean_activation_mse": float(
                        np.mean([record["mse"] for record in info])
                    ),
                    "max_activation_mse": float(
                        np.max([record["mse"] for record in info])
                    ),
                    "mean_clipping_fraction": float(
                        np.mean([record["clipping_fraction"] for record in info])
                    ),
                    "max_clipping_fraction": float(
                        np.max([record["clipping_fraction"] for record in info])
                    ),
                    "clipped_layers": int(
                        sum(record["clipping_fraction"] > 0.0 for record in info)
                    ),
                    "layers": int(len(info)),
                }
            )

    by_key = {
        (row["method"], row["calibration_samples"]): row for row in rows
    }
    default_size = int(config.get("default_calibration_size", sample_sizes[len(sample_sizes) // 2]))
    at_default = {method: by_key[(method, default_size)] for method in METHODS}

    minmax_mae = at_default["minmax"]["logit_mae"]
    best_method = min(METHODS, key=lambda method: at_default[method]["logit_mae"])

    figure_logit = plot_series(
        sample_sizes,
        {
            method: [
                by_key[(method, size)]["logit_mae"] for size in sample_sizes
            ]
            for method in METHODS
        },
        context.figure_path("logit-mae-by-calibration-size.png"),
        title="Logit drift versus activation calibration method and sample count",
        xlabel="calibration samples",
        ylabel="mean absolute logit error",
    )
    figure_mse = plot_series(
        sample_sizes,
        {
            method: [
                by_key[(method, size)]["mean_activation_mse"]
                for size in sample_sizes
            ]
            for method in METHODS
        },
        context.figure_path("activation-mse-by-calibration-size.png"),
        title="Activation reconstruction MSE by calibration method",
        xlabel="calibration samples",
        ylabel="mean activation MSE",
    )

    metrics = {
        "calibration_sizes": {
            "value": len(sample_sizes),
            "unit": "settings",
            "direction": "neutral",
        },
        "default_calibration_size": {
            "value": default_size,
            "unit": "samples",
            "direction": "neutral",
        },
        "fp32_accuracy": {
            "value": baseline_accuracy,
            "unit": "ratio",
            "direction": "higher",
        },
        "min_accuracy": {
            "value": float(min(row["accuracy"] for row in rows)),
            "unit": "ratio",
            "direction": "higher",
        },
        "best_method": {
            "value": best_method,
            "unit": "",
            "direction": "neutral",
        },
        "best_logit_mae": {
            "value": at_default[best_method]["logit_mae"],
            "unit": "abs (logit)",
            "direction": "lower",
        },
    }
    for method in METHODS:
        prefix = method
        metrics[f"{prefix}_logit_mae"] = {
            "value": at_default[method]["logit_mae"],
            "unit": "abs (logit)",
            "direction": "lower",
        }
        metrics[f"{prefix}_activation_mse"] = {
            "value": at_default[method]["mean_activation_mse"],
            "unit": "MSE",
            "direction": "lower",
        }
        metrics[f"{prefix}_max_clipping_fraction"] = {
            "value": at_default[method]["max_clipping_fraction"],
            "unit": "fraction",
            "direction": "lower",
        }
        metrics[f"{prefix}_accuracy"] = {
            "value": at_default[method]["accuracy"],
            "unit": "ratio",
            "direction": "higher",
        }
    metrics["mse_vs_minmax_logit_reduction"] = {
        "value": (minmax_mae - at_default["mse"]["logit_mae"])
        / max(1e-12, minmax_mae),
        "unit": "ratio",
        "direction": "higher",
    }
    metrics["best_activation_mse"] = {
        "value": min(
            at_default[method]["mean_activation_mse"] for method in METHODS
        ),
        "unit": "MSE",
        "direction": "lower",
    }

    notes = [
        "Weights are per-channel symmetric INT8 in every row, so differences come only from activation clipping.",
        "Quantisation is fake: values are quantised and dequantised before float arithmetic; no integer kernel speed is claimed.",
        "Activation ranges are symmetric per-tensor with zero point zero, matching the module's deployment-oriented default.",
        "MSE-optimal calibration searches 101 clipping fractions between 0.5x and 1.0x of the observed absolute maximum on the calibration set.",
        "Calibration subsets are the first N training samples, not a shuffled sample; no test data is used for calibration.",
        f"Reference model: {metadata['sha256'][:16]}... trained on synthetic 8x8 patterns.",
        "Desktop numerical simulation only; not a latency, memory or energy measurement.",
    ]

    return RunOutput(
        metrics=metrics,
        measurements=rows,
        artifacts=[figure_logit, figure_mse],
        notes=notes,
        config={
            "methods": METHODS,
            "calibration_sizes": sample_sizes,
            "percentile": percentile,
            "mse_fractions": mse_fractions,
            "weight_scheme": "per-channel symmetric int8",
            "activation_scheme": "symmetric per-tensor int8",
            "reference_model_sha256": metadata["sha256"],
            "weight_records": weight_records,
        },
    )


if __name__ == "__main__":
    main(SPEC, run, __file__)
