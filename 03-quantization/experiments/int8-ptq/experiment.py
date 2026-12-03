"""Post-training quantisation of the shared reference model.

Four INT8 variants isolate the contribution of per-channel weight scales and
activation quantisation. An INT4 weight variant is included as an exploratory
numerical result. Accuracy and logit error are reported together: a model can
keep its argmax decision while its numeric output drifts substantially.
"""

from __future__ import annotations

import numpy as np

from mica.datasets import make_synthetic_images, train_test_split_arrays
from mica.experiment import ExperimentSpec, RunOutput, main
from mica.metrics import accuracy
from mica.plotting import plot_bars
from mica.quantization import quantization_error, simulate_ptq
from mica.reference_models import load_reference_model

SPEC = ExperimentSpec(
    domain="03-quantization",
    slug="int8-ptq",
    title="INT8 post-training quantisation of a small CNN",
    description=(
        "Quantise the shared reference CNN with per-tensor and per-channel "
        "weights, with and without activation quantisation, and measure task "
        "accuracy plus logit drift."
    ),
    kind="desktop",
    default_seed=2026,
)

SCHEMES = [
    {
        "name": "fp32",
        "bits": 8,
        "per_channel_weights": False,
        "quantize_activations": False,
        "skip": True,
    },
    {
        "name": "int8-weights-per-tensor",
        "bits": 8,
        "per_channel_weights": False,
        "quantize_activations": False,
    },
    {
        "name": "int8-weights-per-channel",
        "bits": 8,
        "per_channel_weights": True,
        "quantize_activations": False,
    },
    {
        "name": "int8-full-per-tensor",
        "bits": 8,
        "per_channel_weights": False,
        "quantize_activations": True,
    },
    {
        "name": "int8-full-per-channel",
        "bits": 8,
        "per_channel_weights": True,
        "quantize_activations": True,
    },
    {
        "name": "int4-full-per-channel",
        "bits": 4,
        "per_channel_weights": True,
        "quantize_activations": True,
    },
]


def logit_error(reference: np.ndarray, candidate: np.ndarray) -> dict[str, float]:
    return quantization_error(reference, candidate)


def storage_estimate(parameters: int, bits: int) -> dict[str, int]:
    weight_bytes = (parameters * bits + 7) // 8
    return {
        "parameter_count": parameters,
        "weight_bits": bits,
        "weight_bytes": weight_bytes,
        "scale_overhead_bytes_lower_bound": 0,
    }


def run(context):
    seed = context.seed
    config = context.config
    model, metadata = load_reference_model("image-tiny-cnn")

    images, labels = make_synthetic_images(
        n_per_class=int(config.get("n_per_class", 80)), seed=seed
    )
    images = images[:, None, :, :]
    x_train, y_train, x_test, y_test = train_test_split_arrays(
        [images, labels], test_fraction=0.25, seed=seed
    )
    calibration_count = min(int(config.get("calibration_samples", 40)), len(x_train))
    calibration = x_train[:calibration_count]

    baseline_logits = model.forward(x_test, cache=False)
    baseline_accuracy = accuracy(np.argmax(baseline_logits, axis=1), y_test)

    measurements: list[dict] = []
    metrics: dict[str, dict] = {}
    comparison: list[dict] = []

    for scheme in SCHEMES:
        name = scheme["name"]
        if scheme.get("skip"):
            logits = baseline_logits
            weight_records = []
            activation_records = []
        else:
            result = simulate_ptq(
                model,
                calibration,
                x_test,
                bits=int(scheme["bits"]),
                per_channel_weights=bool(scheme["per_channel_weights"]),
                quantize_activations=bool(scheme["quantize_activations"]),
            )
            logits = result["logits"]
            weight_records = result["weight_records"]
            activation_records = result["activation_records"]

        error = logit_error(baseline_logits, logits)
        task_accuracy = accuracy(np.argmax(logits, axis=1), y_test)
        weight_mae = float(np.mean([row["weight_mae"] for row in weight_records])) if weight_records else 0.0
        weight_snr = (
            float(np.mean([row["weight_snr_db"] for row in weight_records]))
            if weight_records
            else None
        )
        record = {
            "scheme": name,
            "bits": int(scheme["bits"]),
            "per_channel_weights": bool(scheme["per_channel_weights"]),
            "activations_quantized": bool(scheme["quantize_activations"]),
            "test_accuracy": task_accuracy,
            "accuracy_delta": task_accuracy - baseline_accuracy,
            "logit_mae": error["mae"],
            "logit_rmse": error["rmse"],
            "logit_max_abs": error["max_abs"],
            "logit_cosine_similarity": error["cosine_similarity"],
            "mean_weight_mae": weight_mae,
            "mean_weight_snr_db": weight_snr,
            "weight_bits": 32 if scheme.get("skip") else int(scheme["bits"]),
            "weight_bytes": storage_estimate(
                model.parameter_count(), 32 if scheme.get("skip") else int(scheme["bits"])
            )["weight_bytes"],
        }
        comparison.append(record)
        measurements.append(record)

        prefix = name.replace("-", "_")
        metrics[f"{prefix}_accuracy"] = {
            "value": task_accuracy,
            "unit": "ratio",
            "direction": "higher",
        }
        metrics[f"{prefix}_logit_mae"] = {
            "value": error["mae"],
            "unit": "abs (logit)",
            "direction": "lower",
        }
        metrics[f"{prefix}_logit_cosine"] = {
            "value": error["cosine_similarity"],
            "unit": "ratio",
            "direction": "higher",
        }

    metrics["fp32_reference_accuracy"] = {
        "value": baseline_accuracy,
        "unit": "ratio",
        "direction": "higher",
    }
    metrics["int8_per_channel_weight_improvement"] = {
        "value": (
            comparison[1]["mean_weight_mae"] - comparison[2]["mean_weight_mae"]
        )
        / max(1e-12, comparison[1]["mean_weight_mae"]),
        "unit": "ratio",
        "direction": "higher",
    }
    metrics["int8_full_accuracy_delta"] = {
        "value": comparison[4]["accuracy_delta"],
        "unit": "ratio",
        "direction": "higher",
    }

    accuracy_figure = plot_bars(
        [row["scheme"] for row in comparison],
        [row["test_accuracy"] for row in comparison],
        context.figure_path("accuracy-by-scheme.png"),
        title="Test accuracy after weight/activation quantisation",
        ylabel="accuracy",
    )
    error_figure = plot_bars(
        [row["scheme"] for row in comparison],
        [row["logit_mae"] for row in comparison],
        context.figure_path("logit-mae-by-scheme.png"),
        title="Logit drift relative to FP32",
        ylabel="mean absolute error",
    )

    notes = [
        "Quantisation is fake quantisation: values are quantised and dequantised before float arithmetic.",
        "No latency or energy claim is made; this experiment measures numerical behaviour only.",
        "Activation scales are symmetric per-tensor, derived from a 40-sample calibration subset of the training split.",
        "Per-channel weight scales are per output channel (axis 0).",
        "INT4 is exploratory; packing is only reflected in the storage estimate, not in the forward pass.",
        f"Reference model: {metadata['sha256'][:16]}... trained on synthetic data.",
    ]

    return RunOutput(
        metrics=metrics,
        measurements=measurements,
        artifacts=[accuracy_figure, error_figure],
        notes=notes,
        config={
            "scheme_details": SCHEMES,
            "calibration_samples": calibration_count,
            "evaluation_samples": int(len(x_test)),
            "reference_model_sha256": metadata["sha256"],
            "storage_estimates": [
                storage_estimate(model.parameter_count(), bits) for bits in (32, 8, 4)
            ],
        },
    )


if __name__ == "__main__":
    main(SPEC, run, __file__)
