"""Compare float z-score normalisation with fixed-point and int8 pipelines.

Four input pipelines feed the same reference CNN:

- raw pixels in [0, 1], the distribution the model was trained on;
- float z-score using the calibration mean and standard deviation;
- Q1.15 fixed-point normalisation with a saturating [-1, 1) output range;
- Q1.15 fixed-point normalisation with a Q2.14 output range (value_scale 2);
- float z-score followed by per-tensor int8 affine quantisation.

The saturating Q1.15 case is included on purpose. Z-scores on this calibration
range exceed 1.0, so a Q1.15 output clips them. That is a format-range failure,
not a rounding failure, and it shows why the output scaling must be chosen from
the measured activation range.
"""

from __future__ import annotations

import numpy as np

from mica.datasets import make_synthetic_images
from mica.experiment import ExperimentSpec, RunOutput, main
from mica.plotting import plot_bars
from mica.preprocessing import (
    affine_round_trip,
    normalize_q15,
    zscore_normalize,
)
from mica.quantization import quantization_error
from mica.reference_models import load_reference_model

SPEC = ExperimentSpec(
    domain="08-input-preprocessing",
    slug="normalization-parity",
    title="Normalisation parity: float, fixed-point and int8",
    description=(
        "Run raw, float z-score, Q1.15 and int8 input pipelines through the "
        "reference CNN; measure input error, logit drift and agreement."
    ),
    kind="desktop",
    default_seed=2026,
)


def _accuracy(logits: np.ndarray, labels: np.ndarray) -> float:
    return float(np.mean(np.argmax(logits, axis=1) == labels))


def run(context):
    config = context.config
    calibration_seed = int(config.get("calibration_seed", context.seed))
    calibration_per_class = int(config.get("calibration_per_class", 80))
    eval_seed = int(config.get("eval_seed", 777))
    eval_per_class = int(config.get("eval_per_class", 40))
    q15_scales = [float(value) for value in config.get("q15_scales", [1.0, 2.0])]

    calibration, _ = make_synthetic_images(
        n_per_class=calibration_per_class,
        image_shape=(8, 8),
        n_classes=3,
        seed=calibration_seed,
    )
    images, labels = make_synthetic_images(
        n_per_class=eval_per_class,
        image_shape=(8, 8),
        n_classes=3,
        seed=eval_seed,
    )
    mean = float(calibration.mean())
    std = float(calibration.std())

    model, metadata = load_reference_model("image-tiny-cnn")
    raw_logits = model.forward(images[:, None, :, :], cache=False)

    normalised, _, _ = zscore_normalize(images, mean=mean, std=std)
    float_logits = model.forward(
        normalised.astype(np.float32)[:, None, :, :], cache=False
    )

    pipelines = [
        {
            "pipeline": "raw_float",
            "logits": raw_logits,
            "input_error": None,
            "clipped_fraction": 0.0,
        },
        {
            "pipeline": "zscore_float",
            "logits": float_logits,
            "input_error": {
                "mae": 0.0,
                "rmse": 0.0,
                "max_abs": 0.0,
                "relative_mae": 0.0,
            },
            "clipped_fraction": 0.0,
        },
    ]

    for value_scale in q15_scales:
        codes, reconstructed = normalize_q15(
            images, mean=mean, std=std, value_scale=value_scale
        )
        logits = model.forward(
            reconstructed.astype(np.float32)[:, None, :, :], cache=False
        )
        error = quantization_error(normalised, reconstructed)
        name = f"q15_scale_{value_scale:.1f}".replace(".", "_")
        pipelines.append(
            {
                "pipeline": name,
                "logits": logits,
                "input_error": error,
                "clipped_fraction": float(
                    np.mean(np.abs(normalised) > value_scale)
                ),
            }
        )

    int8_reconstructed, _, _ = affine_round_trip(normalised)
    int8_logits = model.forward(
        int8_reconstructed.astype(np.float32)[:, None, :, :], cache=False
    )
    pipelines.append(
        {
            "pipeline": "zscore_int8",
            "logits": int8_logits,
            "input_error": quantization_error(normalised, int8_reconstructed),
            "clipped_fraction": 0.0,
        }
    )

    rows = []
    for pipeline in pipelines:
        logits = pipeline["logits"]
        rows.append(
            {
                "kind": "pipeline",
                "pipeline": pipeline["pipeline"],
                "accuracy": _accuracy(logits, labels),
                "logit_max_abs_diff_vs_float": (
                    None
                    if pipeline["pipeline"] == "zscore_float"
                    else float(np.max(np.abs(logits - float_logits)))
                ),
                "prediction_agreement_vs_float": (
                    None
                    if pipeline["pipeline"] == "zscore_float"
                    else float(
                        np.mean(
                            np.argmax(logits, axis=1)
                            == np.argmax(float_logits, axis=1)
                        )
                    )
                ),
                "input_max_abs_error_vs_float_zscore": (
                    None
                    if pipeline["input_error"] is None
                    else pipeline["input_error"]["max_abs"]
                ),
                "clipped_fraction": pipeline["clipped_fraction"],
            }
        )

    by_name = {row["pipeline"]: row for row in rows}
    accuracy_figure = plot_bars(
        [row["pipeline"] for row in rows],
        [row["accuracy"] for row in rows],
        context.figure_path("pipeline-accuracy.png"),
        title="Accuracy by input pipeline (desktop, synthetic images)",
        ylabel="accuracy",
    )
    error_figure = plot_bars(
        [row["pipeline"] for row in rows],
        [row["logit_max_abs_diff_vs_float"] or 0.0 for row in rows],
        context.figure_path("logit-drift.png"),
        title="Maximum logit drift relative to float z-score",
        ylabel="max |logit difference|",
    )

    metrics = {
        "calibration_images": {
            "value": int(calibration.shape[0]),
            "unit": "images",
            "direction": "neutral",
        },
        "eval_images": {
            "value": int(images.shape[0]),
            "unit": "images",
            "direction": "neutral",
        },
        "calibration_mean": {
            "value": mean,
            "unit": "pixel value",
            "direction": "neutral",
        },
        "calibration_std": {
            "value": std,
            "unit": "pixel value",
            "direction": "neutral",
        },
        "raw_accuracy": {
            "value": by_name["raw_float"]["accuracy"],
            "unit": "fraction",
            "direction": "higher",
        },
        "float_zscore_accuracy": {
            "value": by_name["zscore_float"]["accuracy"],
            "unit": "fraction",
            "direction": "higher",
        },
        "float_zscore_logit_drift": {
            "value": by_name["zscore_float"]["logit_max_abs_diff_vs_float"] or 0.0,
            "unit": "logit units",
            "direction": "lower",
        },
        "q15_saturating_accuracy": {
            "value": by_name["q15_scale_1_0"]["accuracy"],
            "unit": "fraction",
            "direction": "higher",
        },
        "q15_saturating_logit_drift": {
            "value": by_name["q15_scale_1_0"]["logit_max_abs_diff_vs_float"],
            "unit": "logit units",
            "direction": "lower",
        },
        "q15_saturating_input_error": {
            "value": by_name["q15_scale_1_0"]["input_max_abs_error_vs_float_zscore"],
            "unit": "normalised units",
            "direction": "lower",
        },
        "q15_saturating_clipped_fraction": {
            "value": by_name["q15_scale_1_0"]["clipped_fraction"],
            "unit": "fraction",
            "direction": "lower",
        },
        "q15_scaled_accuracy": {
            "value": by_name["q15_scale_2_0"]["accuracy"],
            "unit": "fraction",
            "direction": "higher",
        },
        "q15_scaled_logit_drift": {
            "value": by_name["q15_scale_2_0"]["logit_max_abs_diff_vs_float"],
            "unit": "logit units",
            "direction": "lower",
        },
        "q15_scaled_input_error": {
            "value": by_name["q15_scale_2_0"]["input_max_abs_error_vs_float_zscore"],
            "unit": "normalised units",
            "direction": "lower",
        },
        "q15_scaled_clipped_fraction": {
            "value": by_name["q15_scale_2_0"]["clipped_fraction"],
            "unit": "fraction",
            "direction": "lower",
        },
        "int8_accuracy": {
            "value": by_name["zscore_int8"]["accuracy"],
            "unit": "fraction",
            "direction": "higher",
        },
        "int8_logit_drift": {
            "value": by_name["zscore_int8"]["logit_max_abs_diff_vs_float"],
            "unit": "logit units",
            "direction": "lower",
        },
        "int8_input_error": {
            "value": by_name["zscore_int8"]["input_max_abs_error_vs_float_zscore"],
            "unit": "normalised units",
            "direction": "lower",
        },
        "int8_agreement": {
            "value": by_name["zscore_int8"]["prediction_agreement_vs_float"],
            "unit": "fraction",
            "direction": "higher",
        },
        "pipeline_count": {
            "value": len(rows),
            "unit": "pipelines",
            "direction": "neutral",
        },
    }

    notes = [
        "The model was trained on raw pixels in [0, 1]; the z-score pipelines deliberately test a distribution shift as well as numerical parity.",
        "The calibration set is the 240-image generator run used for the reference model; the evaluation set uses a different seed.",
        "Q1.15 inputs and the mean are quantised to 15 fractional bits; the reciprocal is Q8.8 and products are accumulated in int64.",
        "value_scale 1.0 gives a [-1, 1) output range; value_scale 2.0 behaves like Q2.14 and represents z-scores up to 2.0.",
        "Clipped fraction counts inputs whose z-score magnitude exceeds the chosen output range; int8 parameters are fitted to the tensor range, so it does not clip.",
        "int8 uses per-tensor asymmetric affine parameters fitted to the float z-score tensor, then dequantises before the model.",
        "All inference is float32 NumPy on a desktop; the fixed-point path quantises the input representation but the model itself is not an integer kernel.",
        "Accuracy is on a synthetic 3-class generator, not a general vision benchmark.",
    ]

    return RunOutput(
        metrics=metrics,
        measurements=rows,
        artifacts=[accuracy_figure, error_figure],
        notes=notes,
        config={
            "calibration_seed": calibration_seed,
            "calibration_per_class": calibration_per_class,
            "eval_seed": eval_seed,
            "eval_per_class": eval_per_class,
            "q15_scales": q15_scales,
            "reference_model_sha256": metadata["sha256"],
            "dataset": "synthetic-images",
        },
    )


if __name__ == "__main__":
    main(SPEC, run, __file__)
