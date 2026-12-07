"""Confidence calibration before and after controlled input shifts.

A classifier can stay accurate while its confidence becomes wrong. This
experiment measures expected calibration error (ECE) and negative log-likelihood
on clean synthetic images and on five deterministic shifts: additive noise,
reduced contrast, a central occlusion and box blur.

Two temperature-scaling strategies are compared:

* fit one temperature on clean validation data and reuse it everywhere;
* fit a separate temperature for each condition on shifted validation data.

The second is an upper bound that requires knowing the deployment condition; the
first is what a team can do without that knowledge. Accuracy is unchanged by a
positive temperature, so every difference is a confidence effect.
"""

from __future__ import annotations

import numpy as np

from mica.datasets import make_synthetic_images
from mica.experiment import ExperimentSpec, RunOutput, main
from mica.metrics import accuracy, expected_calibration_error
from mica.plotting import plot_bars, plot_grouped_bars
from mica.reference_models import load_reference_model
from mica.robustness import fit_temperature, negative_log_likelihood, softmax

SPEC = ExperimentSpec(
    domain="17-robustness-testing",
    slug="calibration-under-shift",
    title="Confidence calibration before and after controlled input shifts",
    description=(
        "Measure ECE and NLL on clean, noisy, low-contrast, occluded and "
        "blurred images; compare one clean-fitted temperature with a "
        "condition-specific temperature."
    ),
    kind="desktop",
    default_seed=2026,
)

BINS = 15


def box_blur(images: np.ndarray) -> np.ndarray:
    """3x3 box blur with edge padding, for (n, c, h, w) arrays."""
    n, c, h, w = images.shape
    padded = np.pad(images, ((0, 0), (0, 0), (1, 1), (1, 1)), mode="edge")
    total = np.zeros_like(images, dtype=np.float64)
    for dy in range(3):
        for dx in range(3):
            total += padded[:, :, dy : dy + h, dx : dx + w]
    return (total / 9.0).astype(np.float32)


def central_occlusion(images: np.ndarray, size: int) -> np.ndarray:
    """Set a central square of each image to zero."""
    result = images.copy()
    height, width = images.shape[-2:]
    size = min(size, height, width)
    top = (height - size) // 2
    left = (width - size) // 2
    result[:, :, top : top + size, left : left + size] = 0.0
    return result


def apply_condition(
    kind: str,
    value: float,
    images: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    if kind == "clean":
        return images.copy()
    if kind == "noise":
        noisy = images + rng.normal(0.0, value, size=images.shape).astype(np.float32)
        return np.clip(noisy, 0.0, 1.0).astype(np.float32)
    if kind == "contrast":
        return np.clip((images - 0.5) * value + 0.5, 0.0, 1.0).astype(np.float32)
    if kind == "occlusion":
        return central_occlusion(images, int(value))
    if kind == "blur":
        return box_blur(images)
    raise ValueError(f"unknown condition kind {kind!r}")


def evaluate_condition(
    logits: np.ndarray,
    labels: np.ndarray,
    temperature: float,
) -> dict[str, float]:
    probabilities = softmax(logits / temperature)
    return {
        "accuracy": accuracy(np.argmax(probabilities, axis=1), labels),
        "ece": expected_calibration_error(probabilities, labels, bins=BINS),
        "nll": negative_log_likelihood(logits, labels, temperature=temperature),
        "mean_confidence": float(np.mean(np.max(probabilities, axis=1))),
    }


def run(context):
    config = context.config
    model, metadata = load_reference_model(config.get("model", "image-tiny-cnn"))

    validation_per_class = int(config.get("validation_per_class", 100))
    test_per_class = int(config.get("test_per_class", 120))
    noise_sigma = float(config.get("noise_sigma", 0.6))
    contrast_factor = float(config.get("contrast_factor", 0.5))
    occlusion_size = int(config.get("occlusion_size", 4))
    bins = int(config.get("bins", BINS))

    if bins < 2:
        raise ValueError("bins must be >= 2")

    def build_set(per_class: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
        images, labels = make_synthetic_images(per_class, noise=0.15, seed=seed)
        return images[:, None, :, :], labels

    validation_x, validation_y = build_set(validation_per_class, seed=7)
    test_x, test_y = build_set(test_per_class, seed=99)

    conditions = [
        {"name": "clean", "kind": "clean", "value": 0.0},
        {"name": f"noise-{noise_sigma:g}", "kind": "noise", "value": noise_sigma},
        {
            "name": f"contrast-{contrast_factor:g}",
            "kind": "contrast",
            "value": contrast_factor,
        },
        {
            "name": f"occlusion-{occlusion_size}x{occlusion_size}",
            "kind": "occlusion",
            "value": float(occlusion_size),
        },
        {"name": "blur-3x3", "kind": "blur", "value": 0.0},
    ]

    shifted_validation = {}
    shifted_test = {}
    for index, condition in enumerate(conditions):
        shift_rng = np.random.default_rng(context.seed + 1000 * index)
        shifted_validation[condition["name"]] = apply_condition(
            condition["kind"], condition["value"], validation_x, shift_rng
        )
        shifted_test[condition["name"]] = apply_condition(
            condition["kind"], condition["value"], test_x, shift_rng
        )

    clean_validation_logits = model.forward(shifted_validation["clean"], cache=False)
    clean_fit = fit_temperature(clean_validation_logits, validation_y)

    rows = []
    for condition in conditions:
        name = condition["name"]
        validation_logits = model.forward(shifted_validation[name], cache=False)
        test_logits = model.forward(shifted_test[name], cache=False)
        condition_fit = fit_temperature(validation_logits, validation_y)
        uncalibrated = evaluate_condition(test_logits, test_y, 1.0)
        clean_temperature = evaluate_condition(
            test_logits, test_y, clean_fit["temperature"]
        )
        condition_temperature = evaluate_condition(
            test_logits, test_y, condition_fit["temperature"]
        )
        rows.append(
            {
                "condition": name,
                "kind": condition["kind"],
                "value": condition["value"],
                "test_samples": int(len(test_y)),
                "accuracy": uncalibrated["accuracy"],
                "mean_confidence": uncalibrated["mean_confidence"],
                "ece_uncalibrated": uncalibrated["ece"],
                "ece_clean_temperature": clean_temperature["ece"],
                "ece_condition_temperature": condition_temperature["ece"],
                "nll_uncalibrated": uncalibrated["nll"],
                "nll_clean_temperature": clean_temperature["nll"],
                "nll_condition_temperature": condition_temperature["nll"],
                "clean_temperature": clean_fit["temperature"],
                "condition_temperature": condition_fit["temperature"],
                "confidence_after_clean_temperature": clean_temperature[
                    "mean_confidence"
                ],
            }
        )

    by_name = {row["condition"]: row for row in rows}
    shifted = [row for row in rows if row["kind"] != "clean"]
    clean = by_name["clean"]

    def mean(rows_in, key):
        return float(np.mean([row[key] for row in rows_in]))

    def worst(rows_in, key):
        return float(np.max([row[key] for row in rows_in]))

    figure_ece = plot_grouped_bars(
        [row["condition"] for row in rows],
        {
            "uncalibrated": [row["ece_uncalibrated"] for row in rows],
            "clean-fitted T": [row["ece_clean_temperature"] for row in rows],
            "condition-fitted T": [row["ece_condition_temperature"] for row in rows],
        },
        context.figure_path("ece-by-condition.png"),
        title="Expected calibration error by input condition",
        ylabel="ECE (15 bins)",
    )
    figure_accuracy = plot_bars(
        [row["condition"] for row in rows],
        [row["accuracy"] for row in rows],
        context.figure_path("accuracy-by-condition.png"),
        title="Accuracy by input condition (unchanged by temperature)",
        ylabel="accuracy",
        ylim=(0.0, 1.05),
    )

    metrics = {
        "conditions": {
            "value": len(rows),
            "unit": "conditions",
            "direction": "neutral",
        },
        "validation_samples": {
            "value": int(len(validation_y)),
            "unit": "samples",
            "direction": "neutral",
        },
        "test_samples": {
            "value": int(len(test_y)),
            "unit": "samples",
            "direction": "neutral",
        },
        "clean_accuracy": {
            "value": clean["accuracy"],
            "unit": "ratio",
            "direction": "higher",
        },
        "mean_shifted_accuracy": {
            "value": mean(shifted, "accuracy"),
            "unit": "ratio",
            "direction": "higher",
        },
        "worst_shifted_accuracy": {
            "value": float(np.min([row["accuracy"] for row in shifted])),
            "unit": "ratio",
            "direction": "higher",
        },
        "clean_ece_uncalibrated": {
            "value": clean["ece_uncalibrated"],
            "unit": "ECE",
            "direction": "lower",
        },
        "clean_ece_after_clean_temperature": {
            "value": clean["ece_clean_temperature"],
            "unit": "ECE",
            "direction": "lower",
        },
        "mean_shifted_ece_uncalibrated": {
            "value": mean(shifted, "ece_uncalibrated"),
            "unit": "ECE",
            "direction": "lower",
        },
        "mean_shifted_ece_clean_temperature": {
            "value": mean(shifted, "ece_clean_temperature"),
            "unit": "ECE",
            "direction": "lower",
        },
        "mean_shifted_ece_condition_temperature": {
            "value": mean(shifted, "ece_condition_temperature"),
            "unit": "ECE",
            "direction": "lower",
        },
        "worst_shifted_ece_uncalibrated": {
            "value": worst(shifted, "ece_uncalibrated"),
            "unit": "ECE",
            "direction": "lower",
        },
        "worst_shifted_ece_clean_temperature": {
            "value": worst(shifted, "ece_clean_temperature"),
            "unit": "ECE",
            "direction": "lower",
        },
        "worst_shifted_ece_condition_temperature": {
            "value": worst(shifted, "ece_condition_temperature"),
            "unit": "ECE",
            "direction": "lower",
        },
        "clean_fitted_temperature": {
            "value": clean_fit["temperature"],
            "unit": "scale",
            "direction": "neutral",
        },
        "clean_fitted_nll": {
            "value": clean_fit["nll"],
            "unit": "nats",
            "direction": "lower",
        },
        "clean_temperature_ece_reduction": {
            "value": mean(shifted, "ece_uncalibrated")
            - mean(shifted, "ece_clean_temperature"),
            "unit": "ECE",
            "direction": "higher",
        },
        "condition_temperature_ece_reduction": {
            "value": mean(shifted, "ece_uncalibrated")
            - mean(shifted, "ece_condition_temperature"),
            "unit": "ECE",
            "direction": "higher",
        },
    }

    notes = [
        "Shifts are synthetic and deterministic: Gaussian pixel noise, contrast reduction, a central occlusion and a 3x3 box blur.",
        "Temperature is fitted by a deterministic 400-point log-spaced grid on validation NLL, not on the test labels.",
        "The condition-fitted temperature is an upper bound that requires knowing the deployment condition; the clean-fitted temperature is the realistic no-shift-knowledge baseline.",
        "Accuracy is invariant to positive temperature scaling, so accuracy rows are identical across calibration columns by construction.",
        "ECE uses 15 equal-width confidence bins; a different bin count changes the number, not the ordering.",
        f"Reference model: {metadata['sha256'][:16]}... trained on synthetic 8x8 patterns.",
        "Desktop only; this is a confidence-calibration study, not a sensor or MCU robustness claim.",
    ]

    return RunOutput(
        metrics=metrics,
        measurements=rows,
        artifacts=[figure_ece, figure_accuracy],
        notes=notes,
        config={
            "bins": bins,
            "conditions": conditions,
            "noise_sigma": noise_sigma,
            "contrast_factor": contrast_factor,
            "occlusion_size": occlusion_size,
            "temperature_grid": {
                "minimum": clean_fit["grid_min"],
                "maximum": clean_fit["grid_max"],
                "points": clean_fit["grid_points"],
            },
            "reference_model_sha256": metadata["sha256"],
        },
    )


if __name__ == "__main__":
    main(SPEC, run, __file__)
