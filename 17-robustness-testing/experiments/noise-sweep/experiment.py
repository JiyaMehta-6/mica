"""Accuracy and confidence versus additive input noise.

The reference CNN is evaluated on clean synthetic images and on the same images
with Gaussian noise added at increasing standard deviation. Inputs are clipped
to [0, 1] after noise, as a real camera pipeline would.

For each noise level the experiment reports task accuracy, mean top-class
confidence, mean probability of the true class, the logit margin and agreement
with the clean prediction. Three trials are averaged per level.

This is a `desktop` experiment. It measures sensitivity to synthetic pixel
noise, not sensor noise on a physical camera or MCU.
"""

from __future__ import annotations

import numpy as np

from mica.datasets import make_synthetic_images
from mica.experiment import ExperimentSpec, RunOutput, main
from mica.metrics import accuracy
from mica.plotting import plot_series
from mica.reference_models import load_reference_model
from mica.robustness import max_softmax, predictive_entropy, softmax

SPEC = ExperimentSpec(
    domain="17-robustness-testing",
    slug="noise-sweep",
    title="Accuracy and confidence versus additive input noise",
    description=(
        "Add Gaussian pixel noise to held-out synthetic images and measure "
        "accuracy, confidence, true-class probability, margin and agreement "
        "with clean predictions."
    ),
    kind="desktop",
    default_seed=2026,
)


def run(context):
    config = context.config
    per_class = int(config.get("n_per_class", 150))
    data_noise = float(config.get("data_noise", 0.15))
    evaluation_seed = int(config.get("evaluation_seed", 99))
    sigmas = [float(value) for value in config.get("noise_sigmas", [0.0])]
    trials = int(config.get("trials", 3))
    if any(sigma < 0.0 for sigma in sigmas):
        raise ValueError("noise sigmas must be non-negative")
    if trials < 1:
        raise ValueError("trials must be >= 1")

    model, _ = load_reference_model(config.get("model", "image-tiny-cnn"))
    images, labels = make_synthetic_images(
        per_class, noise=data_noise, seed=evaluation_seed
    )
    images = images[:, None, :, :]

    clean_logits = model.forward(images, cache=False)
    clean_predictions = np.argmax(clean_logits, axis=1)
    clean_accuracy = accuracy(clean_predictions, labels)

    rows = []
    for sigma_index, sigma in enumerate(sigmas):
        trial_accuracy = []
        trial_confidence = []
        trial_true_probability = []
        trial_margin = []
        trial_entropy = []
        trial_agreement = []
        for trial in range(trials):
            rng = np.random.default_rng(context.seed + sigma_index * 1000 + trial)
            noisy = images + rng.normal(
                0.0, sigma, size=images.shape
            ).astype(np.float32)
            noisy = np.clip(noisy, 0.0, 1.0).astype(np.float32)
            logits = model.forward(noisy, cache=False)
            probabilities = softmax(logits)
            predictions = np.argmax(logits, axis=1)
            top_two = np.sort(logits, axis=1)[:, -2:]
            trial_accuracy.append(accuracy(predictions, labels))
            trial_confidence.append(float(np.mean(max_softmax(logits))))
            trial_true_probability.append(
                float(np.mean(probabilities[np.arange(len(labels)), labels]))
            )
            trial_margin.append(float(np.mean(top_two[:, 1] - top_two[:, 0])))
            trial_entropy.append(float(np.mean(predictive_entropy(probabilities))))
            trial_agreement.append(float(np.mean(predictions == clean_predictions)))

        rows.append(
            {
                "kind": "noise",
                "sigma": sigma,
                "trials": trials,
                "accuracy": float(np.mean(trial_accuracy)),
                "accuracy_std": float(np.std(trial_accuracy)),
                "mean_confidence": float(np.mean(trial_confidence)),
                "mean_true_probability": float(np.mean(trial_true_probability)),
                "mean_logit_margin": float(np.mean(trial_margin)),
                "mean_entropy": float(np.mean(trial_entropy)),
                "agreement_with_clean": float(np.mean(trial_agreement)),
            }
        )

    by_sigma = {row["sigma"]: row for row in rows}

    def first_below(threshold: float) -> float:
        for row in rows:
            if row["accuracy"] < threshold:
                return row["sigma"]
        return -1.0

    def value_at(sigma: float, key: str) -> float:
        return float(by_sigma[sigma][key]) if sigma in by_sigma else -1.0

    sigma_90 = first_below(0.9)
    sigma_50 = first_below(0.5)

    figure_accuracy = plot_series(
        sigmas,
        {"accuracy": [row["accuracy"] for row in rows]},
        context.figure_path("accuracy-vs-noise.png"),
        title="Accuracy versus additive Gaussian pixel noise",
        xlabel="noise standard deviation",
        ylabel="accuracy",
    )
    figure_confidence = plot_series(
        sigmas,
        {
            "top-class confidence": [row["mean_confidence"] for row in rows],
            "true-class probability": [
                row["mean_true_probability"] for row in rows
            ],
            "agreement with clean": [
                row["agreement_with_clean"] for row in rows
            ],
        },
        context.figure_path("confidence-vs-noise.png"),
        title="Confidence versus additive Gaussian pixel noise",
        xlabel="noise standard deviation",
        ylabel="probability",
    )

    metrics = {
        "model": {
            "value": config.get("model", "image-tiny-cnn"),
            "unit": "",
            "direction": "neutral",
        },
        "evaluation_samples": {
            "value": int(len(images)),
            "unit": "samples",
            "direction": "neutral",
        },
        "noise_levels": {
            "value": len(sigmas),
            "unit": "settings",
            "direction": "neutral",
        },
        "trials": {
            "value": trials,
            "unit": "trials",
            "direction": "neutral",
        },
        "clean_accuracy": {
            "value": clean_accuracy,
            "unit": "fraction",
            "direction": "higher",
        },
        "sigma_for_90pct_accuracy": {
            "value": sigma_90,
            "unit": "noise std",
            "direction": "higher",
        },
        "sigma_for_50pct_accuracy": {
            "value": sigma_50,
            "unit": "noise std",
            "direction": "higher",
        },
        "accuracy_at_0.5": {
            "value": value_at(0.5, "accuracy"),
            "unit": "fraction",
            "direction": "higher",
        },
        "accuracy_at_1.0": {
            "value": value_at(1.0, "accuracy"),
            "unit": "fraction",
            "direction": "higher",
        },
        "accuracy_at_2.0": {
            "value": value_at(2.0, "accuracy"),
            "unit": "fraction",
            "direction": "higher",
        },
        "confidence_at_1.0": {
            "value": value_at(1.0, "mean_confidence"),
            "unit": "probability",
            "direction": "higher",
        },
        "confidence_at_2.0": {
            "value": value_at(2.0, "mean_confidence"),
            "unit": "probability",
            "direction": "higher",
        },
        "true_probability_at_1.0": {
            "value": value_at(1.0, "mean_true_probability"),
            "unit": "probability",
            "direction": "higher",
        },
        "agreement_at_1.0": {
            "value": value_at(1.0, "agreement_with_clean"),
            "unit": "fraction",
            "direction": "higher",
        },
        "accuracy_drop_at_1.0": {
            "value": clean_accuracy - value_at(1.0, "accuracy"),
            "unit": "fraction",
            "direction": "lower",
        },
        "confidence_drop_at_2.0": {
            "value": value_at(0.0, "mean_confidence")
            - value_at(2.0, "mean_confidence"),
            "unit": "probability",
            "direction": "lower",
        },
    }

    notes = [
        "The model is the committed image-tiny-cnn; images are freshly generated synthetic patterns from seed 99, not the training split.",
        "Noise is additive Gaussian per pixel and inputs are clipped to [0, 1] afterwards, as a camera pipeline would clip.",
        "Three independent noise draws are averaged per sigma; the clean prediction is fixed once per image.",
        "Accuracy is against the true labels of the clean images, so a noisy image that changes the argmax counts as an error even if the visual class is ambiguous.",
        "Confidence is the largest softmax probability; true-class probability is the softmax value of the labelled class.",
        "The logit margin is the difference between the two largest logits, reported in logits rather than probability.",
        "Degradation is not a sensor measurement: there is no optics, exposure, colour pipeline, compression or MCU capture path.",
        "The synthetic classes are well separated, so the model tolerates substantial noise before accuracy falls.",
        "A single 1,299-parameter model and one data generator; do not generalise the threshold to other models or tasks.",
        "This is a desktop experiment.",
    ]

    return RunOutput(
        metrics=metrics,
        measurements=rows,
        artifacts=[figure_accuracy, figure_confidence],
        notes=notes,
        config={
            "noise_sigmas": sigmas,
            "trials": trials,
            "n_per_class": per_class,
            "data_noise": data_noise,
            "evaluation_seed": evaluation_seed,
        },
    )


if __name__ == "__main__":
    main(SPEC, run, __file__)
