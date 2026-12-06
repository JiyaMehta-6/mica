"""Out-of-distribution detection with confidence, max logit and energy.

A classifier trained on three synthetic patterns is shown inputs it was never
trained on: uniform noise, inverted images, a checkerboard and images with
heavy additive noise. The experiment asks whether a simple score can separate
those inputs from in-distribution data.

Three scores are compared:

* **max softmax**, the largest predicted probability (higher = in-distribution);
* **max logit**, the largest raw output (higher = in-distribution);
* **energy**, ``−logsumexp(logits)`` (higher = out-of-distribution).

AUROC is computed with out-of-distribution as the positive class. The
true-positive rate is also reported at a threshold chosen for a 5% false
positive rate on in-distribution data.

This is a `desktop` experiment. It does not claim that any of these scores is a
deployable OOD detector for a real model.
"""

from __future__ import annotations

import numpy as np

from mica.datasets import make_synthetic_images
from mica.experiment import ExperimentSpec, RunOutput, main
from mica.plotting import plot_grouped_bars
from mica.reference_models import load_reference_model
from mica.robustness import (
    auroc,
    energy_score,
    max_logit,
    max_softmax,
    tpr_at_fpr,
)

SPEC = ExperimentSpec(
    domain="17-robustness-testing",
    slug="ood-detection",
    title="Out-of-distribution detection with confidence and energy scores",
    description=(
        "Compare max softmax, max logit and energy scores on uniform noise, "
        "inverted images, checkerboards and heavily noised images."
    ),
    kind="desktop",
    default_seed=2026,
)


def make_ood(
    kind: str,
    images: np.ndarray,
    rng: np.random.Generator,
    noise_sigma: float,
) -> np.ndarray:
    if kind == "uniform":
        return rng.random(images.shape).astype(np.float32)
    if kind == "inverted":
        return (1.0 - images).astype(np.float32)
    if kind == "checker":
        pattern = (np.indices(images.shape[-2:]).sum(axis=0) % 2).astype(np.float32)
        return np.broadcast_to(pattern, images.shape).copy()
    if kind == "noise_1p5":
        noisy = images + rng.normal(0.0, noise_sigma, size=images.shape).astype(
            np.float32
        )
        return np.clip(noisy, 0.0, 1.0).astype(np.float32)
    raise ValueError(f"unknown OOD kind {kind!r}")


def scores(logits: np.ndarray) -> dict[str, np.ndarray]:
    confidence = max_softmax(logits)
    top_logit = max_logit(logits)
    energy = energy_score(logits)
    # Reorient every score so that higher means more out-of-distribution.
    return {
        "energy": energy,
        "max_softmax": -confidence,
        "max_logit": -top_logit,
        "_confidence": confidence,
        "_logit": top_logit,
    }


def run(context):
    config = context.config
    per_class = int(config.get("n_per_class", 150))
    data_noise = float(config.get("data_noise", 0.15))
    evaluation_seed = int(config.get("evaluation_seed", 99))
    ood_seed = int(config.get("ood_seed", 1234))
    ood_types = [str(value) for value in config.get("ood_types", ["uniform"])]
    noise_sigma = float(config.get("noise_sigma", 1.5))
    temperature = float(config.get("temperature", 1.0))
    if not ood_types:
        raise ValueError("at least one OOD type is required")
    if noise_sigma <= 0.0:
        raise ValueError("noise_sigma must be positive")
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")

    model, _ = load_reference_model(config.get("model", "image-tiny-cnn"))
    images, _ = make_synthetic_images(
        per_class, noise=data_noise, seed=evaluation_seed
    )
    images = images[:, None, :, :]

    rng = np.random.default_rng(ood_seed)
    id_scores = scores(model.forward(images, cache=False))

    ood_scores: dict[str, dict[str, np.ndarray]] = {}
    for kind in ood_types:
        generated = make_ood(kind, images, rng, noise_sigma)
        ood_scores[kind] = scores(model.forward(generated, cache=False))

    score_names = ["energy", "max_softmax", "max_logit"]
    rows = []
    for kind in ood_types:
        for name in score_names:
            positive = ood_scores[kind][name]
            negative = id_scores[name]
            detection = tpr_at_fpr(positive, negative, fpr=0.05)
            rows.append(
                {
                    "kind": "ood",
                    "ood_type": kind,
                    "score": name,
                    "auroc": auroc(positive, negative),
                    "tpr_at_5pct_fpr": detection["tpr"],
                    "measured_fpr": detection["measured_fpr"],
                    "threshold": detection["threshold"],
                    "id_mean": float(np.mean(negative)),
                    "ood_mean": float(np.mean(positive)),
                    "id_samples": int(negative.size),
                    "ood_samples": int(positive.size),
                }
            )

    pooled = {
        name: np.concatenate([ood_scores[kind][name] for kind in ood_types])
        for name in score_names
    }
    pooled_rows = []
    for name in score_names:
        detection = tpr_at_fpr(pooled[name], id_scores[name], fpr=0.05)
        pooled_rows.append(
            {
                "kind": "pooled",
                "ood_type": "all",
                "score": name,
                "auroc": auroc(pooled[name], id_scores[name]),
                "tpr_at_5pct_fpr": detection["tpr"],
                "measured_fpr": detection["measured_fpr"],
                "threshold": detection["threshold"],
                "id_mean": float(np.mean(id_scores[name])),
                "ood_mean": float(np.mean(pooled[name])),
                "id_samples": int(id_scores[name].size),
                "ood_samples": int(pooled[name].size),
            }
        )

    by_key = {
        (row["ood_type"], row["score"]): row for row in rows + pooled_rows
    }

    def auroc_at(ood_type: str, score: str) -> float:
        return float(by_key[(ood_type, score)]["auroc"])

    labels = ood_types + ["all"]
    figure = plot_grouped_bars(
        labels,
        {
            "energy": [auroc_at(label, "energy") for label in labels],
            "max softmax (inverted)": [
                auroc_at(label, "max_softmax") for label in labels
            ],
            "max logit (inverted)": [
                auroc_at(label, "max_logit") for label in labels
            ],
        },
        context.figure_path("auroc-by-ood-type.png"),
        title="AUROC by OOD type and score",
        ylabel="AUROC (OOD positive)",
    )

    raw_confidence_id = id_scores["_confidence"]
    raw_confidence_ood = pooled["max_softmax"]
    metrics = {
        "model": {
            "value": config.get("model", "image-tiny-cnn"),
            "unit": "",
            "direction": "neutral",
        },
        "id_samples": {
            "value": int(images.shape[0]),
            "unit": "samples",
            "direction": "neutral",
        },
        "ood_types": {
            "value": len(ood_types),
            "unit": "settings",
            "direction": "neutral",
        },
        "ood_samples_per_type": {
            "value": int(images.shape[0]),
            "unit": "samples",
            "direction": "neutral",
        },
        "pooled_energy_auroc": {
            "value": auroc_at("all", "energy"),
            "unit": "AUROC",
            "direction": "higher",
        },
        "pooled_max_softmax_auroc": {
            "value": auroc_at("all", "max_softmax"),
            "unit": "AUROC",
            "direction": "higher",
        },
        "pooled_max_logit_auroc": {
            "value": auroc_at("all", "max_logit"),
            "unit": "AUROC",
            "direction": "higher",
        },
        "uniform_energy_auroc": {
            "value": auroc_at("uniform", "energy"),
            "unit": "AUROC",
            "direction": "higher",
        },
        "inverted_energy_auroc": {
            "value": auroc_at("inverted", "energy"),
            "unit": "AUROC",
            "direction": "higher",
        },
        "checker_energy_auroc": {
            "value": auroc_at("checker", "energy"),
            "unit": "AUROC",
            "direction": "higher",
        },
        "noise_1p5_energy_auroc": {
            "value": auroc_at("noise_1p5", "energy"),
            "unit": "AUROC",
            "direction": "higher",
        },
        "uniform_confidence_auroc": {
            "value": auroc_at("uniform", "max_softmax"),
            "unit": "AUROC",
            "direction": "higher",
        },
        "checker_confidence_auroc": {
            "value": auroc_at("checker", "max_softmax"),
            "unit": "AUROC",
            "direction": "higher",
        },
        "pooled_energy_tpr_at_5pct_fpr": {
            "value": float(by_key[("all", "energy")]["tpr_at_5pct_fpr"]),
            "unit": "fraction",
            "direction": "higher",
        },
        "pooled_confidence_tpr_at_5pct_fpr": {
            "value": float(by_key[("all", "max_softmax")]["tpr_at_5pct_fpr"]),
            "unit": "fraction",
            "direction": "higher",
        },
        "id_mean_confidence": {
            "value": float(np.mean(raw_confidence_id)),
            "unit": "probability",
            "direction": "neutral",
        },
        "ood_mean_confidence": {
            "value": float(np.mean(-raw_confidence_ood)),
            "unit": "probability",
            "direction": "neutral",
        },
        "id_mean_energy": {
            "value": float(np.mean(id_scores["energy"])),
            "unit": "energy",
            "direction": "neutral",
        },
        "ood_mean_energy": {
            "value": float(np.mean(pooled["energy"])),
            "unit": "energy",
            "direction": "neutral",
        },
        "temperature": {
            "value": temperature,
            "unit": "scalar",
            "direction": "neutral",
        },
    }

    notes = [
        "The classifier is the committed image-tiny-cnn, trained on three synthetic patterns; OOD inputs were never seen in training.",
        "In-distribution evaluation uses 450 freshly generated images from seed 99, not the training split.",
        "Uniform noise is U(0, 1) per pixel; inverted is 1 − x; checker is an alternating 0/1 board; noise_1p5 adds N(0, 1.5) and clips to [0, 1].",
        "Max softmax and max logit are negated before AUROC so that higher means more out-of-distribution, matching the energy score.",
        "Energy is −logsumexp(logits) at temperature 1; lower energy is more in-distribution.",
        "The threshold for the 5% FPR column is the 95th percentile of in-distribution scores; the measured FPR on the supplied negatives is reported per row.",
        "The four OOD types are not equally difficult: noise-like inputs are far from the training manifold, while inverted or checker patterns can still produce confident logits.",
        "High confidence on OOD inputs is a failure of the confidence score, not evidence that the inputs are in-distribution.",
        "AUROC measures ranking, not calibration; a high AUROC does not set a usable threshold by itself.",
        "No real OOD dataset, no near-OOD examples and no production model were used; this is a desktop demonstration.",
        "This is a desktop experiment.",
    ]

    return RunOutput(
        metrics=metrics,
        measurements=rows + pooled_rows,
        artifacts=[figure],
        notes=notes,
        config={
            "ood_types": ood_types,
            "ood_seed": ood_seed,
            "noise_sigma": noise_sigma,
            "temperature": temperature,
            "n_per_class": per_class,
            "evaluation_seed": evaluation_seed,
        },
    )


if __name__ == "__main__":
    main(SPEC, run, __file__)
