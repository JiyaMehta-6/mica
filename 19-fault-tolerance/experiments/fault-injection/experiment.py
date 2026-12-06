"""Fault injection into inputs, activations and model parameters.

The reference CNN is run on a held-out synthetic set, then faults are injected
one at a time:

* **input NaN** — one pixel set to NaN per image;
* **input stuck** — one pixel set to 0 or 1 per image;
* **input bit flip** — one random float32 bit in one pixel per image;
* **activation bit flip** — one random float32 bit per image in one randomly
  chosen layer's output;
* **parameter bit flip** — one random float32 bit in one randomly chosen weight
  or bias, with and without a CRC-32 integrity check.

A fault is *detected* if the input or output contains a non-finite value or, for
parameters, if the stored checksum no longer matches. A *silent corruption* is a
prediction change that those checks do not catch.

This is a `desktop` experiment. The injections are software bit flips, not
radiation, voltage glitches or memory-cell failures on real hardware.
"""

from __future__ import annotations

import numpy as np

from mica.datasets import make_synthetic_images
from mica.experiment import ExperimentSpec, RunOutput, main
from mica.faults import (
    flip_random_bit_per_sample,
    flip_random_parameter,
    forward_with_activation_fault,
    model_checksum,
    set_random_pixel_per_sample,
)
from mica.metrics import accuracy
from mica.plotting import plot_grouped_bars
from mica.reference_models import load_reference_model

SPEC = ExperimentSpec(
    domain="19-fault-tolerance",
    slug="fault-injection",
    title="Silent corruption under input, activation and parameter faults",
    description=(
        "Inject NaN, stuck pixels, float32 bit flips and parameter bit flips "
        "into the reference CNN; compare prediction changes with what simple "
        "non-finite and checksum checks detect."
    ),
    kind="desktop",
    default_seed=2026,
)

FAULT_TYPES = [
    "input_nan",
    "input_stuck",
    "input_bit_flip",
    "activation_bit_flip",
    "parameter_bit_flip_unchecked",
    "parameter_bit_flip_checked",
]


def evaluate_fault(
    logits: np.ndarray,
    clean_predictions: np.ndarray,
    *,
    input_non_finite: bool,
    checksum_detected: bool,
) -> dict:
    output_finite = bool(np.all(np.isfinite(logits)))
    detected = bool(input_non_finite or not output_finite or checksum_detected)
    predictions = np.argmax(logits, axis=1)
    changed = predictions != clean_predictions
    return {
        "non_finite": bool(input_non_finite or not output_finite),
        "detected": detected,
        "prediction_changed_rate": float(np.mean(changed)),
        "silent_corruption_rate": float(np.mean(changed & ~detected)),
    }


def run(context):
    config = context.config
    per_class = int(config.get("n_per_class", 60))
    data_noise = float(config.get("data_noise", 0.15))
    evaluation_seed = int(config.get("evaluation_seed", 99))
    trials = int(config.get("trials", 80))
    requested = [str(value) for value in config.get("fault_types", FAULT_TYPES)]
    if trials < 1:
        raise ValueError("trials must be >= 1")
    unknown = sorted(set(requested) - set(FAULT_TYPES))
    if unknown:
        raise ValueError(f"unknown fault types: {unknown}")

    model, _ = load_reference_model(config.get("model", "image-tiny-cnn"))
    images, labels = make_synthetic_images(
        per_class, noise=data_noise, seed=evaluation_seed
    )
    images = images[:, None, :, :]

    clean_logits = model.forward(images, cache=False)
    clean_predictions = np.argmax(clean_logits, axis=1)
    clean_accuracy = accuracy(clean_predictions, labels)
    clean_checksum = model_checksum(model)

    records: dict[str, list[dict]] = {name: [] for name in requested}

    for trial in range(trials):
        base_seed = context.seed + trial * 1000

        if "input_nan" in records:
            rng = np.random.default_rng(base_seed + 1)
            faulty, _ = set_random_pixel_per_sample(images, rng, np.nan)
            logits = model.forward(faulty, cache=False)
            records["input_nan"].append(
                evaluate_fault(
                    logits,
                    clean_predictions,
                    input_non_finite=not bool(np.all(np.isfinite(faulty))),
                    checksum_detected=False,
                )
            )

        if "input_stuck" in records:
            rng = np.random.default_rng(base_seed + 2)
            stuck_value = 0.0 if rng.random() < 0.5 else 1.0
            faulty, _ = set_random_pixel_per_sample(images, rng, stuck_value)
            logits = model.forward(faulty, cache=False)
            records["input_stuck"].append(
                evaluate_fault(
                    logits,
                    clean_predictions,
                    input_non_finite=False,
                    checksum_detected=False,
                )
            )

        if "input_bit_flip" in records:
            rng = np.random.default_rng(base_seed + 3)
            faulty, _ = flip_random_bit_per_sample(images, rng)
            logits = model.forward(faulty, cache=False)
            records["input_bit_flip"].append(
                evaluate_fault(
                    logits,
                    clean_predictions,
                    input_non_finite=not bool(np.all(np.isfinite(faulty))),
                    checksum_detected=False,
                )
            )

        if "activation_bit_flip" in records:
            rng = np.random.default_rng(base_seed + 4)
            logits, _ = forward_with_activation_fault(model, images, rng)
            records["activation_bit_flip"].append(
                evaluate_fault(
                    logits,
                    clean_predictions,
                    input_non_finite=False,
                    checksum_detected=False,
                )
            )

        needs_parameter = (
            "parameter_bit_flip_unchecked" in records
            or "parameter_bit_flip_checked" in records
        )
        if needs_parameter:
            rng = np.random.default_rng(base_seed + 5)
            faulty_model, _ = flip_random_parameter(model, rng)
            logits = faulty_model.forward(images, cache=False)
            checksum_bad = model_checksum(faulty_model) != clean_checksum
            if "parameter_bit_flip_unchecked" in records:
                records["parameter_bit_flip_unchecked"].append(
                    evaluate_fault(
                        logits,
                        clean_predictions,
                        input_non_finite=False,
                        checksum_detected=False,
                    )
                )
            if "parameter_bit_flip_checked" in records:
                records["parameter_bit_flip_checked"].append(
                    evaluate_fault(
                        logits,
                        clean_predictions,
                        input_non_finite=False,
                        checksum_detected=checksum_bad,
                    )
                )

    rows = []
    for fault_type in requested:
        samples = records[fault_type]
        rows.append(
            {
                "kind": "fault",
                "fault_type": fault_type,
                "trials": len(samples),
                "samples_per_trial": int(len(images)),
                "prediction_changed_rate": float(
                    np.mean([s["prediction_changed_rate"] for s in samples])
                ),
                "non_finite_rate": float(
                    np.mean([s["non_finite"] for s in samples])
                ),
                "detected_rate": float(np.mean([s["detected"] for s in samples])),
                "silent_corruption_rate": float(
                    np.mean([s["silent_corruption_rate"] for s in samples])
                ),
            }
        )

    by_type = {row["fault_type"]: row for row in rows}

    def value(fault_type: str, key: str) -> float:
        return float(by_type[fault_type][key]) if fault_type in by_type else -1.0

    labels = requested
    figure = plot_grouped_bars(
        labels,
        {
            "prediction changed": [
                value(label, "prediction_changed_rate") for label in labels
            ],
            "detected": [value(label, "detected_rate") for label in labels],
            "silent corruption": [
                value(label, "silent_corruption_rate") for label in labels
            ],
        },
        context.figure_path("fault-outcomes.png"),
        title="Fault outcomes by injection type",
        ylabel="rate over trials and samples",
    )

    metrics = {
        "model": {
            "value": config.get("model", "image-tiny-cnn"),
            "unit": "",
            "direction": "neutral",
        },
        "samples": {
            "value": int(len(images)),
            "unit": "samples",
            "direction": "neutral",
        },
        "trials": {
            "value": trials,
            "unit": "trials",
            "direction": "neutral",
        },
        "fault_types": {
            "value": len(requested),
            "unit": "settings",
            "direction": "neutral",
        },
        "clean_accuracy": {
            "value": clean_accuracy,
            "unit": "fraction",
            "direction": "higher",
        },
    }
    for fault_type in requested:
        prefix = fault_type
        metrics[f"{prefix}_prediction_changed_rate"] = {
            "value": value(fault_type, "prediction_changed_rate"),
            "unit": "fraction",
            "direction": "lower",
        }
        metrics[f"{prefix}_detected_rate"] = {
            "value": value(fault_type, "detected_rate"),
            "unit": "fraction",
            "direction": "higher",
        }
        metrics[f"{prefix}_silent_rate"] = {
            "value": value(fault_type, "silent_corruption_rate"),
            "unit": "fraction",
            "direction": "lower",
        }

    if (
        "parameter_bit_flip_unchecked" in by_type
        and "parameter_bit_flip_checked" in by_type
    ):
        metrics["checksum_silent_reduction"] = {
            "value": value("parameter_bit_flip_unchecked", "silent_corruption_rate")
            - value("parameter_bit_flip_checked", "silent_corruption_rate"),
            "unit": "fraction",
            "direction": "higher",
        }

    notes = [
        "The model is the committed image-tiny-cnn evaluated on 180 freshly generated synthetic images from seed 99.",
        "Each fault is injected once per trial: one random element per sample for input faults, one random bit per sample in one randomly chosen layer for activation faults, and one random parameter bit for model faults.",
        "Input NaN is always detected by the non-finite check; stuck pixels are finite and within [0, 1], so they pass every check used here.",
        "A float32 bit flip can hit a sign, exponent or mantissa bit; mantissa flips are often harmless, exponent flips can create NaN or Inf, and sign flips can change a pixel drastically.",
        "The parameter checksum is a CRC-32 over all float32 parameters. With the check enabled any changed parameter is detected; without it only non-finite outputs are caught.",
        "The checked and unchecked parameter rows use the same injected faults per trial, so the difference is the checksum alone.",
        "Detection is batch-level: a single non-finite input or output marks the whole trial detected. Silent corruption is counted per sample and averaged over trials.",
        "A prediction change is not always a wrong prediction; some faults change the argmax between two wrong or between two correct classes. The clean accuracy is 100% on this easy task, so any change is an error here.",
        "No radiation, voltage glitch, memory-cell stuck-at fault, bus error or permanent fault is modelled.",
        "This is a desktop software experiment.",
    ]

    return RunOutput(
        metrics=metrics,
        measurements=rows,
        artifacts=[figure],
        notes=notes,
        config={
            "fault_types": requested,
            "trials": trials,
            "n_per_class": per_class,
            "evaluation_seed": evaluation_seed,
        },
    )


if __name__ == "__main__":
    main(SPEC, run, __file__)
