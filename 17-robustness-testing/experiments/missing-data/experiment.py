"""Accuracy under missing pixels, missing rows and missing blocks.

Real inputs go missing: a dead pixel, a failed row in a frame buffer, a
blocked region in front of the sensor. The experiment removes increasing
fractions of the input in three patterns and fills the gap two ways:

* **zero fill** — leave the masked entries at 0, the cheapest option;
* **mean fill** — replace them with the observed mean of that sample, which
  preserves the DC level at the cost of a per-sample reduction.

The same held-out synthetic images are used for every pattern and fraction, so
differences come from the corruption and fill, not from the data.

This is a `desktop` experiment. It models missing input values, not a physical
sensor fault.
"""

from __future__ import annotations

import numpy as np

from mica.datasets import make_synthetic_images
from mica.experiment import ExperimentSpec, RunOutput, main
from mica.metrics import accuracy
from mica.plotting import plot_series
from mica.reference_models import load_reference_model
from mica.robustness import fill_masked, mask_arrays, max_softmax, softmax

SPEC = ExperimentSpec(
    domain="17-robustness-testing",
    slug="missing-data",
    title="Accuracy under missing pixels, rows and blocks",
    description=(
        "Remove increasing fractions of 8x8 inputs as random pixels, whole "
        "rows or a square block; compare zero fill with observed-mean fill."
    ),
    kind="desktop",
    default_seed=2026,
)


def run(context):
    config = context.config
    per_class = int(config.get("n_per_class", 150))
    data_noise = float(config.get("data_noise", 0.15))
    evaluation_seed = int(config.get("evaluation_seed", 99))
    fractions = [float(value) for value in config.get("fractions", [0.0])]
    modes = [str(value) for value in config.get("modes", ["pixels"])]
    fills = [str(value) for value in config.get("fills", ["zero"])]
    if any(not 0.0 <= fraction <= 1.0 for fraction in fractions):
        raise ValueError("fractions must lie in [0, 1]")
    if any(mode not in ("pixels", "rows", "block") for mode in modes):
        raise ValueError("modes must be pixels, rows or block")
    if any(fill not in ("zero", "mean") for fill in fills):
        raise ValueError("fills must be zero or mean")

    model, _ = load_reference_model(config.get("model", "image-tiny-cnn"))
    images, labels = make_synthetic_images(
        per_class, noise=data_noise, seed=evaluation_seed
    )
    images = images[:, None, :, :]

    clean_predictions = np.argmax(model.forward(images, cache=False), axis=1)
    clean_accuracy = accuracy(clean_predictions, labels)

    rows = []
    for mode_index, mode in enumerate(modes):
        for fill_index, fill in enumerate(fills):
            for fraction_index, fraction in enumerate(fractions):
                rng = np.random.default_rng(
                    context.seed
                    + mode_index * 100_000
                    + fill_index * 10_000
                    + fraction_index
                )
                masks = mask_arrays(images.shape, fraction, rng, mode=mode)
                corrupted = fill_masked(images, masks, fill=fill)
                logits = model.forward(corrupted, cache=False)
                probabilities = softmax(logits)
                predictions = np.argmax(logits, axis=1)
                rows.append(
                    {
                        "kind": "missing",
                        "mode": mode,
                        "fill": fill,
                        "requested_fraction": fraction,
                        "actual_fraction": float(np.mean(masks)),
                        "accuracy": accuracy(predictions, labels),
                        "mean_confidence": float(np.mean(max_softmax(logits))),
                        "mean_true_probability": float(
                            np.mean(
                                probabilities[np.arange(len(labels)), labels]
                            )
                        ),
                        "agreement_with_clean": float(
                            np.mean(predictions == clean_predictions)
                        ),
                    }
                )

    by_key = {
        (row["mode"], row["fill"], row["requested_fraction"]): row for row in rows
    }

    def value(mode: str, fill: str, fraction: float, key: str = "accuracy") -> float:
        entry = by_key.get((mode, fill, fraction))
        return float(entry[key]) if entry is not None else -1.0

    def max_fraction_above(
        mode: str, fill: str, threshold: float = 0.9
    ) -> float:
        best = -1.0
        for row in rows:
            if (
                row["mode"] == mode
                and row["fill"] == fill
                and row["accuracy"] >= threshold
            ):
                best = max(best, row["requested_fraction"])
        return best

    figure = plot_series(
        fractions,
        {
            f"{mode} / {fill}": [
                value(mode, fill, fraction) for fraction in fractions
            ]
            for mode in modes
            for fill in fills
        },
        context.figure_path("accuracy-vs-missing-fraction.png"),
        title="Accuracy versus missing-input fraction",
        xlabel="requested missing fraction",
        ylabel="accuracy",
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
        "configurations": {
            "value": len(rows),
            "unit": "settings",
            "direction": "neutral",
        },
        "clean_accuracy": {
            "value": clean_accuracy,
            "unit": "fraction",
            "direction": "higher",
        },
        "pixels_zero_10": {
            "value": value("pixels", "zero", 0.1),
            "unit": "fraction",
            "direction": "higher",
        },
        "pixels_mean_10": {
            "value": value("pixels", "mean", 0.1),
            "unit": "fraction",
            "direction": "higher",
        },
        "pixels_zero_50": {
            "value": value("pixels", "zero", 0.5),
            "unit": "fraction",
            "direction": "higher",
        },
        "pixels_mean_50": {
            "value": value("pixels", "mean", 0.5),
            "unit": "fraction",
            "direction": "higher",
        },
        "rows_zero_50": {
            "value": value("rows", "zero", 0.5),
            "unit": "fraction",
            "direction": "higher",
        },
        "rows_mean_50": {
            "value": value("rows", "mean", 0.5),
            "unit": "fraction",
            "direction": "higher",
        },
        "block_zero_10": {
            "value": value("block", "zero", 0.1),
            "unit": "fraction",
            "direction": "higher",
        },
        "block_mean_10": {
            "value": value("block", "mean", 0.1),
            "unit": "fraction",
            "direction": "higher",
        },
        "mean_fill_gain_pixels_50": {
            "value": value("pixels", "mean", 0.5)
            - value("pixels", "zero", 0.5),
            "unit": "fraction",
            "direction": "higher",
        },
        "mean_fill_gain_rows_50": {
            "value": value("rows", "mean", 0.5) - value("rows", "zero", 0.5),
            "unit": "fraction",
            "direction": "higher",
        },
        "mean_fill_gain_block_10": {
            "value": value("block", "mean", 0.1) - value("block", "zero", 0.1),
            "unit": "fraction",
            "direction": "higher",
        },
        "pixels_mean_max_fraction_above_90": {
            "value": max_fraction_above("pixels", "mean"),
            "unit": "fraction",
            "direction": "higher",
        },
        "rows_mean_max_fraction_above_90": {
            "value": max_fraction_above("rows", "mean"),
            "unit": "fraction",
            "direction": "higher",
        },
        "block_mean_max_fraction_above_90": {
            "value": max_fraction_above("block", "mean"),
            "unit": "fraction",
            "direction": "higher",
        },
    }

    notes = [
        "The model is the committed image-tiny-cnn evaluated on 450 freshly generated synthetic images from seed 99.",
        "Masks are generated deterministically from the base seed, mode, fill and fraction index; the same images are reused across configurations.",
        "Pixels removes individual elements independently; rows removes whole spatial rows; block removes a square of side round(sqrt(fraction) * 8).",
        "The requested fraction is not exact for rows and blocks because whole rows or an integer square are removed; actual_fraction is reported per row.",
        "Zero fill leaves the missing entries at 0; mean fill replaces them with the mean of the observed elements of the same sample.",
        "Mean filling is per sample, not a running statistic, so it cannot be used before the whole input arrives.",
        "A fully masked sample would be filled with zero under mean fill; this does not occur for fractions below 1.0 except at 1.0, which is not tested.",
        "The 8x8 image is small; a 2x2 or 3x3 block is a large part of the field of view, so block corruption is harsher than the same pixel fraction.",
        "This models missing values, not a physical dead pixel, stuck bus or broken sensor. No hardware was used.",
        "This is a desktop experiment.",
    ]

    return RunOutput(
        metrics=metrics,
        measurements=rows,
        artifacts=[figure],
        notes=notes,
        config={
            "fractions": fractions,
            "modes": modes,
            "fills": fills,
            "n_per_class": per_class,
            "data_noise": data_noise,
            "evaluation_seed": evaluation_seed,
        },
    )


if __name__ == "__main__":
    main(SPEC, run, __file__)
