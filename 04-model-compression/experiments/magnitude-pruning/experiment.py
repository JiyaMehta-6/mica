"""Sweep unstructured magnitude pruning with and without masked fine-tuning.

The reference CNN is trained once, then pruned at a range of sparsities with a
global threshold and with a per-layer threshold. Each pruned model is evaluated
immediately and again after short masked fine-tuning, so the effect of
recovering accuracy without regrowing removed weights is visible.

Sparsity is not the same as realised size: the storage estimate contrasts a
dense int8 tensor with a value-plus-32-bit-index sparse format.
"""

from __future__ import annotations

import numpy as np

from mica.compression import (
    model_sparsity,
    prune_weights_,
    sparse_storage_estimate,
)
from mica.datasets import make_synthetic_images, train_test_split_arrays
from mica.experiment import ExperimentSpec, RunOutput, main
from mica.metrics import accuracy
from mica.nn import train
from mica.plotting import plot_series
from mica.reference_models import load_reference_model

SPEC = ExperimentSpec(
    domain="04-model-compression",
    slug="magnitude-pruning",
    title="Unstructured magnitude pruning with masked fine-tuning",
    description=(
        "Sweep global and per-layer magnitude pruning of the reference CNN, "
        "report zero-shot and fine-tuned accuracy, and compare sparsity with "
        "realised sparse storage."
    ),
    kind="desktop",
    default_seed=2026,
)


def evaluate(model, x_test: np.ndarray, y_test: np.ndarray) -> float:
    return accuracy(model.predict(x_test), y_test)


def run(context):
    config = context.config
    seed = context.seed
    model, metadata = load_reference_model("image-tiny-cnn")

    images, labels = make_synthetic_images(
        n_per_class=int(config.get("n_per_class", 80)), seed=seed
    )
    images = images[:, None, :, :]
    x_train, y_train, x_test, y_test = train_test_split_arrays(
        [images, labels],
        test_fraction=float(config.get("test_fraction", 0.25)),
        seed=seed,
    )

    baseline = evaluate(model, x_test, y_test)
    finetune = config.get("finetune", {})
    measurements: list[dict] = []
    series: dict[str, dict[str, dict[float, float]]] = {
        "global": {"zero_shot": {}, "fine_tuned": {}},
        "layer": {"zero_shot": {}, "fine_tuned": {}},
    }
    sparsities = [float(value) for value in config.get("sparsities", [0.0, 0.5, 0.9, 0.95])]

    for scope in config.get("scopes", ["global", "layer"]):
        for target in sparsities:
            candidate = model.copy()
            result = prune_weights_(candidate, target, scope=scope)
            sparsity = model_sparsity(candidate)["overall"]
            zero_shot = evaluate(candidate, x_test, y_test)

            history = train(
                candidate,
                x_train,
                y_train,
                epochs=int(finetune.get("epochs", 10)),
                batch_size=int(finetune.get("batch_size", 16)),
                learning_rate=float(finetune.get("learning_rate", 0.005)),
                seed=seed,
                masks=result.masks,
            )
            fine_tuned = evaluate(candidate, x_test, y_test)
            storage = sparse_storage_estimate(candidate, weight_bits=8, index_bits=32)

            measurements.append(
                {
                    "technique": "unstructured-pruning",
                    "scope": scope,
                    "target_sparsity": target,
                    "achieved_sparsity": sparsity,
                    "threshold": result.threshold if np.isfinite(result.threshold) else None,
                    "accuracy_zero_shot": zero_shot,
                    "accuracy_fine_tuned": fine_tuned,
                    "delta_vs_baseline": fine_tuned - baseline,
                    "finetune_final_loss": history["loss"][-1],
                    "dense_int8_bytes": storage["dense_bytes"],
                    "sparse_int8_index32_bytes": storage["sparse_bytes"],
                    "sparse_compression_ratio": storage["compression_ratio"],
                }
            )
            series[scope]["zero_shot"][target] = zero_shot
            series[scope]["fine_tuned"][target] = fine_tuned

    # The largest sparsity that still retains at least 98% of baseline accuracy
    # after fine-tuning, per scope.
    def largest_surviving(scope: str) -> float:
        rows = [
            row
            for row in measurements
            if row["scope"] == scope
            and row["accuracy_fine_tuned"] >= 0.98 * baseline
        ]
        return max((row["achieved_sparsity"] for row in rows), default=0.0)

    metrics = {
        "baseline_accuracy": {
            "value": baseline,
            "unit": "ratio",
            "direction": "higher",
        },
        "global_max_surviving_sparsity": {
            "value": largest_surviving("global"),
            "unit": "fraction",
            "direction": "higher",
        },
        "layer_max_surviving_sparsity": {
            "value": largest_surviving("layer"),
            "unit": "fraction",
            "direction": "higher",
        },
    }
    for scope in ("global", "layer"):
        for target in config.get("sparsities", []):
            row = next(
                item
                for item in measurements
                if item["scope"] == scope and item["target_sparsity"] == float(target)
            )
            key = f"{scope}_{int(round(float(target) * 100))}pct"
            metrics[f"{key}_zero_shot_accuracy"] = {
                "value": row["accuracy_zero_shot"],
                "unit": "ratio",
                "direction": "higher",
            }
            metrics[f"{key}_fine_tuned_accuracy"] = {
                "value": row["accuracy_fine_tuned"],
                "unit": "ratio",
                "direction": "higher",
            }

    figure = plot_series(
        [value * 100.0 for value in sparsities],
        {
            "global, zero-shot": [series["global"]["zero_shot"][value] for value in sparsities],
            "global, fine-tuned": [series["global"]["fine_tuned"][value] for value in sparsities],
            "per-layer, zero-shot": [series["layer"]["zero_shot"][value] for value in sparsities],
            "per-layer, fine-tuned": [series["layer"]["fine_tuned"][value] for value in sparsities],
        },
        context.figure_path("accuracy-vs-sparsity.png"),
        title="Accuracy after magnitude pruning (desktop)",
        xlabel="target weight sparsity (%)",
        ylabel="test accuracy",
    )

    zero_point = next(
        row
        for row in measurements
        if row["scope"] == "global" and row["target_sparsity"] == 0.0
    )

    notes = [
        "Unstructured pruning zeros individual weights; it does not change tensor shapes or dense MAC counts.",
        "Fine-tuning uses Adam with the pruning mask re-applied after every optimiser step, so removed weights cannot regrow.",
        "Reported storage is an estimate: a sparse format storing an 8-bit value plus a 32-bit index per nonzero. It ignores block/index compression and kernel overhead.",
        "Random or magnitude sparsity does not by itself accelerate a dense kernel; a sparse kernel or hardware zero-skip is required.",
        "The task is the saturated synthetic 8x8 classification problem; accuracy is not a general vision claim.",
        f"Reference model SHA-256: {metadata['sha256'][:16]}...",
    ]
    if zero_point["sparse_compression_ratio"] > 1.0:
        raise AssertionError("sparse format should not beat dense at zero sparsity")

    return RunOutput(
        metrics=metrics,
        measurements=measurements,
        artifacts=[figure],
        notes=notes,
        config={
            "baseline_accuracy": baseline,
            "sparsities": config.get("sparsities"),
            "scopes": config.get("scopes"),
            "finetune": finetune,
            "reference_model_sha256": metadata["sha256"],
        },
    )


if __name__ == "__main__":
    main(SPEC, run, __file__)
