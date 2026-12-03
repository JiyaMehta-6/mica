"""Structured hidden-unit pruning with real tensor-shape reduction.

An MLP is trained, its hidden units are ranked by the product of incoming and
outgoing weight norms, and the weakest units are physically removed. Unlike
unstructured pruning, the dense weight matrices become smaller, so parameter
count and MAC count both fall. The pruned model is evaluated before and after
short fine-tuning.
"""

from __future__ import annotations

import numpy as np

from mica.compression import hidden_unit_importance, prune_mlp_hidden_units
from mica.datasets import make_synthetic_images, train_test_split_arrays
from mica.experiment import ExperimentSpec, RunOutput, main
from mica.metrics import accuracy
from mica.nn import TinyMLP, train
from mica.plotting import plot_series

SPEC = ExperimentSpec(
    domain="04-model-compression",
    slug="structured-pruning",
    title="Structured hidden-unit pruning of a small MLP",
    description=(
        "Rank hidden units by weight importance, physically remove the weakest "
        "units, and measure accuracy, parameters and MACs before and after "
        "fine-tuning."
    ),
    kind="desktop",
    default_seed=2026,
)


def evaluate(model, x_test: np.ndarray, y_test: np.ndarray) -> float:
    return accuracy(model.predict(x_test), y_test)


def run(context):
    config = context.config
    seed = context.seed
    train_config = config.get("train", {})
    finetune = config.get("finetune", {})

    images, labels = make_synthetic_images(
        n_per_class=int(config.get("n_per_class", 80)), seed=seed
    )
    x_train, y_train, x_test, y_test = train_test_split_arrays(
        [images, labels],
        test_fraction=float(config.get("test_fraction", 0.25)),
        seed=seed,
    )

    hidden = int(train_config.get("hidden", 64))
    base_model = TinyMLP(hidden=hidden, seed=seed)
    base_history = train(
        base_model,
        x_train,
        y_train,
        epochs=int(train_config.get("epochs", 60)),
        batch_size=int(train_config.get("batch_size", 16)),
        learning_rate=float(train_config.get("learning_rate", 0.01)),
        seed=seed,
        x_val=x_test,
        y_val=y_test,
    )
    baseline = evaluate(base_model, x_test, y_test)
    importance = hidden_unit_importance(base_model)
    ranking = np.argsort(importance)[::-1]

    measurements: list[dict] = []
    units_axis: list[float] = []
    before_series: list[float] = []
    after_series: list[float] = []

    for fraction in config.get("keep_fractions", [1.0, 0.75, 0.5, 0.25]):
        keep_count = max(1, int(round(hidden * float(fraction))))
        keep = ranking[:keep_count]
        pruned = prune_mlp_hidden_units(base_model, keep)
        accuracy_before = evaluate(pruned, x_test, y_test)

        history = train(
            pruned,
            x_train,
            y_train,
            epochs=int(finetune.get("epochs", 20)),
            batch_size=int(finetune.get("batch_size", 16)),
            learning_rate=float(finetune.get("learning_rate", 0.005)),
            seed=seed,
        )
        accuracy_after = evaluate(pruned, x_test, y_test)

        record = {
            "technique": "structured-pruning",
            "keep_fraction": float(fraction),
            "hidden_units": int(keep_count),
            "parameters": pruned.parameter_count(),
            "parameter_reduction_vs_base": 1.0
            - pruned.parameter_count() / base_model.parameter_count(),
            "macs": pruned.macs()["total_macs"],
            "mac_reduction_vs_base": 1.0
            - pruned.macs()["total_macs"] / base_model.macs()["total_macs"],
            "weight_bytes_fp32": pruned.parameter_count() * 4,
            "accuracy_before_finetune": accuracy_before,
            "accuracy_after_finetune": accuracy_after,
            "delta_vs_baseline": accuracy_after - baseline,
            "finetune_final_loss": history["loss"][-1],
        }
        measurements.append(record)
        units_axis.append(float(keep_count))
        before_series.append(accuracy_before)
        after_series.append(accuracy_after)

    order = np.argsort(units_axis)
    figure = plot_series(
        [units_axis[index] for index in order],
        {
            "before fine-tuning": [before_series[index] for index in order],
            "after fine-tuning": [after_series[index] for index in order],
        },
        context.figure_path("accuracy-vs-hidden-units.png"),
        title="Structured pruning of MLP hidden units (desktop)",
        xlabel="hidden units retained",
        ylabel="test accuracy",
    )

    # Smallest model that retains 98% of baseline accuracy after fine-tuning.
    surviving = [
        row
        for row in measurements
        if row["accuracy_after_finetune"] >= 0.98 * baseline
    ]
    smallest = min(surviving, key=lambda row: row["parameters"]) if surviving else None

    metrics = {
        "baseline_accuracy": {
            "value": baseline,
            "unit": "ratio",
            "direction": "higher",
        },
        "baseline_parameters": {
            "value": base_model.parameter_count(),
            "unit": "count",
            "direction": "lower",
        },
        "baseline_macs": {
            "value": base_model.macs()["total_macs"],
            "unit": "MACs/inference",
            "direction": "lower",
        },
        "largest_reduction_within_2pct": {
            "value": (
                max((row["parameter_reduction_vs_base"] for row in surviving), default=0.0)
                if surviving
                else 0.0
            ),
            "unit": "ratio",
            "direction": "higher",
        },
    }
    for row in measurements:
        key = f"keep_{int(round(row['keep_fraction'] * 100))}pct"
        metrics[f"{key}_parameters"] = {
            "value": row["parameters"],
            "unit": "count",
            "direction": "lower",
        }
        metrics[f"{key}_accuracy"] = {
            "value": row["accuracy_after_finetune"],
            "unit": "ratio",
            "direction": "higher",
        }

    notes = [
        "Structured pruning removes entire hidden units, so both weight matrices shrink and MACs fall.",
        "Unit importance is the product of the L2 norm of a unit's incoming weights and the L2 norm of its outgoing column.",
        "Fine-tuning is short and unmasked because removed units no longer exist in the smaller model.",
        "Parameter and MAC counts are exact for the resulting shapes; weight bytes assume FP32, not a deployment format.",
        "The synthetic task is saturated, so the interesting result is the shape/reduction trade-off, not the absolute accuracy.",
        f"Baseline training loss: {base_history['loss'][-1]:.6f}.",
    ]

    return RunOutput(
        metrics=metrics,
        measurements=measurements,
        artifacts=[figure],
        notes=notes,
        config={
            "hidden": hidden,
            "keep_fractions": config.get("keep_fractions"),
            "finetune": finetune,
            "smallest_model_within_2pct": smallest,
        },
    )


if __name__ == "__main__":
    main(SPEC, run, __file__)
