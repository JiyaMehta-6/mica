"""Compare early and late fusion at an equal parameter budget.

Two sensors observe the same 3-D latent class vector with independent Gaussian
noise. Sensor A is more accurate than sensor B.

- Early fusion: concatenate both 3-D views (6 inputs) and train one MLP
  6 -> 12 -> 4.
- Late fusion: train one MLP per sensor (3 -> 8 -> 4) and average their class
  probabilities.

Both models have exactly 136 parameters, so the comparison is not confounded by
capacity. The test set is disjoint. A second evaluation replaces sensor B with
noise to show what happens when one modality becomes unreliable.

This is a controlled tabular fusion problem, not a multimodal image/audio model.
"""

from __future__ import annotations

import numpy as np

from mica.experiment import ExperimentSpec, RunOutput, main
from mica.fusion import synthetic_multisensor_dataset
from mica.nn.layers import Dense, ReLU
from mica.nn.model import Sequential
from mica.nn.training import train
from mica.plotting import plot_bars

SPEC = ExperimentSpec(
    domain="11-sensor-fusion",
    slug="early-vs-late-fusion",
    title="Early versus late fusion at equal parameter budget",
    description=(
        "Train a concatenated 6-input MLP and two 3-input MLPs on two noisy "
        "sensor views, compare accuracy and parameter count, and stress one "
        "sensor with noise."
    ),
    kind="desktop",
    default_seed=2026,
)


def _mlp(in_features: int, hidden: int, classes: int, seed: int) -> Sequential:
    rng = np.random.default_rng(seed)
    return Sequential(
        [
            Dense(in_features, hidden, rng=rng, name="hidden"),
            ReLU(),
            Dense(hidden, classes, rng=rng, name="classifier"),
        ],
        input_shape=(in_features,),
    )


def _accuracy(model: Sequential, x: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean(np.argmax(model.forward(x, cache=False), axis=1) == y))


def run(context):
    config = context.config
    n_train = int(config.get("n_train_per_class", 600))
    n_val = int(config.get("n_val_per_class", 150))
    n_test = int(config.get("n_test_per_class", 250))
    n_classes = int(config.get("n_classes", 4))
    features = int(config.get("features", 3))
    noise_a = float(config.get("noise_a", 0.6))
    noise_b = float(config.get("noise_b", 1.0))
    separation = float(config.get("separation", 2.5))
    mean_seed = int(config.get("mean_seed", 1234))
    early_hidden = int(config.get("early_hidden", 12))
    late_hidden = int(config.get("late_hidden", 8))
    epochs = int(config.get("epochs", 60))
    batch_size = int(config.get("batch_size", 32))
    learning_rate = float(config.get("learning_rate", 0.01))
    corruption_seed = int(config.get("corruption_seed", 999))

    train_data = synthetic_multisensor_dataset(
        n_train,
        n_classes=n_classes,
        features=features,
        noise_a=noise_a,
        noise_b=noise_b,
        separation=separation,
        seed=context.seed,
        mean_seed=mean_seed,
    )
    val_data = synthetic_multisensor_dataset(
        n_val,
        n_classes=n_classes,
        features=features,
        noise_a=noise_a,
        noise_b=noise_b,
        separation=separation,
        seed=context.seed + 1,
        mean_seed=mean_seed,
    )
    test_data = synthetic_multisensor_dataset(
        n_test,
        n_classes=n_classes,
        features=features,
        noise_a=noise_a,
        noise_b=noise_b,
        separation=separation,
        seed=context.seed + 2,
        mean_seed=mean_seed,
    )

    x_early_train = np.concatenate(
        [train_data["sensor_a"], train_data["sensor_b"]], axis=1
    )
    x_early_val = np.concatenate(
        [val_data["sensor_a"], val_data["sensor_b"]], axis=1
    )
    x_early_test = np.concatenate(
        [test_data["sensor_a"], test_data["sensor_b"]], axis=1
    )
    y_train = train_data["labels"]
    y_val = val_data["labels"]
    y_test = test_data["labels"]

    early = _mlp(2 * features, early_hidden, n_classes, context.seed + 10)
    early_history = train(
        early,
        x_early_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        seed=context.seed + 11,
        x_val=x_early_val,
        y_val=y_val,
    )
    model_a = _mlp(features, late_hidden, n_classes, context.seed + 20)
    model_b = _mlp(features, late_hidden, n_classes, context.seed + 21)
    history_a = train(
        model_a,
        train_data["sensor_a"],
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        seed=context.seed + 22,
        x_val=val_data["sensor_a"],
        y_val=y_val,
    )
    history_b = train(
        model_b,
        train_data["sensor_b"],
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        seed=context.seed + 23,
        x_val=val_data["sensor_b"],
        y_val=y_val,
    )

    early_test_accuracy = _accuracy(early, x_early_test, y_test)
    probs_a = model_a.predict_proba(test_data["sensor_a"])
    probs_b = model_b.predict_proba(test_data["sensor_b"])
    late_probs = 0.5 * (probs_a + probs_b)
    late_accuracy = float(np.mean(np.argmax(late_probs, axis=1) == y_test))
    accuracy_a = float(np.mean(np.argmax(probs_a, axis=1) == y_test))
    accuracy_b = float(np.mean(np.argmax(probs_b, axis=1) == y_test))

    # Replace sensor B with noise of the same marginal scale.
    rng = np.random.default_rng(corruption_seed)
    corrupted_b = rng.normal(
        0.0, noise_b, size=test_data["sensor_b"].shape
    ).astype(np.float32)
    early_corrupted = _accuracy(
        early,
        np.concatenate([test_data["sensor_a"], corrupted_b], axis=1),
        y_test,
    )
    corrupted_probs_b = model_b.predict_proba(corrupted_b)
    late_corrupted_probs = 0.5 * (probs_a + corrupted_probs_b)
    late_corrupted = float(
        np.mean(np.argmax(late_corrupted_probs, axis=1) == y_test)
    )

    early_params = early.parameter_count()
    late_params = model_a.parameter_count() + model_b.parameter_count()
    rows = [
        {
            "kind": "model",
            "model": "early_fusion",
            "params": early_params,
            "test_accuracy": early_test_accuracy,
            "corrupted_b_accuracy": early_corrupted,
            "train_accuracy": early_history["train_accuracy"][-1],
            "val_accuracy": early_history["val_accuracy"][-1],
        },
        {
            "kind": "model",
            "model": "late_fusion",
            "params": late_params,
            "test_accuracy": late_accuracy,
            "corrupted_b_accuracy": late_corrupted,
            "train_accuracy": None,
            "val_accuracy": None,
        },
        {
            "kind": "model",
            "model": "sensor_a_only",
            "params": model_a.parameter_count(),
            "test_accuracy": accuracy_a,
            "corrupted_b_accuracy": accuracy_a,
            "train_accuracy": history_a["train_accuracy"][-1],
            "val_accuracy": history_a["val_accuracy"][-1],
        },
        {
            "kind": "model",
            "model": "sensor_b_only",
            "params": model_b.parameter_count(),
            "test_accuracy": accuracy_b,
            "corrupted_b_accuracy": None,
            "train_accuracy": history_b["train_accuracy"][-1],
            "val_accuracy": history_b["val_accuracy"][-1],
        },
    ]

    figure = plot_bars(
        ["early", "late", "sensor A", "sensor B"],
        [early_test_accuracy, late_accuracy, accuracy_a, accuracy_b],
        context.figure_path("test-accuracy.png"),
        title="Fusion accuracy at equal total parameter count",
        ylabel="accuracy",
    )
    corruption_figure = plot_bars(
        ["early", "late", "sensor A"],
        [early_corrupted, late_corrupted, accuracy_a],
        context.figure_path("corrupted-sensor.png"),
        title="Accuracy with sensor B replaced by noise",
        ylabel="accuracy",
    )

    metrics = {
        "train_samples": {
            "value": int(len(y_train)),
            "unit": "samples",
            "direction": "neutral",
        },
        "test_samples": {
            "value": int(len(y_test)),
            "unit": "samples",
            "direction": "neutral",
        },
        "early_params": {
            "value": early_params,
            "unit": "parameters",
            "direction": "neutral",
        },
        "late_params": {
            "value": late_params,
            "unit": "parameters",
            "direction": "neutral",
        },
        "early_accuracy": {
            "value": early_test_accuracy,
            "unit": "fraction",
            "direction": "higher",
        },
        "late_accuracy": {
            "value": late_accuracy,
            "unit": "fraction",
            "direction": "higher",
        },
        "sensor_a_accuracy": {
            "value": accuracy_a,
            "unit": "fraction",
            "direction": "higher",
        },
        "sensor_b_accuracy": {
            "value": accuracy_b,
            "unit": "fraction",
            "direction": "higher",
        },
        "fusion_gain_over_best_sensor": {
            "value": max(early_test_accuracy, late_accuracy)
            - max(accuracy_a, accuracy_b),
            "unit": "fraction",
            "direction": "higher",
        },
        "early_corrupted_accuracy": {
            "value": early_corrupted,
            "unit": "fraction",
            "direction": "higher",
        },
        "late_corrupted_accuracy": {
            "value": late_corrupted,
            "unit": "fraction",
            "direction": "higher",
        },
        "late_retained_fraction_under_corruption": {
            "value": late_corrupted / max(late_accuracy, 1e-12),
            "unit": "fraction",
            "direction": "higher",
        },
        "early_retained_fraction_under_corruption": {
            "value": early_corrupted / max(early_test_accuracy, 1e-12),
            "unit": "fraction",
            "direction": "higher",
        },
    }

    notes = [
        "Both sensors observe the same 3-D class centre with independent Gaussian noise; sensor A has 0.6 noise and sensor B 1.0.",
        "Early fusion is a 6 -> 12 -> 4 MLP (136 parameters); late fusion is two 3 -> 8 -> 4 MLPs (68 each, 136 total).",
        "Late fusion averages the two per-sensor softmax probabilities, not their logits.",
        "The test split uses a different seed and class-centre layout is fixed by mean_seed so all splits share the same classes.",
        "The corruption test replaces sensor B with Gaussian noise of the same scale; no retraining or sensor-dropout training is performed.",
        "This is a pseudo-multimodal tabular problem, not image/audio fusion, and the 3-D features are synthetic.",
        "Training uses the repository's NumPy MLP and Adam implementation with a fixed seed; results can vary slightly with different seeds.",
        "No sensor timing, bandwidth, memory or power cost of either fusion strategy is measured.",
    ]

    return RunOutput(
        metrics=metrics,
        measurements=rows,
        artifacts=[figure, corruption_figure],
        notes=notes,
        config={
            "n_train_per_class": n_train,
            "n_val_per_class": n_val,
            "n_test_per_class": n_test,
            "n_classes": n_classes,
            "features": features,
            "noise_a": noise_a,
            "noise_b": noise_b,
            "separation": separation,
            "mean_seed": mean_seed,
            "early_hidden": early_hidden,
            "late_hidden": late_hidden,
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "corruption_seed": corruption_seed,
        },
    )


if __name__ == "__main__":
    main(SPEC, run, __file__)
