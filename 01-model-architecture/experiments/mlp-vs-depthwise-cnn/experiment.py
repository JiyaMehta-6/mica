"""Compare an MLP, a standard CNN and a depthwise-separable CNN.

The comparison is deliberately multi-dimensional: task accuracy alone hides
the cost that matters on a microcontroller. Parameters, MACs, weight bytes,
estimated activation peak, training cost and host inference latency are all
reported for the same data split and seed.
"""

from __future__ import annotations

import time

import numpy as np

from mica.benchmarking import measure_latency_ns, summarize_latency_ms
from mica.datasets import make_synthetic_images, train_test_split_arrays
from mica.experiment import ExperimentSpec, RunOutput, main
from mica.memory import estimate_peak_activation_bytes, estimate_parameter_bytes
from mica.metrics import macro_f1
from mica.nn import TinyCNN, TinyDepthwiseCNN, TinyMLP, train
from mica.plotting import plot_bars

SPEC = ExperimentSpec(
    domain="01-model-architecture",
    slug="mlp-vs-depthwise-cnn",
    title="MLP vs standard CNN vs depthwise-separable CNN",
    description=(
        "Train three image classifiers on the same synthetic split and compare "
        "accuracy, parameters, MACs, weight bytes and host latency."
    ),
    kind="desktop",
    default_seed=2026,
)

BUILDERS = {
    "mlp": TinyMLP,
    "cnn": TinyCNN,
    "depthwise-cnn": TinyDepthwiseCNN,
}


def run(context):
    config = context.config
    train_config = config.get("train", {})
    latency_config = config.get("latency", {})
    seed = context.seed

    images, labels = make_synthetic_images(
        n_per_class=int(train_config["n_per_class"]), seed=seed
    )
    images = images[:, None, :, :]
    x_train, y_train, x_test, y_test = train_test_split_arrays(
        [images, labels],
        test_fraction=float(train_config["test_fraction"]),
        seed=seed,
    )

    measurements: list[dict] = []
    metrics: dict[str, dict] = {}
    artifacts: list[str] = []
    comparison: list[dict] = []

    for name in config.get("models", list(BUILDERS)):
        model = BUILDERS[name](seed=seed)
        start = time.perf_counter()
        history = train(
            model,
            x_train,
            y_train,
            epochs=int(train_config["epochs"]),
            batch_size=int(train_config["batch_size"]),
            learning_rate=float(train_config["learning_rate"]),
            seed=seed,
            x_val=x_test,
            y_val=y_test,
        )
        training_seconds = time.perf_counter() - start

        probabilities = model.predict_proba(x_test)
        predictions = np.argmax(probabilities, axis=1)
        test_accuracy = float(np.mean(predictions == y_test))
        f1 = macro_f1(predictions, y_test)
        macs_report = model.macs()
        parameters = model.parameter_count()
        weight_bytes = estimate_parameter_bytes(model, bits=32)
        activation = estimate_peak_activation_bytes(model)

        latency_samples = measure_latency_ns(
            lambda: model.forward(x_test[:1], cache=False),
            iterations=int(latency_config["iterations"]),
            warmup=int(latency_config["warmup"]),
        )
        latency = summarize_latency_ms(latency_samples)

        record = {
            "model": name,
            "parameters": parameters,
            "macs": macs_report["total_macs"],
            "weight_bytes_fp32": weight_bytes,
            "estimated_activation_peak_bytes": activation["peak_bytes"],
            "test_accuracy": test_accuracy,
            "macro_f1": f1,
            "train_seconds": training_seconds,
            "p50_latency_ms": latency["p50_ms"],
            "p99_latency_ms": latency["p99_ms"],
            "final_train_loss": history["loss"][-1],
        }
        comparison.append(record)
        measurements.append(record)
        prefix = name.replace("-", "_")
        metrics.update(
            {
                f"{prefix}_test_accuracy": {
                    "value": test_accuracy,
                    "unit": "ratio",
                    "direction": "higher",
                },
                f"{prefix}_macro_f1": {"value": f1, "unit": "ratio", "direction": "higher"},
                f"{prefix}_parameters": {
                    "value": parameters,
                    "unit": "count",
                    "direction": "lower",
                },
                f"{prefix}_macs": {
                    "value": macs_report["total_macs"],
                    "unit": "MACs/inference",
                    "direction": "lower",
                },
                f"{prefix}_weight_bytes_fp32": {
                    "value": weight_bytes,
                    "unit": "bytes",
                    "direction": "lower",
                },
                f"{prefix}_estimated_activation_peak_bytes": {
                    "value": activation["peak_bytes"],
                    "unit": "bytes (estimate)",
                    "direction": "lower",
                },
                f"{prefix}_p50_latency_ms": {
                    "value": latency["p50_ms"],
                    "unit": "ms (desktop)",
                    "direction": "lower",
                },
            }
        )

    accuracy_figure = plot_bars(
        [row["model"] for row in comparison],
        [row["test_accuracy"] for row in comparison],
        context.figure_path("accuracy-by-model.png"),
        title="Test accuracy on synthetic 8x8 patterns",
        ylabel="accuracy",
    )
    cost_figure = plot_bars(
        [row["model"] for row in comparison],
        [row["macs"] for row in comparison],
        context.figure_path("macs-by-model.png"),
        title="Multiply-accumulates per inference",
        ylabel="MACs",
    )
    latency_figure = plot_bars(
        [row["model"] for row in comparison],
        [row["p50_latency_ms"] for row in comparison],
        context.figure_path("desktop-latency-by-model.png"),
        title="Host inference latency (desktop, not MCU)",
        ylabel="P50 latency (ms)",
    )
    artifacts.extend([accuracy_figure, cost_figure, latency_figure])

    best = max(comparison, key=lambda row: (row["test_accuracy"], -row["macs"]))
    notes = [
        "All models use the same deterministic 75/25 split and seed.",
        "MAC counts are per single inference and include bias additions.",
        "Activation peak is an analytic estimate, not a target SRAM measurement.",
        "Latency was measured on the host CPU; it is not microcontroller latency.",
        "The synthetic task saturates near 100% accuracy, so accuracy differences "
        "are not a general vision claim.",
    ]

    return RunOutput(
        metrics=metrics,
        measurements=measurements,
        artifacts=artifacts,
        notes=notes,
        config={
            "seed": seed,
            "comparison": comparison,
            "best_model": best["model"],
        },
    )


if __name__ == "__main__":
    main(SPEC, run, __file__)
