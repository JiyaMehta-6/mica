"""Knowledge distillation: train a compact student from a larger teacher.

A TinyCNN teacher is trained to convergence on the synthetic 8x8 task, then
frozen. Two smaller MLP students — 8 and 4 hidden units, both with no
convolutional layers — are each trained four times from identical initial
weights: once on hard labels only, and once per temperature in a small
distillation sweep. The 8-unit student is the compact deployment candidate;
the 4-unit student is a tighter capacity point where the student itself is
the bottleneck.

``mica.nn.train`` only supports hard-label cross-entropy, so the distillation
variants use a local deterministic mini-batch loop. With ``alpha = 0`` that
loop reduces exactly to the hard-label loop in ``mica.nn.train``.

Loss (Hinton et al. 2015), with student logits ``z``, temperature ``T``,
``p = softmax(z / T)`` and teacher targets ``q = softmax(z_teacher / T)``:

    L = (1 - alpha) * CE(y, softmax(z)) + alpha * T^2 * mean(-sum q log p)

Gradient with respect to ``z`` (verify: d(-sum q log p)/dz = (p - q)/T):

    dL/dz = (1 - alpha) * (p_hard - y) / n + alpha * T * (p - q) / n

The ``T^2`` factor keeps the soft gradient magnitude comparable to the
hard-label term as ``T`` grows; the chain rule through ``z / T`` contributes
the remaining ``1 / T``.
"""

from __future__ import annotations

import numpy as np

from mica.datasets import make_synthetic_images, train_test_split_arrays
from mica.experiment import ExperimentSpec, RunOutput, main
from mica.metrics import accuracy
from mica.nn import Adam, TinyCNN, TinyMLP, cross_entropy, train
from mica.nn.training import softmax
from mica.plotting import plot_series

SPEC = ExperimentSpec(
    domain="04-model-compression",
    slug="distillation",
    title="Knowledge distillation into a compact student",
    description=(
        "Train a TinyCNN teacher on the synthetic 8x8 task, then train much "
        "smaller MLP students with hard labels and with distilled soft targets "
        "at several temperatures, comparing accuracy, parameters and MACs."
    ),
    kind="desktop",
    default_seed=2026,
)


def evaluate(model, x_test: np.ndarray, y_test: np.ndarray) -> float:
    return accuracy(model.predict(x_test), y_test)


def train_student(
    model,
    x_train: np.ndarray,
    y_train: np.ndarray,
    teacher_logits: np.ndarray,
    *,
    temperature: float,
    alpha: float,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    seed: int,
) -> dict[str, list[float]]:
    """Deterministic mini-batch Adam loop with optional distillation.

    With ``alpha = 0`` only the hard-label term is used and the loop is
    equivalent to ``mica.nn.train`` for the same seed, batch size and learning
    rate. With ``alpha > 0`` the teacher's softened targets contribute the
    distillation term described in the module docstring. ``teacher_logits``
    are the frozen teacher's logits for the whole training set, precomputed
    once; only the rows of the current batch are needed.
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be between 0 and 1")
    if temperature <= 0.0:
        raise ValueError("temperature must be > 0")

    rng = np.random.default_rng(seed)
    optimizer = Adam(learning_rate=learning_rate)
    soft_targets: np.ndarray | None = None
    if alpha > 0.0:
        soft_targets = softmax(teacher_logits / temperature)

    history: dict[str, list[float]] = {"loss": []}
    n = len(x_train)
    for _epoch in range(epochs):
        order = rng.permutation(n)
        epoch_losses: list[float] = []
        for start in range(0, n, batch_size):
            indices = order[start : start + batch_size]
            labels = y_train[indices]
            logits = model.forward(x_train[indices])
            batch = len(indices)

            loss_hard, gradient_hard = cross_entropy(logits, labels)
            if alpha > 0.0:
                probs = softmax(logits / temperature)
                targets = soft_targets[indices]
                loss_soft = float(
                    -np.mean(np.sum(targets * np.log(np.clip(probs, 1e-12, 1.0)), axis=1))
                )
                # alpha * T^2 * d(loss_soft)/dz with d(loss_soft)/dz = (p - q) / (T * n).
                gradient = (
                    (1.0 - alpha) * gradient_hard
                    + alpha * temperature * (probs - targets) / batch
                )
                loss = (1.0 - alpha) * loss_hard + alpha * (temperature**2) * loss_soft
            else:
                gradient = gradient_hard
                loss = loss_hard

            model.backward(gradient)
            optimizer.update(model.parameters, model.gradients)
            epoch_losses.append(loss)
        history["loss"].append(float(np.mean(epoch_losses)))
    return history


def run(context):
    config = context.config
    seed = context.seed
    teacher_config = config.get("teacher", {})
    student_configs = config.get("students", [])
    distill_config = config.get("distill", {})

    images, labels = make_synthetic_images(
        n_per_class=int(config.get("n_per_class", 80)), seed=seed
    )
    images = images[:, None, :, :]
    x_train, y_train, x_test, y_test = train_test_split_arrays(
        [images, labels],
        test_fraction=float(config.get("test_fraction", 0.25)),
        seed=seed,
    )

    # --- Teacher: trained first, then frozen for every student variant. ---
    teacher = TinyCNN(seed=seed)
    teacher_history = train(
        teacher,
        x_train,
        y_train,
        epochs=int(teacher_config.get("epochs", 60)),
        batch_size=int(teacher_config.get("batch_size", 16)),
        learning_rate=float(teacher_config.get("learning_rate", 0.01)),
        seed=seed,
        x_val=x_test,
        y_val=y_test,
    )
    teacher_accuracy = evaluate(teacher, x_test, y_test)
    if teacher_accuracy < 0.95:
        raise AssertionError(
            "teacher must already be trained before distilling, "
            f"got test accuracy {teacher_accuracy:.3f}"
        )
    teacher_logits = teacher.forward(x_train, cache=False)

    # --- Students: identical architecture and initial weights per variant. ---
    alpha = float(distill_config.get("alpha", 0.7))
    temperatures = [
        float(value) for value in distill_config.get("temperatures", [1.0, 2.0, 4.0])
    ]
    variants: list[dict] = [{"variant": "hard-label", "temperature": None, "alpha": 0.0}]
    variants.extend(
        {"variant": f"distilled-T{temperature:g}", "temperature": temperature, "alpha": alpha}
        for temperature in temperatures
    )

    measurements: list[dict] = []
    for student_config in student_configs:
        hidden = int(student_config.get("hidden", 8))
        epochs = int(student_config.get("epochs", 60))
        batch_size = int(student_config.get("batch_size", 16))
        learning_rate = float(student_config.get("learning_rate", 0.01))
        for variant in variants:
            student = TinyMLP(hidden=hidden, seed=seed)
            history = train_student(
                student,
                x_train,
                y_train,
                teacher_logits,
                temperature=variant["temperature"] if variant["temperature"] else 1.0,
                alpha=variant["alpha"],
                epochs=epochs,
                batch_size=batch_size,
                learning_rate=learning_rate,
                seed=seed,
            )
            measurements.append(
                {
                    "technique": "knowledge-distillation",
                    "hidden_units": hidden,
                    "variant": variant["variant"],
                    "temperature": variant["temperature"],
                    "alpha": variant["alpha"],
                    "accuracy": evaluate(student, x_test, y_test),
                    "parameters": student.parameter_count(),
                    "macs": student.macs()["total_macs"],
                    "final_train_loss": history["loss"][-1],
                }
            )

    # Delta against the hard-label student of the same size (control).
    hard_accuracy = {
        int(row["hidden_units"]): row["accuracy"]
        for row in measurements
        if row["variant"] == "hard-label"
    }
    for row in measurements:
        row["delta_vs_hard_label"] = row["accuracy"] - hard_accuracy[int(row["hidden_units"])]

    teacher_parameters = teacher.parameter_count()
    teacher_macs = teacher.macs()["total_macs"]
    hidden_sizes = [int(student_config.get("hidden", 8)) for student_config in student_configs]

    metrics = {
        "teacher_accuracy": {"value": teacher_accuracy, "unit": "ratio", "direction": "higher"},
        "teacher_parameters": {"value": teacher_parameters, "unit": "count", "direction": "lower"},
        "teacher_macs": {"value": teacher_macs, "unit": "MACs/inference", "direction": "lower"},
    }
    for hidden in hidden_sizes:
        rows = [row for row in measurements if row["hidden_units"] == hidden]
        student_parameters = rows[0]["parameters"]
        student_macs = rows[0]["macs"]
        distilled = [row for row in rows if row["temperature"] is not None]
        best_distilled = max(distilled, key=lambda row: row["accuracy"])
        prefix = f"hidden{hidden}"
        metrics[f"{prefix}_parameters"] = {
            "value": student_parameters,
            "unit": "count",
            "direction": "lower",
        }
        metrics[f"{prefix}_macs"] = {
            "value": student_macs,
            "unit": "MACs/inference",
            "direction": "lower",
        }
        metrics[f"{prefix}_parameter_reduction_vs_teacher"] = {
            "value": 1.0 - student_parameters / teacher_parameters,
            "unit": "ratio",
            "direction": "higher",
        }
        metrics[f"{prefix}_mac_reduction_vs_teacher"] = {
            "value": 1.0 - student_macs / teacher_macs,
            "unit": "ratio",
            "direction": "higher",
        }
        metrics[f"{prefix}_hard_label_accuracy"] = {
            "value": hard_accuracy[hidden],
            "unit": "ratio",
            "direction": "higher",
        }
        for row in distilled:
            key = f"{prefix}_distilled_t{int(row['temperature'])}"
            metrics[f"{key}_accuracy"] = {
                "value": row["accuracy"],
                "unit": "ratio",
                "direction": "higher",
            }
        metrics[f"{prefix}_best_distilled_delta_vs_hard"] = {
            "value": best_distilled["delta_vs_hard_label"],
            "unit": "ratio",
            "direction": "higher",
        }

    series: dict[str, list[float]] = {"teacher (TinyCNN)": [teacher_accuracy] * len(temperatures)}
    for hidden in hidden_sizes:
        rows = [row for row in measurements if row["hidden_units"] == hidden]
        hard = next(row for row in rows if row["variant"] == "hard-label")
        distilled = [row for row in rows if row["temperature"] is not None]
        series[f"{hidden} hidden, hard labels"] = [hard["accuracy"]] * len(temperatures)
        series[f"{hidden} hidden, distilled"] = [row["accuracy"] for row in distilled]

    figure = plot_series(
        temperatures,
        series,
        context.figure_path("accuracy-vs-temperature.png"),
        title="Knowledge distillation into a compact student (desktop)",
        xlabel="distillation temperature T",
        ylabel="test accuracy",
    )

    notes = [
        "Loss: L = (1 - alpha) * CE(y, softmax(z)) + alpha * T^2 * mean(-sum q log p), "
        "q = softmax(z_teacher / T); gradient wrt z = (1 - alpha) * (p_hard - y) / n "
        "+ alpha * T * (p - q) / n.",
        "The teacher is trained from scratch first and then frozen; every student "
        "variant starts from identical initial weights (same seed) and differs only in the loss.",
        "With alpha = 0 the local mini-batch loop is equivalent to mica.nn.train's "
        "hard-label loop for the same seed, batch size and learning rate.",
        "Final train losses are not comparable across variants because the loss "
        "definitions differ (hard CE vs. mixed hard + soft) and across temperatures "
        "because of the T^2 scale factor.",
        "Distillation needs teacher logits only at training time; inference cost is "
        "the student's alone.",
        "The test split has 60 samples, so one sample is 1.67 percentage points; "
        "small accuracy differences are not significant on this split.",
        "The task is the saturated synthetic 8x8 classification problem; accuracy "
        "is not a general vision claim.",
        f"Teacher training final loss: {teacher_history['loss'][-1]:.6f}; "
        f"teacher train accuracy: {teacher_history['train_accuracy'][-1]:.3f}.",
    ]

    return RunOutput(
        metrics=metrics,
        measurements=measurements,
        artifacts=[figure],
        notes=notes,
        config={
            "teacher": {
                "architecture": "tiny-cnn",
                "epochs": int(teacher_config.get("epochs", 60)),
                "batch_size": int(teacher_config.get("batch_size", 16)),
                "learning_rate": float(teacher_config.get("learning_rate", 0.01)),
                "final_loss": teacher_history["loss"][-1],
                "accuracy": teacher_accuracy,
            },
            "students": [
                {
                    "architecture": "tiny-mlp",
                    "hidden": int(student_config.get("hidden", 8)),
                    "epochs": int(student_config.get("epochs", 60)),
                    "batch_size": int(student_config.get("batch_size", 16)),
                    "learning_rate": float(student_config.get("learning_rate", 0.01)),
                }
                for student_config in student_configs
            ],
            "distill": {"alpha": alpha, "temperatures": temperatures},
        },
    )


if __name__ == "__main__":
    main(SPEC, run, __file__)
