"""Gradient-based adversarial attacks and adversarial fine-tuning.

An adversarial example is an input that is deliberately perturbed to change a
model's prediction while remaining close to the original. For an L-infinity
threat model with radius ``epsilon``:

    x_adv = x + epsilon * sign(grad_x L(model(x), y))

is the fast gradient sign method (FGSM). Projected gradient descent (PGD)
applies the same ascent step repeatedly and projects the result back into the
``epsilon``-ball around ``x`` and the valid input range.

These attacks require gradients with respect to the input. The layers in
:mod:`mica.nn` already propagate gradients back to their input, so FGSM and PGD
are implemented directly from ``forward`` and ``backward`` without a framework.

This module measures worst-case sensitivity on a desktop model. It is not a
security evaluation of a deployed device, and it does not implement physical
or black-box attacks.
"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np

from .nn.model import Sequential
from .nn.training import Adam, accuracy, cross_entropy, softmax


def input_gradient(
    model: Sequential,
    x: np.ndarray,
    y: np.ndarray,
) -> np.ndarray:
    """Gradient of the mean cross-entropy loss with respect to the input."""
    x = np.asarray(x, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64)
    if len(x) != len(y):
        raise ValueError("x and y must have the same length")
    logits = model.forward(x, cache=True)
    _, gradient = cross_entropy(logits, y)
    return model.backward(gradient)


def _clip_input(values: np.ndarray, clip: tuple[float, float]) -> np.ndarray:
    low, high = clip
    if not low < high:
        raise ValueError("clip must be a (low, high) pair with low < high")
    return np.clip(values, low, high)


def _project(adversarial: np.ndarray, original: np.ndarray, epsilon: float, clip: tuple[float, float]) -> np.ndarray:
    """Project into the epsilon-ball around ``original`` and the input range."""
    projected = np.minimum(original + epsilon, np.maximum(original - epsilon, adversarial))
    return _clip_input(projected, clip)


def _validate_epsilon(epsilon: float) -> float:
    epsilon = float(epsilon)
    if not np.isfinite(epsilon) or epsilon < 0.0:
        raise ValueError("epsilon must be finite and non-negative")
    return epsilon


def fgsm_attack(
    model: Sequential,
    x: np.ndarray,
    y: np.ndarray,
    epsilon: float,
    *,
    clip: tuple[float, float] = (0.0, 1.0),
) -> np.ndarray:
    """One-step fast gradient sign method."""
    epsilon = _validate_epsilon(epsilon)
    original = np.asarray(x, dtype=np.float32)
    gradient = input_gradient(model, original, y)
    adversarial = original + epsilon * np.sign(gradient)
    return _clip_input(adversarial, clip).astype(np.float32)


def pgd_attack(
    model: Sequential,
    x: np.ndarray,
    y: np.ndarray,
    epsilon: float,
    *,
    steps: int = 10,
    step_size: float | None = None,
    random_start: bool = True,
    seed: int = 0,
    clip: tuple[float, float] = (0.0, 1.0),
) -> np.ndarray:
    """Projected gradient descent in an L-infinity ball.

    ``step_size`` defaults to ``2.5 * epsilon / steps``, the common PGD
    schedule. A random start samples uniformly inside the ball; it is seeded so
    the attack is reproducible.
    """
    epsilon = _validate_epsilon(epsilon)
    if steps < 1:
        raise ValueError("steps must be >= 1")
    if epsilon == 0.0:
        return np.asarray(x, dtype=np.float32).copy()
    step_size = (
        float(step_size)
        if step_size is not None
        else 2.5 * epsilon / steps
    )
    if not np.isfinite(step_size) or step_size <= 0.0:
        raise ValueError("step_size must be finite and positive")

    original = np.asarray(x, dtype=np.float32)
    if random_start and epsilon > 0.0:
        rng = np.random.default_rng(seed)
        adversarial = original + rng.uniform(
            -epsilon, epsilon, size=original.shape
        ).astype(np.float32)
    else:
        adversarial = original.copy()
    adversarial = _project(adversarial, original, epsilon, clip)

    for _ in range(steps):
        gradient = input_gradient(model, adversarial, y)
        adversarial = adversarial + step_size * np.sign(gradient)
        adversarial = _project(adversarial, original, epsilon, clip)
    return adversarial.astype(np.float32)


def random_sign_attack(
    x: np.ndarray,
    epsilon: float,
    *,
    seed: int = 0,
    clip: tuple[float, float] = (0.0, 1.0),
) -> np.ndarray:
    """Random-sign perturbation with the same L-infinity radius.

    This is a control: it separates the effect of perturbation magnitude from
    the effect of following the loss gradient.
    """
    epsilon = _validate_epsilon(epsilon)
    original = np.asarray(x, dtype=np.float32)
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=original.shape)
    return _clip_input(original + epsilon * signs, clip).astype(np.float32)


def attack_metrics(
    model: Sequential,
    x: np.ndarray,
    y: np.ndarray,
    adversarial: np.ndarray,
) -> dict:
    """Accuracy, success rate, confidence and perturbation statistics."""
    x = np.asarray(x, dtype=np.float32)
    y = np.asarray(y, dtype=np.int64)
    adversarial = np.asarray(adversarial, dtype=np.float32)
    if x.shape != adversarial.shape:
        raise ValueError("x and adversarial must have the same shape")

    clean_logits = model.forward(x, cache=False)
    adversarial_logits = model.forward(adversarial, cache=False)
    clean_probabilities = softmax(clean_logits)
    adversarial_probabilities = softmax(adversarial_logits)
    clean_predictions = np.argmax(clean_logits, axis=1)
    adversarial_predictions = np.argmax(adversarial_logits, axis=1)
    rows = np.arange(len(x))
    clean_correct = clean_predictions == y
    changed = adversarial_predictions != clean_predictions
    success = clean_correct & (adversarial_predictions != y)

    delta = adversarial - x
    linf = np.max(np.abs(delta), axis=tuple(range(1, delta.ndim)))
    mean_absolute = np.mean(np.abs(delta), axis=tuple(range(1, delta.ndim)))

    adversarial_max_probability = np.max(adversarial_probabilities, axis=1)
    clean_max_probability = np.max(clean_probabilities, axis=1)
    wrong = adversarial_predictions != y
    return {
        "clean_accuracy": accuracy(clean_logits, y),
        "adversarial_accuracy": accuracy(adversarial_logits, y),
        "attack_success_rate": float(np.mean(success)),
        "prediction_change_rate": float(np.mean(changed)),
        "clean_correct_samples": int(np.sum(clean_correct)),
        "successful_attacks": int(np.sum(success)),
        "clean_true_class_probability": float(
            np.mean(clean_probabilities[rows, y])
        ),
        "adversarial_true_class_probability": float(
            np.mean(adversarial_probabilities[rows, y])
        ),
        "adversarial_confidence": float(
            np.mean(adversarial_max_probability)
        ),
        "wrong_prediction_confidence": float(
            np.mean(adversarial_max_probability[wrong])
        )
        if np.any(wrong)
        else None,
        "clean_wrong_confidence": float(np.mean(clean_max_probability[~clean_correct]))
        if np.any(~clean_correct)
        else None,
        "confidence_on_flips": float(np.mean(adversarial_max_probability[success]))
        if np.any(success)
        else None,
        "mean_linf": float(np.mean(linf)),
        "max_linf": float(np.max(linf)),
        "mean_absolute_perturbation": float(np.mean(mean_absolute)),
    }


def adversarial_finetune(
    model: Sequential,
    x_train: np.ndarray,
    y_train: np.ndarray,
    *,
    epsilon: float,
    epochs: int = 20,
    batch_size: int = 16,
    learning_rate: float = 5e-3,
    weight_decay: float = 0.0,
    seed: int = 42,
    clip: tuple[float, float] = (0.0, 1.0),
    verbose: bool = False,
) -> dict:
    """Fine-tune a model on FGSM examples generated each batch.

    The model is modified in place and a small history is returned. Each batch
    is attacked with the current weights, so the adversarial set changes during
    training. This is a controlled demonstration of the clean-versus-robust
    trade-off, not a full adversarial-training recipe.
    """
    epsilon = _validate_epsilon(epsilon)
    if len(x_train) != len(y_train):
        raise ValueError("x_train and y_train must have the same length")
    if len(x_train) == 0:
        raise ValueError("training set must not be empty")
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch_size must be >= 1")

    rng = np.random.default_rng(seed)
    optimizer = Adam(learning_rate=learning_rate, weight_decay=weight_decay)
    history: dict[str, list[float]] = {"loss": [], "clean_accuracy": []}

    n = len(x_train)
    for epoch in range(epochs):
        order = rng.permutation(n)
        losses: list[float] = []
        for start in range(0, n, batch_size):
            indices = order[start : start + batch_size]
            batch_x = x_train[indices]
            batch_y = y_train[indices]
            adversarial = fgsm_attack(
                model, batch_x, batch_y, epsilon, clip=clip
            )
            logits = model.forward(adversarial, cache=True)
            loss, gradient = cross_entropy(logits, batch_y)
            model.backward(gradient)
            optimizer.update(model.parameters, model.gradients)
            losses.append(loss)
        history["loss"].append(float(np.mean(losses)))
        history["clean_accuracy"].append(
            accuracy(model.forward(x_train, cache=False), y_train)
        )
        if verbose and (epoch == 0 or (epoch + 1) % 5 == 0 or epoch == epochs - 1):
            print(
                f"epoch {epoch + 1:>3}/{epochs} loss={history['loss'][-1]:.4f} "
                f"clean_acc={history['clean_accuracy'][-1]:.3f}"
            )
    return history


Attack = Callable[[Sequential, np.ndarray, np.ndarray, float], np.ndarray]


def evaluate_attacks(
    model: Sequential,
    x: np.ndarray,
    y: np.ndarray,
    epsilons: Sequence[float],
    attacks: dict[str, Attack],
    *,
    pgd_seed: int = 0,
) -> list[dict]:
    """Evaluate several named attacks across an epsilon sweep.

    ``attacks`` maps a name to a callable with the signature
    ``(model, x, y, epsilon)``. Every row is one ``(attack, epsilon)`` pair.
    """
    rows = []
    for name, attack in attacks.items():
        for epsilon in epsilons:
            adversarial = attack(model, x, y, float(epsilon))
            metrics = attack_metrics(model, x, y, adversarial)
            rows.append(
                {
                    "attack": name,
                    "epsilon": float(epsilon),
                    "pgd_seed": int(pgd_seed) if name == "pgd" else None,
                    **metrics,
                }
            )
    return rows
