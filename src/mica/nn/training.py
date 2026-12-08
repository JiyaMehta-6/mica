"""Training utilities: softmax cross-entropy, Adam, mini-batch loop."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .model import Sequential


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / np.sum(exponentials, axis=1, keepdims=True)


def cross_entropy(logits: np.ndarray, labels: np.ndarray) -> tuple[float, np.ndarray]:
    """Mean softmax cross-entropy and its gradient with respect to logits."""
    labels = np.asarray(labels, dtype=np.int64)
    probabilities = softmax(logits)
    n = logits.shape[0]
    loss = float(-np.mean(np.log(np.clip(probabilities[np.arange(n), labels], 1e-12, 1.0))))
    gradient = probabilities.copy()
    gradient[np.arange(n), labels] -= 1.0
    gradient /= n
    return loss, gradient


def accuracy(logits_or_probabilities: np.ndarray, labels: np.ndarray) -> float:
    predictions = np.argmax(logits_or_probabilities, axis=1)
    return float(np.mean(predictions == np.asarray(labels)))


def predict(model: Sequential, x: np.ndarray) -> np.ndarray:
    return model.predict(x)


@dataclass
class Adam:
    """Adam optimiser with bias correction."""
    learning_rate: float = 1e-2
    beta1: float = 0.9
    beta2: float = 0.999
    epsilon: float = 1e-8
    weight_decay: float = 0.0
    step: int = 0
    first_moment: list[np.ndarray] = field(default_factory=list)
    second_moment: list[np.ndarray] = field(default_factory=list)

    def update(self, parameters: list[np.ndarray], gradients: list[np.ndarray]) -> None:
        if not self.first_moment:
            self.first_moment = [np.zeros_like(parameter) for parameter in parameters]
            self.second_moment = [np.zeros_like(parameter) for parameter in parameters]
        self.step += 1
        correction1 = 1.0 - self.beta1**self.step
        correction2 = 1.0 - self.beta2**self.step
        for index, (parameter, gradient) in enumerate(zip(parameters, gradients, strict=True)):
            if self.weight_decay:
                gradient = gradient + self.weight_decay * parameter
            self.first_moment[index] = (
                self.beta1 * self.first_moment[index] + (1.0 - self.beta1) * gradient
            )
            self.second_moment[index] = (
                self.beta2 * self.second_moment[index] + (1.0 - self.beta2) * gradient * gradient
            )
            m_hat = self.first_moment[index] / correction1
            v_hat = self.second_moment[index] / correction2
            parameter -= self.learning_rate * m_hat / (np.sqrt(v_hat) + self.epsilon)


@dataclass
class SGD:
    """Stochastic gradient descent with optional momentum.

    Plain SGD updates in proportion to the gradient, so a saturated model with
    tiny gradients does not drift. That makes it a useful fine-tuning optimiser
    for quantisation-aware training, where Adam's normalised step can move
    already-correct weights and inflate logits.
    """

    learning_rate: float = 1e-2
    momentum: float = 0.9
    weight_decay: float = 0.0
    velocity: list[np.ndarray] = field(default_factory=list)

    def update(self, parameters: list[np.ndarray], gradients: list[np.ndarray]) -> None:
        if not self.velocity:
            self.velocity = [np.zeros_like(parameter) for parameter in parameters]
        for index, (parameter, gradient) in enumerate(zip(parameters, gradients, strict=True)):
            if self.weight_decay:
                gradient = gradient + self.weight_decay * parameter
            self.velocity[index] = (
                self.momentum * self.velocity[index] + gradient
            )
            parameter -= self.learning_rate * self.velocity[index]


def train(
    model: Sequential,
    x_train: np.ndarray,
    y_train: np.ndarray,
    *,
    epochs: int = 40,
    batch_size: int = 16,
    learning_rate: float = 1e-2,
    weight_decay: float = 0.0,
    seed: int = 42,
    x_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    masks: dict[int, np.ndarray] | None = None,
    verbose: bool = False,
) -> dict[str, Any]:
    """Train a model with Adam and return loss/accuracy history.

    The loop is deterministic for a given seed, data and initial parameters.
    Validation is optional; when supplied, accuracy is evaluated after each
    epoch without updating parameters.

    ``masks`` maps a layer index to a boolean array with the same shape as that
    layer's ``weight``. When supplied, the mask is re-applied after every
    optimiser step, which is the correct way to fine-tune a pruned model
    without letting the optimiser regrow removed weights.
    """
    if len(x_train) != len(y_train):
        raise ValueError("x_train and y_train must have the same length")
    if epochs < 1:
        raise ValueError("epochs must be >= 1")
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    rng = np.random.default_rng(seed)
    optimizer = Adam(learning_rate=learning_rate, weight_decay=weight_decay)
    history: dict[str, list[float]] = {"loss": [], "train_accuracy": []}
    if x_val is not None and y_val is not None:
        history["val_accuracy"] = []

    n = len(x_train)
    for epoch in range(epochs):
        order = rng.permutation(n)
        epoch_losses: list[float] = []
        for start in range(0, n, batch_size):
            indices = order[start : start + batch_size]
            logits = model.forward(x_train[indices])
            loss, gradient = cross_entropy(logits, y_train[indices])
            model.backward(gradient)
            optimizer.update(model.parameters, model.gradients)
            if masks:
                for layer_index, mask in masks.items():
                    layer = model.layers[layer_index]
                    layer.params["weight"] = layer.params["weight"] * mask
            epoch_losses.append(loss)

        history["loss"].append(float(np.mean(epoch_losses)))
        history["train_accuracy"].append(accuracy(model.predict_proba(x_train), y_train))
        if x_val is not None and y_val is not None:
            history["val_accuracy"].append(accuracy(model.predict_proba(x_val), y_val))
        if verbose and (epoch == 0 or (epoch + 1) % 10 == 0 or epoch == epochs - 1):
            message = (
                f"epoch {epoch + 1:>3}/{epochs} loss={history['loss'][-1]:.4f} "
                f"train_acc={history['train_accuracy'][-1]:.3f}"
            )
            if "val_accuracy" in history:
                message += f" val_acc={history['val_accuracy'][-1]:.3f}"
            print(message)

    return history


def gradient_check(
    model: Sequential,
    x: np.ndarray,
    y: np.ndarray,
    *,
    epsilon: float = 1e-4,
    seed: int = 0,
    max_parameters: int = 24,
) -> float:
    """Return the maximum relative error of analytic gradients.

    Samples a subset of scalar parameters to keep the check fast. This is a
    test helper; it is not part of training.
    """
    # Finite differences in float64 avoid float32 round-off dominating the
    # comparison. The model's parameters are replaced for the duration of the
    # check; callers pass a throwaway model.
    x = np.asarray(x, dtype=np.float64)
    for layer in model.layers:
        for name, value in layer.params.items():
            layer.params[name] = value.astype(np.float64)

    logits = model.forward(x)
    _, gradient = cross_entropy(logits, y)
    model.backward(gradient)

    rng = np.random.default_rng(seed)
    flat_indices: list[tuple[int, int, int]] = []
    for layer_index, layer in enumerate(model.layers):
        for name, parameter in layer.params.items():
            if parameter.size == 0:
                continue
            flat = parameter.reshape(-1)
            candidates = rng.choice(flat.size, size=min(3, flat.size), replace=False)
            for candidate in candidates:
                flat_indices.append((layer_index, int(candidate), 0))
    if len(flat_indices) > max_parameters:
        chosen = rng.choice(len(flat_indices), size=max_parameters, replace=False)
        flat_indices = [flat_indices[index] for index in chosen]

    maximum_error = 0.0
    for layer_index, flat_index, _ in flat_indices:
        layer = model.layers[layer_index]
        for name, parameter in layer.params.items():
            if flat_index >= parameter.size:
                flat_index -= parameter.size
                continue
            original = float(parameter.reshape(-1)[flat_index])
            parameter.reshape(-1)[flat_index] = original + epsilon
            loss_plus = float(cross_entropy(model.forward(x, cache=False), y)[0])
            parameter.reshape(-1)[flat_index] = original - epsilon
            loss_minus = float(cross_entropy(model.forward(x, cache=False), y)[0])
            parameter.reshape(-1)[flat_index] = original
            numeric = (loss_plus - loss_minus) / (2 * epsilon)
            analytic = float(layer.grads[name].reshape(-1)[flat_index])
            denominator = max(1e-8, abs(numeric) + abs(analytic))
            maximum_error = max(maximum_error, abs(numeric - analytic) / denominator)
            break
    return maximum_error
