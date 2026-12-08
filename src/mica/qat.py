"""Quantisation-aware training with a straight-through estimator.

Post-training quantisation (PTQ) rounds a model that was trained in full
precision. Quantisation-aware training (QAT) instead simulates the rounding
during training so that the optimiser can learn weights that remain accurate
after rounding.

The forward pass uses fake quantisation:

    x_q = s * clamp(round(x / s), q_min, q_max)

The backward pass uses the straight-through estimator (STE): the derivative of
the rounding operation is replaced by one, so gradients flow to the latent
weights unchanged. This is not the true derivative of a step function; it is a
deliberate approximation that works because the quantiser is treated as an
identity with bounded error.

Two things are quantised during training:

* **weights** — the forward pass runs on fake-quantised weights, while the
  optimiser updates the latent full-precision weights;
* **activations** — every layer input is fake-quantised with a fixed symmetric
  range measured once on a calibration set.

Everything is implemented with the repository's NumPy layers. No framework
quantisation op is used, and no speed-up is claimed: this module measures
numerical behaviour, not integer-kernel throughput.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator

import numpy as np

from .nn.layers import Conv2D, Dense, DepthwiseConv2D, Layer
from .nn.model import Sequential
from .nn.training import Adam, accuracy, cross_entropy
from .quantization import (
    QuantParams,
    collect_layer_inputs,
    quantize_weights_,
    symmetric_params,
)


@dataclass(frozen=True)
class QATSettings:
    """Rounding configuration for one QAT run."""

    weight_bits: int = 8
    activation_bits: int = 8
    per_channel_weights: bool = True

    def __post_init__(self) -> None:
        if self.weight_bits not in (4, 8):
            raise ValueError("weight_bits must be 4 or 8")
        if self.activation_bits not in (4, 8):
            raise ValueError("activation_bits must be 4 or 8")


def _bounds(bits: int) -> tuple[int, int]:
    if bits == 8:
        return -127, 127
    if bits == 4:
        return -7, 7
    raise ValueError("bits must be 4 or 8")


def _is_quantizable(layer: Layer) -> bool:
    return isinstance(layer, (Conv2D, DepthwiseConv2D, Dense))


def activation_quant_params(
    model: Sequential,
    calibration_x: np.ndarray,
    *,
    bits: int = 8,
    batch_size: int = 64,
) -> list[QuantParams]:
    """Build one symmetric per-tensor activation mapping per layer input.

    The range is the largest absolute activation observed over the calibration
    set, matching the ``minmax`` calibration used by the PTQ comparison. A
    constant activation gets scale 1.0 and zero point 0.
    """
    qmin, qmax = _bounds(bits)
    collected = collect_layer_inputs(model, calibration_x, batch_size=batch_size)
    params: list[QuantParams] = []
    for samples in collected:
        maximum = float(np.max(np.abs(samples))) if samples.size else 0.0
        scale = maximum / qmax if maximum > 0.0 else 1.0
        params.append(
            QuantParams(
                scale=scale,
                zero_point=0,
                qmin=qmin,
                qmax=qmax,
                symmetric=True,
            )
        )
    return params


def fake_quantize_values(values: np.ndarray, params: QuantParams) -> np.ndarray:
    """Quantise and dequantise a tensor with the supplied mapping."""
    return params.dequantize(params.quantize(values)).astype(np.float32)


@contextmanager
def fake_quantized_weights(
    model: Sequential,
    settings: QATSettings,
) -> Iterator[list[dict]]:
    """Temporarily replace weights with fake-quantised values.

    The latent weights are restored when the context exits, so an optimiser can
    update the full-precision parameters after the backward pass. The yielded
    records describe the rounding error, which is useful for diagnostics.
    """
    qmin, qmax = _bounds(settings.weight_bits)
    originals: dict[int, np.ndarray] = {}
    records: list[dict] = []
    for index, layer in enumerate(model.layers):
        if not _is_quantizable(layer):
            continue
        weight = layer.params["weight"]
        axis = 0 if settings.per_channel_weights else None
        params = symmetric_params(weight, qmin=qmin, qmax=qmax, axis=axis)
        reconstructed = fake_quantize_values(weight, params)
        originals[index] = weight
        layer.params["weight"] = reconstructed
        records.append(
            {
                "layer_index": index,
                "layer": layer.name,
                "weight_mae": float(np.mean(np.abs(reconstructed - weight))),
                "weight_max_abs": float(np.max(np.abs(reconstructed - weight))),
            }
        )
    try:
        yield records
    finally:
        for index, original in originals.items():
            model.layers[index].params["weight"] = original


def qat_forward(
    model: Sequential,
    x: np.ndarray,
    activation_params: list[QuantParams],
) -> np.ndarray:
    """Forward pass with fake-quantised activations at every layer input.

    The quantiser has identity backward, which is the STE. Because the
    quantisation happens outside the layer, ``model.backward`` naturally passes
    the gradient through it.
    """
    if len(activation_params) != len(model.layers):
        raise ValueError("one activation parameter set is required per layer")
    current = np.asarray(x, dtype=np.float32)
    for index, layer in enumerate(model.layers):
        current = fake_quantize_values(current, activation_params[index])
        current = layer.forward(current)
    return current


def evaluate_qat(
    model: Sequential,
    x: np.ndarray,
    activation_params: list[QuantParams],
    settings: QATSettings,
    *,
    batch_size: int = 128,
) -> np.ndarray:
    """Evaluate with fake-quantised weights and activations.

    The latent weights are not modified. This is the same numerical path the
    deployable model will use after :func:`deploy_qat_model`.
    """
    if len(x) == 0:
        raise ValueError("evaluation set must not be empty")
    outputs = []
    for start in range(0, len(x), batch_size):
        batch = x[start : start + batch_size]
        with fake_quantized_weights(model, settings):
            outputs.append(qat_forward(model, batch, activation_params))
    return np.concatenate(outputs, axis=0)


def train_qat(
    model: Sequential,
    x_train: np.ndarray,
    y_train: np.ndarray,
    activation_params: list[QuantParams],
    *,
    settings: QATSettings | None = None,
    epochs: int = 30,
    batch_size: int = 16,
    learning_rate: float = 1e-3,
    weight_decay: float = 0.0,
    seed: int = 42,
    optimizer: object | None = None,
    x_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    verbose: bool = False,
) -> dict:
    """Fine-tune ``model`` with fake quantisation and the STE.

    The optimiser updates latent weights; the forward and backward passes see
    fake-quantised weights and activations. Training is deterministic for a
    given seed, data and initial parameters.
    """
    settings = settings or QATSettings()
    if len(x_train) != len(y_train):
        raise ValueError("x_train and y_train must have the same length")
    if len(x_train) == 0:
        raise ValueError("training set must not be empty")
    if len(activation_params) != len(model.layers):
        raise ValueError("one activation parameter set is required per layer")
    if epochs < 1:
        raise ValueError("epochs must be >= 1")
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")

    rng = np.random.default_rng(seed)
    optimiser = optimizer or Adam(
        learning_rate=learning_rate, weight_decay=weight_decay
    )
    history: dict[str, list[float]] = {"loss": [], "train_accuracy": []}
    if x_val is not None and y_val is not None:
        history["val_accuracy"] = []

    n = len(x_train)
    for epoch in range(epochs):
        order = rng.permutation(n)
        epoch_losses: list[float] = []
        for start in range(0, n, batch_size):
            indices = order[start : start + batch_size]
            with fake_quantized_weights(model, settings):
                logits = qat_forward(
                    model, x_train[indices], activation_params
                )
                loss, gradient = cross_entropy(logits, y_train[indices])
                model.backward(gradient)
            optimiser.update(model.parameters, model.gradients)
            epoch_losses.append(loss)

        history["loss"].append(float(np.mean(epoch_losses)))
        train_logits = evaluate_qat(
            model, x_train, activation_params, settings, batch_size=256
        )
        history["train_accuracy"].append(accuracy(train_logits, y_train))
        if x_val is not None and y_val is not None:
            val_logits = evaluate_qat(
                model, x_val, activation_params, settings, batch_size=256
            )
            history["val_accuracy"].append(accuracy(val_logits, y_val))
        if verbose and (epoch == 0 or (epoch + 1) % 10 == 0 or epoch == epochs - 1):
            message = (
                f"epoch {epoch + 1:>3}/{epochs} loss={history['loss'][-1]:.4f} "
                f"train_acc={history['train_accuracy'][-1]:.3f}"
            )
            if "val_accuracy" in history:
                message += f" val_acc={history['val_accuracy'][-1]:.3f}"
            print(message)
    return history


def deploy_qat_model(model: Sequential, settings: QATSettings) -> Sequential:
    """Return a copy whose weights are fake-quantised for deployment.

    This is the model to store and evaluate. The QAT training model keeps
    latent full-precision weights so that the optimiser can continue; the
    deployment model has the rounded weights that will actually run.
    """
    deployed = model.copy()
    quantize_weights_(
        deployed,
        bits=settings.weight_bits,
        per_channel=settings.per_channel_weights,
    )
    return deployed
