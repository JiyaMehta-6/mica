"""Affine quantisation implemented from first principles.

The module deliberately avoids framework quantisation APIs so the arithmetic
is inspectable:

    q = clamp(round_half_away_from_zero(x / s) + z, q_min, q_max)
    x_hat = s * (q - z)

Both per-tensor and per-channel weight quantisation are supported. Activation
quantisation is per-tensor, which is the common microcontroller deployment
choice because per-channel activation scales complicate kernels.

Fake quantisation (quantise then dequantise) measures the numerical error
without claiming a speed-up. Integer accumulation is demonstrated separately by
:func:`integer_dense_forward`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from .nn.layers import Conv2D, Dense, DepthwiseConv2D, Layer
from .nn.model import Sequential


def round_half_away_from_zero(values: np.ndarray) -> np.ndarray:
    """Round to nearest, ties away from zero (the common embedded convention)."""
    values = np.asarray(values)
    return np.where(values >= 0, np.floor(values + 0.5), np.ceil(values - 0.5))


@dataclass(frozen=True)
class QuantParams:
    """Affine quantisation parameters for one tensor or channel axis."""

    scale: np.ndarray | float
    zero_point: np.ndarray | int
    qmin: int = -128
    qmax: int = 127
    axis: int | None = None
    symmetric: bool = False

    def __post_init__(self) -> None:
        if self.qmin >= self.qmax:
            raise ValueError("qmin must be < qmax")
        scales = np.asarray(self.scale, dtype=np.float64)
        if np.any(scales <= 0) or not np.all(np.isfinite(scales)):
            raise ValueError("scale must be finite and positive")
        zero_points = np.asarray(self.zero_point)
        if np.any(zero_points < self.qmin) or np.any(zero_points > self.qmax):
            raise ValueError("zero_point must lie within [qmin, qmax]")
        if self.symmetric and np.any(zero_points != 0):
            raise ValueError("symmetric quantisation requires zero_point == 0")

    @property
    def bits(self) -> int:
        return int(np.ceil(np.log2(self.qmax - self.qmin + 1)))

    def _reshape(self, ndim: int) -> tuple[float | np.ndarray, ...]:
        scale = np.asarray(self.scale)
        zero = np.asarray(self.zero_point)
        if self.axis is None or scale.ndim == 0:
            return float(scale), int(zero)
        shape = [1] * ndim
        shape[self.axis] = scale.size
        return scale.reshape(shape), zero.reshape(shape)

    def quantize(self, values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=np.float64)
        scale, zero = self._reshape(values.ndim)
        quantized = round_half_away_from_zero(values / scale + zero)
        quantized = np.clip(quantized, self.qmin, self.qmax)
        dtype = np.int8 if self.qmin >= -128 and self.qmax <= 127 else np.int32
        return quantized.astype(dtype)

    def dequantize(self, quantized: np.ndarray) -> np.ndarray:
        scale, zero = self._reshape(np.asarray(quantized).ndim)
        return (np.asarray(quantized, dtype=np.float64) - zero) * scale


def asymmetric_params(
    values: np.ndarray,
    *,
    qmin: int = -128,
    qmax: int = 127,
) -> QuantParams:
    """Choose an asymmetric affine mapping from the observed range."""
    values = np.asarray(values, dtype=np.float64)
    minimum = float(np.min(values))
    maximum = float(np.max(values))
    if minimum == maximum:
        return QuantParams(scale=1.0, zero_point=max(qmin, min(qmax, 0)), qmin=qmin, qmax=qmax)
    scale = (maximum - minimum) / float(qmax - qmin)
    zero_point = int(round(qmin - minimum / scale))
    zero_point = max(qmin, min(qmax, zero_point))
    return QuantParams(scale=scale, zero_point=zero_point, qmin=qmin, qmax=qmax)


def symmetric_params(
    values: np.ndarray,
    *,
    qmin: int = -127,
    qmax: int = 127,
    axis: int | None = None,
) -> QuantParams:
    """Choose a symmetric mapping with zero point fixed at zero.

    ``qmin=-127`` keeps the representable range symmetric. It gives up the
    extra negative code of int8 in exchange for simple arithmetic and no
    zero-point correction.
    """
    values = np.asarray(values, dtype=np.float64)
    if axis is None:
        max_abs = float(np.max(np.abs(values)))
        scale = max_abs / qmax if max_abs > 0 else 1.0
        return QuantParams(scale=scale, zero_point=0, qmin=qmin, qmax=qmax, symmetric=True)

    if values.ndim == 0:
        raise ValueError("per-channel quantisation requires an array")
    if not 0 <= axis < values.ndim:
        raise ValueError(f"axis {axis} out of range for shape {values.shape}")
    reduce_axes = tuple(index for index in range(values.ndim) if index != axis)
    max_abs = np.max(np.abs(values), axis=reduce_axes)
    scale = np.where(max_abs > 0, max_abs / qmax, 1.0)
    return QuantParams(
        scale=scale,
        zero_point=np.zeros_like(scale, dtype=np.int32),
        qmin=qmin,
        qmax=qmax,
        axis=axis,
        symmetric=True,
    )


def quantization_error(reference: np.ndarray, reconstructed: np.ndarray) -> dict[str, float]:
    """Error statistics between a float tensor and its dequantised version."""
    reference = np.asarray(reference, dtype=np.float64)
    reconstructed = np.asarray(reconstructed, dtype=np.float64)
    if reference.shape != reconstructed.shape:
        raise ValueError("reference and reconstruction must have the same shape")
    difference = reconstructed - reference
    absolute = np.abs(difference)
    reference_energy = float(np.sqrt(np.sum(reference * reference)))
    error_energy = float(np.sqrt(np.sum(difference * difference)))
    denominator = float(np.mean(np.abs(reference))) + 1e-12
    cosine_denominator = float(
        np.linalg.norm(reference) * np.linalg.norm(reconstructed)
    ) + 1e-12
    return {
        "mae": float(np.mean(absolute)),
        "rmse": float(np.sqrt(np.mean(difference * difference))),
        "max_abs": float(np.max(absolute)) if absolute.size else 0.0,
        "relative_mae": float(np.mean(absolute) / denominator),
        "relative_rmse": error_energy / (reference_energy + 1e-12),
        "cosine_similarity": float(np.sum(reference * reconstructed) / cosine_denominator),
        "snr_db": float(20.0 * np.log10((reference_energy + 1e-12) / (error_energy + 1e-12))),
    }


def fake_quantize(
    values: np.ndarray,
    *,
    bits: int = 8,
    symmetric: bool = True,
    axis: int | None = None,
) -> tuple[np.ndarray, QuantParams]:
    """Quantise and immediately dequantise a tensor."""
    if bits == 8:
        qmin, qmax = (-127, 127) if symmetric else (-128, 127)
    elif bits == 4:
        qmin, qmax = (-7, 7) if symmetric else (-8, 7)
    else:
        raise ValueError("bits must be 8 or 4")
    params = (
        symmetric_params(values, qmin=qmin, qmax=qmax, axis=axis)
        if symmetric
        else asymmetric_params(values, qmin=qmin, qmax=qmax)
    )
    return params.dequantize(params.quantize(values)), params


def _is_quantizable(layer: Layer) -> bool:
    return isinstance(layer, (Conv2D, DepthwiseConv2D, Dense))


def _weight_axis(layer: Layer) -> int:
    # Conv/depthwise/dense weights all have output channels on axis 0.
    return 0


def _calibration_ranges(
    model: Sequential,
    calibration_x: np.ndarray,
    *,
    batch_size: int = 64,
) -> list[dict[str, float]]:
    """Collect per-layer input min/max over a calibration set."""
    minimum: list[float | None] = [None] * len(model.layers)
    maximum: list[float | None] = [None] * len(model.layers)

    for start in range(0, len(calibration_x), batch_size):
        batch = calibration_x[start : start + batch_size]
        current = batch
        for index, layer in enumerate(model.layers):
            low = float(np.min(current))
            high = float(np.max(current))
            minimum[index] = low if minimum[index] is None else min(minimum[index], low)
            maximum[index] = high if maximum[index] is None else max(maximum[index], high)
            current = layer.forward(current)

    return [
        {"min": float(low), "max": float(high)}
        for low, high in zip(minimum, maximum, strict=True)
    ]


def quantize_weights_(
    model: Sequential,
    *,
    bits: int = 8,
    per_channel: bool = False,
) -> list[dict]:
    """Replace weights with their fake-quantised values, recording error."""
    if bits == 8:
        qmin, qmax = -127, 127
    elif bits == 4:
        qmin, qmax = -7, 7
    else:
        raise ValueError("bits must be 8 or 4")

    records = []
    for index, layer in enumerate(model.layers):
        if not _is_quantizable(layer):
            continue
        weight = layer.params["weight"]
        axis = _weight_axis(layer) if per_channel else None
        params = symmetric_params(weight, qmin=qmin, qmax=qmax, axis=axis)
        quantized = params.quantize(weight)
        reconstructed = params.dequantize(quantized).astype(np.float32)
        error = quantization_error(weight, reconstructed)
        layer.params["weight"] = reconstructed
        scales = np.asarray(params.scale)
        records.append(
            {
                "layer_index": index,
                "layer": layer.name,
                "shape": list(weight.shape),
                "per_channel": per_channel,
                "scale_count": int(scales.size),
                "weight_mae": error["mae"],
                "weight_rmse": error["rmse"],
                "weight_max_abs": error["max_abs"],
                "weight_relative_rmse": error["relative_rmse"],
                "weight_snr_db": error["snr_db"],
            }
        )
    return records


def _activation_params(
    ranges: Iterable[dict[str, float]],
) -> list[QuantParams]:
    params = []
    for entry in ranges:
        low, high = entry["min"], entry["max"]
        if high == low:
            # A constant activation: any scale works; use 1 and zero point 0.
            params.append(QuantParams(scale=1.0, zero_point=0))
        else:
            # Symmetric activation quantisation avoids a runtime zero-point
            # correction in the integer kernel.
            max_abs = max(abs(low), abs(high))
            params.append(QuantParams(scale=max_abs / 127.0, zero_point=0, symmetric=True))
    return params


def quantized_forward(
    model: Sequential,
    x: np.ndarray,
    activation_params: list[QuantParams],
    *,
    batch_size: int = 128,
) -> np.ndarray:
    """Forward pass with fake-quantised activations at every layer input."""
    if len(activation_params) != len(model.layers):
        raise ValueError("one activation parameter set is required per layer")
    outputs = []
    for start in range(0, len(x), batch_size):
        current = x[start : start + batch_size]
        for index, layer in enumerate(model.layers):
            params = activation_params[index]
            current = params.dequantize(params.quantize(current)).astype(np.float32)
            current = layer.forward(current)
        outputs.append(current)
    return np.concatenate(outputs, axis=0)


def simulate_ptq(
    model: Sequential,
    calibration_x: np.ndarray,
    evaluation_x: np.ndarray,
    *,
    bits: int = 8,
    per_channel_weights: bool = False,
    quantize_activations: bool = True,
) -> dict:
    """Post-training quantisation simulation.

    Weights and (optionally) activations are quantised then dequantised. The
    returned model contains fake-quantised weights, so a normal forward pass
    uses the quantisation error but float arithmetic. This is **not** an
    integer kernel benchmark.
    """
    if len(calibration_x) == 0 or len(evaluation_x) == 0:
        raise ValueError("calibration and evaluation sets must not be empty")

    ranges = _calibration_ranges(model, calibration_x)
    quantized_model = model.copy()
    weight_records = quantize_weights_(
        quantized_model, bits=bits, per_channel=per_channel_weights
    )

    if quantize_activations:
        activation_params = _activation_params(ranges)
        logits = quantized_forward(quantized_model, evaluation_x, activation_params)
        activation_records = []
        for index, params in enumerate(activation_params):
            activation_records.append(
                {
                    "layer_index": index,
                    "layer": model.layers[index].name,
                    "scale": float(np.asarray(params.scale)),
                    "zero_point": int(np.asarray(params.zero_point)),
                    "observed_min": ranges[index]["min"],
                    "observed_max": ranges[index]["max"],
                }
            )
    else:
        logits = quantized_model.forward(evaluation_x, cache=False)
        activation_records = []

    return {
        "model": quantized_model,
        "logits": logits,
        "weight_records": weight_records,
        "activation_records": activation_records,
        "bits": bits,
        "per_channel_weights": per_channel_weights,
        "activations_quantized": quantize_activations,
    }


def collect_layer_inputs(
    model: Sequential,
    x: np.ndarray,
    *,
    batch_size: int = 64,
) -> list[np.ndarray]:
    """Collect each layer's input activations over a calibration set.

    The returned list has one entry per layer. Each entry stacks the layer
    inputs for every supplied sample, which is small for the reference model but
    can be large for real networks; callers should cap the calibration set.
    """
    if len(x) == 0:
        raise ValueError("calibration set must not be empty")
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    collected: list[list[np.ndarray]] = [[] for _ in model.layers]
    for start in range(0, len(x), batch_size):
        current = np.asarray(x[start : start + batch_size], dtype=np.float32)
        for index, layer in enumerate(model.layers):
            collected[index].append(np.asarray(current, dtype=np.float32))
            current = layer.forward(current)
    return [np.concatenate(parts, axis=0) for parts in collected]


def _clip_threshold(samples: np.ndarray, method: str, percentile: float) -> float:
    absolute = np.abs(np.asarray(samples, dtype=np.float64)).ravel()
    if absolute.size == 0:
        raise ValueError("activation samples must not be empty")
    maximum = float(np.max(absolute))
    if maximum == 0.0:
        return 0.0
    if method == "minmax":
        return maximum
    if method == "percentile":
        if not 0.0 < percentile <= 100.0:
            raise ValueError("percentile must lie in (0, 100]")
        return float(np.percentile(absolute, percentile))
    raise ValueError(f"unknown clipping method {method!r}")


def _mse_optimal_threshold(
    samples: np.ndarray,
    maximum: float,
    *,
    fractions: int = 101,
) -> tuple[float, float]:
    values = np.asarray(samples, dtype=np.float64)
    best_threshold = maximum
    best_mse = float("inf")
    for fraction in np.linspace(0.5, 1.0, int(fractions)):
        threshold = max(maximum * float(fraction), 1e-12)
        params = QuantParams(scale=threshold / 127.0, zero_point=0, symmetric=True)
        rebuilt = params.dequantize(params.quantize(values))
        mse = float(np.mean((rebuilt - values) ** 2))
        if mse < best_mse:
            best_mse = mse
            best_threshold = threshold
    return best_threshold, best_mse


def activation_params(
    samples: np.ndarray,
    *,
    method: str = "minmax",
    percentile: float = 99.9,
    mse_fractions: int = 101,
) -> tuple[QuantParams, dict]:
    """Choose a symmetric INT8 activation mapping from calibration samples.

    Methods:

    * ``minmax`` — scale to the largest absolute value;
    * ``percentile`` — scale to an absolute percentile, clipping the tail;
    * ``mse`` — search a clipping fraction that minimises reconstruction MSE.

    All methods use a symmetric range with zero point zero, matching the
    per-tensor activation choice used by the rest of the module.
    """
    values = np.asarray(samples, dtype=np.float64)
    if values.size == 0:
        raise ValueError("activation samples must not be empty")
    maximum = float(np.max(np.abs(values)))
    clipping = 0.0
    mse = 0.0
    if maximum == 0.0:
        params = QuantParams(scale=1.0, zero_point=0, symmetric=True)
        threshold = 0.0
    elif method == "mse":
        if mse_fractions < 3:
            raise ValueError("mse_fractions must be >= 3")
        threshold, mse = _mse_optimal_threshold(
            values, maximum, fractions=mse_fractions
        )
        params = QuantParams(scale=threshold / 127.0, zero_point=0, symmetric=True)
        clipping = float(np.mean(np.abs(values) > threshold))
    else:
        threshold = _clip_threshold(values, method, percentile)
        params = QuantParams(scale=threshold / 127.0, zero_point=0, symmetric=True)
        clipping = float(np.mean(np.abs(values) > threshold))
        rebuilt = params.dequantize(params.quantize(values))
        mse = float(np.mean((rebuilt - values) ** 2))
    return params, {
        "method": method,
        "max_abs": maximum,
        "threshold": float(threshold),
        "scale": float(np.asarray(params.scale)),
        "clipping_fraction": clipping,
        "mse": mse,
    }


def integer_dense_forward(
    x: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray,
    *,
    activation_bits: int = 8,
    weight_bits: int = 8,
) -> dict:
    """Dense layer using int32 accumulation and explicit requantisation.

    Inputs and weights are quantised symmetrically. The int32 product is
    accumulated in integers, then scaled back with a single float multiplier.
    This models the essential integer-arithmetic structure; bias is applied in
    float for clarity.
    """
    if activation_bits != 8 or weight_bits != 8:
        raise ValueError("this reference path supports int8 activations and weights")
    x = np.asarray(x, dtype=np.float64)
    weight = np.asarray(weight, dtype=np.float64)
    bias = np.asarray(bias, dtype=np.float64)

    activation_params = symmetric_params(x, qmin=-127, qmax=127, axis=None)
    weight_params = symmetric_params(weight, qmin=-127, qmax=127, axis=0)
    q_x = activation_params.quantize(x).astype(np.int32)
    q_w = weight_params.quantize(weight).astype(np.int32)
    accumulator64 = q_x.astype(np.int64) @ q_w.T.astype(np.int64)
    if np.any(accumulator64 > np.iinfo(np.int32).max) or np.any(
        accumulator64 < np.iinfo(np.int32).min
    ):
        raise OverflowError("int32 accumulator overflow")
    accumulator = accumulator64.astype(np.int32)
    multiplier = float(activation_params.scale) * np.asarray(weight_params.scale)
    output = accumulator.astype(np.float64) * multiplier + bias
    return {
        "output": output,
        "accumulator": accumulator,
        "activation_scale": float(activation_params.scale),
        "weight_scale": np.asarray(weight_params.scale),
        "multiplier": multiplier,
    }
