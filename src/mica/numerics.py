"""Numerical correctness primitives: summation, rounding, saturation and parity.

These helpers exist so numerical claims can be checked rather than asserted:

* three summation orders (naive, pairwise, compensated) with explicit float32
  rounding at every step;
* rounding modes and integer saturation/wrap behaviour;
* int8 dot products with an explicit int32 overflow check;
* a layer-by-layer float-versus-fake-quantised comparison of a real model.

The reference for error measurement is always float64 arithmetic on the same
inputs, never a different dataset.
"""

from __future__ import annotations

import numpy as np

from .nn.model import Sequential
from .quantization import QuantParams, quantization_error, quantize_weights_, symmetric_params


def dot_naive(a: np.ndarray, b: np.ndarray) -> float:
    """Sequential float32 accumulation in the given order."""
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("inputs must be 1-D and the same shape")
    accumulator = np.float32(0.0)
    for x, y in zip(a, b, strict=True):
        accumulator = np.float32(accumulator + np.float32(x * y))
    return float(accumulator)


def _pairwise(a: np.ndarray, b: np.ndarray) -> np.float32:
    size = a.size
    if size <= 8:
        accumulator = np.float32(0.0)
        for x, y in zip(a, b, strict=True):
            accumulator = np.float32(accumulator + np.float32(x * y))
        return accumulator
    middle = size // 2
    return np.float32(
        _pairwise(a[:middle], b[:middle]) + _pairwise(a[middle:], b[middle:])
    )


def dot_pairwise(a: np.ndarray, b: np.ndarray) -> float:
    """Recursive pairwise float32 summation, which limits error growth."""
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("inputs must be 1-D and the same shape")
    return float(_pairwise(a, b))


def dot_kahan(a: np.ndarray, b: np.ndarray) -> float:
    """Neumaier-compensated float32 accumulation."""
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("inputs must be 1-D and the same shape")
    total = np.float32(0.0)
    compensation = np.float32(0.0)
    for x, y in zip(a, b, strict=True):
        product = np.float32(x * y)
        adjusted = np.float32(product - compensation)
        new_total = np.float32(total + adjusted)
        compensation = np.float32(np.float32(new_total - total) - adjusted)
        total = new_total
    return float(total)


def dot_reference(a: np.ndarray, b: np.ndarray) -> float:
    """Float64 dot product of the float32 inputs, used as the error reference."""
    return float(
        np.dot(
            np.asarray(a, dtype=np.float32).astype(np.float64),
            np.asarray(b, dtype=np.float32).astype(np.float64),
        )
    )


def round_half_away_from_zero(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    return np.where(values >= 0.0, np.floor(values + 0.5), np.ceil(values - 0.5))


def round_half_to_even(values: np.ndarray) -> np.ndarray:
    return np.rint(np.asarray(values, dtype=np.float64))


def round_toward_zero(values: np.ndarray) -> np.ndarray:
    return np.trunc(np.asarray(values, dtype=np.float64))


def round_floor(values: np.ndarray) -> np.ndarray:
    return np.floor(np.asarray(values, dtype=np.float64))


def saturate_int8(values: np.ndarray) -> np.ndarray:
    """Clamp to the signed int8 range."""
    return np.clip(np.asarray(values), -128, 127).astype(np.int8)


def wrap_int8(values: np.ndarray) -> np.ndarray:
    """Two's-complement wrap to int8, the alternative to saturation."""
    return (np.asarray(values, dtype=np.int64) & 0xFF).astype(np.uint8).astype(np.int8)


def int8_dot_accumulate(qx: np.ndarray, qw: np.ndarray) -> dict:
    """Integer dot product with an explicit 32-bit overflow check.

    Products are int16-safe (two int8 values), but the sum is accumulated in
    int64 so overflow can be detected before the result is narrowed to int32.
    """
    qx = np.asarray(qx, dtype=np.int64)
    qw = np.asarray(qw, dtype=np.int64)
    if qx.shape != qw.shape or qx.ndim != 1:
        raise ValueError("inputs must be 1-D and the same shape")
    if np.any(np.abs(qx) > 127) or np.any(np.abs(qw) > 127):
        raise ValueError("inputs must be int8 values")
    accumulator = int(np.sum(qx * qw))
    minimum, maximum = np.iinfo(np.int32).min, np.iinfo(np.int32).max
    return {
        "accumulator": accumulator,
        "overflow_int32": bool(accumulator < minimum or accumulator > maximum),
        "int32_value": int(np.int32(np.clip(accumulator, minimum, maximum))),
        "terms": int(qx.size),
    }


def int32_overflow_length(max_product: int = 127 * 127) -> int:
    """Shortest dot length whose worst-case accumulator exceeds int32."""
    if max_product <= 0:
        raise ValueError("max_product must be positive")
    return int(np.floor(np.iinfo(np.int32).max / max_product)) + 1


def _calibration_ranges(model: Sequential, calibration_x: np.ndarray) -> list[dict[str, float]]:
    minimum: list[float | None] = [None] * len(model.layers)
    maximum: list[float | None] = [None] * len(model.layers)
    current = calibration_x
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


def _activation_params(ranges: list[dict[str, float]]) -> list[QuantParams]:
    params = []
    for entry in ranges:
        low, high = entry["min"], entry["max"]
        if high == low:
            params.append(QuantParams(scale=1.0, zero_point=0))
        else:
            max_abs = max(abs(low), abs(high))
            params.append(
                QuantParams(scale=max_abs / 127.0, zero_point=0, symmetric=True)
            )
    return params


def quantization_parity(
    model: Sequential,
    calibration_x: np.ndarray,
    evaluation_x: np.ndarray,
    *,
    bits: int = 8,
    per_channel_weights: bool = False,
) -> dict:
    """Compare float and fake-quantised forward passes layer by layer.

    Weights are quantised then dequantised, and every layer input is quantised
    then dequantised. Arithmetic stays in float, so this measures quantisation
    error, not integer-kernel speed. Returned records use the float64 reference
    for each layer output.
    """
    if bits not in (8, 4):
        raise ValueError("bits must be 8 or 4")
    if len(calibration_x) == 0 or len(evaluation_x) == 0:
        raise ValueError("calibration and evaluation sets must not be empty")

    ranges = _calibration_ranges(model, calibration_x)
    activation_params = _activation_params(ranges)

    float_model = model.copy()
    quantized_model = model.copy()
    weight_records = quantize_weights_(
        quantized_model, bits=bits, per_channel=per_channel_weights
    )

    float_outputs = []
    current = np.asarray(evaluation_x, dtype=np.float32)
    for layer in float_model.layers:
        current = layer.forward(current)
        float_outputs.append(current)

    quantized_outputs = []
    current = np.asarray(evaluation_x, dtype=np.float32)
    for index, layer in enumerate(quantized_model.layers):
        params = activation_params[index]
        current = params.dequantize(params.quantize(current)).astype(np.float32)
        current = layer.forward(current)
        quantized_outputs.append(current)

    records = []
    for index, (float_output, quantized_output) in enumerate(
        zip(float_outputs, quantized_outputs, strict=True)
    ):
        error = quantization_error(float_output, quantized_output)
        records.append(
            {
                "layer_index": index,
                "layer": model.layers[index].name,
                "output_shape": list(np.asarray(float_output).shape),
                "mae": error["mae"],
                "rmse": error["rmse"],
                "max_abs": error["max_abs"],
                "relative_rmse": error["relative_rmse"],
                "snr_db": error["snr_db"],
                "cosine_similarity": error["cosine_similarity"],
                "input_min": ranges[index]["min"],
                "input_max": ranges[index]["max"],
                "activation_scale": float(np.asarray(activation_params[index].scale)),
            }
        )

    float_logits = np.asarray(float_outputs[-1])
    quantized_logits = np.asarray(quantized_outputs[-1])
    agreement = float(np.mean(np.argmax(float_logits, axis=1) == np.argmax(quantized_logits, axis=1)))
    return {
        "float_logits": float_logits,
        "quantized_logits": quantized_logits,
        "layer_records": records,
        "weight_records": weight_records,
        "logit_agreement": agreement,
        "logit_error": quantization_error(float_logits, quantized_logits),
        "activation_params": activation_params,
        "weight_bits": bits,
        "per_channel_weights": per_channel_weights,
    }
