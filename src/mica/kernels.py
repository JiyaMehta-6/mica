"""Reference kernel implementations used by optimisation experiments.

These are intentionally small and inspectable. They are not production kernels:
the direct convolution is a loop nest, the im2col path uses NumPy matrix
multiplication, and the fixed-point routines make the rounding and saturation
rules explicit. The point is to compare algorithms and arithmetic on the same
host, not to claim MCU performance.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .nn.layers import _im2col


def conv2d_direct(
    x: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray,
    *,
    padding: int = 0,
    stride: int = 1,
) -> np.ndarray:
    """Direct convolution with an explicit output-position loop."""
    n, _, h, w = x.shape
    out_channels, _, kh, kw = weight.shape
    padded = np.pad(x, ((0, 0), (0, 0), (padding, padding), (padding, padding)))
    oh = (h + 2 * padding - kh) // stride + 1
    ow = (w + 2 * padding - kw) // stride + 1
    output = np.zeros((n, out_channels, oh, ow), dtype=np.float32)
    for batch in range(n):
        for channel in range(out_channels):
            for row in range(oh):
                for column in range(ow):
                    patch = padded[
                        batch,
                        :,
                        row * stride : row * stride + kh,
                        column * stride : column * stride + kw,
                    ]
                    output[batch, channel, row, column] = (
                        np.sum(patch * weight[channel], dtype=np.float32)
                        + bias[channel]
                    )
    return output


def conv2d_im2col(
    x: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray,
    *,
    padding: int = 0,
    stride: int = 1,
) -> np.ndarray:
    """Lower the input to a patch matrix and multiply by the weight matrix."""
    columns, shape = _im2col(x, (weight.shape[2], weight.shape[3]), padding, stride)
    n, _, oh, ow = shape
    flat_weight = weight.reshape(weight.shape[0], -1)
    output = columns @ flat_weight.T + bias
    return output.reshape(n, oh, ow, weight.shape[0]).transpose(0, 3, 1, 2)


def conv_output_bytes(shape: tuple[int, int, int, int], itemsize: int = 4) -> int:
    return int(np.prod(shape) * itemsize)


def im2col_workspace_bytes(
    x: np.ndarray, kernel: tuple[int, int], *, padding: int = 0, stride: int = 1
) -> int:
    """Return the size of the patch matrix without materialising it twice."""
    columns, _ = _im2col(x, kernel, padding, stride)
    return int(columns.nbytes)


def quantize_q15(values: np.ndarray) -> np.ndarray:
    """Symmetric Q1.15 quantization with saturation to the int16 range."""
    scaled = np.rint(np.asarray(values, dtype=np.float64) * 32768.0)
    return np.clip(scaled, -32768, 32767).astype(np.int16)


def dequantize_q15(values: np.ndarray) -> np.ndarray:
    return np.asarray(values, dtype=np.float32) / np.float32(32768.0)


def quantize_q31(values: np.ndarray) -> np.ndarray:
    """Symmetric Q1.31 quantization with saturation to the int32 range."""
    scaled = np.rint(np.asarray(values, dtype=np.float64) * 2147483648.0)
    return np.clip(scaled, -2147483648, 2147483647).astype(np.int32)


def dequantize_q31(values: np.ndarray) -> np.ndarray:
    return np.asarray(values, dtype=np.float64) / 2147483648.0


def _shift_round(values: np.ndarray, bits: int) -> np.ndarray:
    """Arithmetic right shift with round-half-up in the fixed-point domain."""
    return (values + (1 << (bits - 1))) >> bits


def matmul_q15(
    left: np.ndarray,
    right: np.ndarray,
    *,
    accumulator: str = "int64",
) -> dict[str, Any]:
    """Q1.15 matrix multiply with explicit rounding and saturation.

    ``accumulator='int32'`` reproduces the wrap-around of a 32-bit accumulator;
    ``int64`` is the safe reference. The number of wrapped elements is counted
    against the int64 result, so overflow is reported rather than hidden.
    """
    if left.dtype != np.int16 or right.dtype != np.int16:
        raise TypeError("Q1.15 inputs must be int16")
    if left.shape[1] != right.shape[0]:
        raise ValueError("inner dimensions must agree")

    dtype = np.int32 if accumulator == "int32" else np.int64
    product = left.astype(np.int64) @ right.astype(np.int64)
    reference = _shift_round(product, 15)
    reference = np.clip(reference, -32768, 32767)

    with np.errstate(over="ignore"):
        if dtype is np.int32:
            accumulated = np.zeros((left.shape[0], right.shape[1]), dtype=np.int32)
            for index in range(left.shape[1]):
                accumulated += (
                    left[:, index : index + 1].astype(np.int32)
                    * right[index].astype(np.int32)
                )
            widened = accumulated.astype(np.int64)
            overflowed = int(np.count_nonzero(widened != product))
        else:
            widened = product
            overflowed = 0

    shifted = _shift_round(widened, 15)
    saturated = int(np.count_nonzero((shifted < -32768) | (shifted > 32767)))
    result = np.clip(shifted, -32768, 32767).astype(np.int16)
    return {
        "result": result,
        "overflowed_elements": overflowed,
        "saturated_elements": saturated,
        "reference": reference.astype(np.int16),
    }


def matmul_q31(left: np.ndarray, right: np.ndarray) -> dict[str, Any]:
    """Q1.31 matrix multiply accumulated in int64, saturated to int32."""
    if left.dtype != np.int32 or right.dtype != np.int32:
        raise TypeError("Q1.31 inputs must be int32")
    if left.shape[1] != right.shape[0]:
        raise ValueError("inner dimensions must agree")

    accumulated = left.astype(np.int64) @ right.astype(np.int64)
    shifted = _shift_round(accumulated, 31)
    saturated = int(
        np.count_nonzero(
            (shifted < -2147483648) | (shifted > 2147483647)
        )
    )
    result = np.clip(shifted, -2147483648, 2147483647).astype(np.int32)
    return {"result": result, "saturated_elements": saturated}


def conv_relu_unfused(
    x: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray,
    *,
    padding: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Convolution followed by a separate ReLU that allocates a new tensor."""
    conv = conv2d_im2col(x, weight, bias, padding=padding)
    activated = np.maximum(conv, 0)
    return activated, conv


def conv_relu_fused(
    x: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray,
    *,
    padding: int = 0,
) -> np.ndarray:
    """Convolution whose output buffer is activated in place.

    This models the allocation saving of a fused kernel. It does not model
    register-level activation before the store, which would remove one more
    memory pass.
    """
    conv = conv2d_im2col(x, weight, bias, padding=padding)
    np.maximum(conv, 0, out=conv)
    return conv
