"""Layer implementations with explicit forward and backward passes."""

from __future__ import annotations

from typing import Any

import numpy as np


def _pair(value: int | tuple[int, int]) -> tuple[int, int]:
    if isinstance(value, tuple):
        return value
    return value, value


def _im2col(
    x: np.ndarray,
    kernel: tuple[int, int],
    padding: int,
    stride: int,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Lower a 2-D convolution input to a patch matrix.

    Returns ``(columns, (n, c, oh, ow))`` where ``columns`` has shape
    ``(n*oh*ow, c*kh*kw)``. Uses a strided view, then a copy on reshape; the
    result is contiguous.
    """
    n, c, h, w = x.shape
    kh, kw = kernel
    padded = np.pad(
        x, ((0, 0), (0, 0), (padding, padding), (padding, padding))
    )
    windows = np.lib.stride_tricks.sliding_window_view(padded, (kh, kw), axis=(2, 3))
    if stride > 1:
        windows = windows[:, :, ::stride, ::stride, :, :]
    oh, ow = windows.shape[2], windows.shape[3]
    columns = windows.transpose(0, 2, 3, 1, 4, 5).reshape(n * oh * ow, c * kh * kw)
    return np.ascontiguousarray(columns, dtype=x.dtype), (n, c, oh, ow)


def _col2im(
    columns: np.ndarray,
    input_shape: tuple[int, int, int, int],
    kernel: tuple[int, int],
    padding: int,
    stride: int,
) -> np.ndarray:
    """Adjoint of :func:`_im2col`."""
    n, c, h, w = input_shape
    kh, kw = kernel
    oh = (h + 2 * padding - kh) // stride + 1
    ow = (w + 2 * padding - kw) // stride + 1
    patches = columns.reshape(n, oh, ow, c, kh, kw)
    dx_padded = np.zeros(
        (n, c, h + 2 * padding, w + 2 * padding), dtype=columns.dtype
    )
    for i in range(kh):
        for j in range(kw):
            dx_padded[:, :, i : i + oh * stride : stride, j : j + ow * stride : stride] += (
                patches[:, :, :, :, i, j].transpose(0, 3, 1, 2)
            )
    if padding:
        return dx_padded[:, :, padding:-padding, padding:-padding]
    return dx_padded


class Layer:
    """Base class. Layers own parameters and store what backward needs."""

    name: str = "layer"

    def __init__(self) -> None:
        self.params: dict[str, np.ndarray] = {}
        self.grads: dict[str, np.ndarray] = {}

    def forward(self, x: np.ndarray) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError

    def backward(self, dout: np.ndarray) -> np.ndarray:  # pragma: no cover
        raise NotImplementedError

    def output_shape(self, input_shape: tuple[int, ...]) -> tuple[int, ...]:
        raise NotImplementedError

    def macs(self, input_shape: tuple[int, ...]) -> int:
        return 0

    def parameter_count(self) -> int:
        return sum(int(value.size) for value in self.params.values())

    def __repr__(self) -> str:
        return self.name


class Conv2D(Layer):
    """Standard 2-D convolution, ``OIHW`` weights, optional zero padding."""

    name = "conv2d"

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int] = 3,
        *,
        stride: int = 1,
        padding: int = 0,
        rng: np.random.Generator | None = None,
        name: str | None = None,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel = _pair(kernel_size)
        self.stride = stride
        self.padding = padding
        if name is not None:
            self.name = name
        rng = rng or np.random.default_rng(0)
        fan_in = in_channels * self.kernel[0] * self.kernel[1]
        scale = np.sqrt(2.0 / fan_in)
        self.params["weight"] = (
            rng.normal(0.0, scale, size=(out_channels, in_channels, *self.kernel))
        ).astype(np.float32)
        self.params["bias"] = np.zeros(out_channels, dtype=np.float32)
        self.grads = {key: np.zeros_like(value) for key, value in self.params.items()}
        self._cache: tuple[np.ndarray, tuple[int, int, int, int]] | None = None

    def output_shape(self, input_shape: tuple[int, ...]) -> tuple[int, ...]:
        _, _, h, w = input_shape
        kh, kw = self.kernel
        oh = (h + 2 * self.padding - kh) // self.stride + 1
        ow = (w + 2 * self.padding - kw) // self.stride + 1
        return (input_shape[0], self.out_channels, oh, ow)

    def forward(self, x: np.ndarray) -> np.ndarray:
        columns, shape = _im2col(x, self.kernel, self.padding, self.stride)
        n, _, oh, ow = shape
        weight = self.params["weight"].reshape(self.out_channels, -1)
        output = columns @ weight.T + self.params["bias"]
        # Cache the *input* shape, not the output shape: _col2im needs it.
        self._cache = (columns, x.shape)
        return output.reshape(n, oh, ow, self.out_channels).transpose(0, 3, 1, 2)

    def backward(self, dout: np.ndarray) -> np.ndarray:
        if self._cache is None:
            raise RuntimeError("forward must be called before backward")
        columns, (n, c, h, w) = self._cache
        flattened = dout.transpose(0, 2, 3, 1).reshape(-1, self.out_channels)
        weight = self.params["weight"].reshape(self.out_channels, -1)
        self.grads["weight"] = (flattened.T @ columns).reshape(self.params["weight"].shape)
        self.grads["bias"] = flattened.sum(axis=0)
        dcolumns = flattened @ weight
        dx = _col2im(dcolumns, (n, c, h, w), self.kernel, self.padding, self.stride)
        self._cache = None
        return dx

    def macs(self, input_shape: tuple[int, ...]) -> int:
        _, _, h, w = input_shape
        kh, kw = self.kernel
        oh = (h + 2 * self.padding - kh) // self.stride + 1
        ow = (w + 2 * self.padding - kw) // self.stride + 1
        multiplications = oh * ow * self.out_channels * self.in_channels * kh * kw
        bias_additions = oh * ow * self.out_channels
        return int(multiplications + bias_additions)


class DepthwiseConv2D(Layer):
    """Depthwise convolution: one ``kh x kw`` filter per input channel."""

    name = "depthwise_conv2d"

    def __init__(
        self,
        channels: int,
        kernel_size: int | tuple[int, int] = 3,
        *,
        stride: int = 1,
        padding: int = 0,
        rng: np.random.Generator | None = None,
        name: str | None = None,
    ) -> None:
        super().__init__()
        self.channels = channels
        self.kernel = _pair(kernel_size)
        self.stride = stride
        self.padding = padding
        if name is not None:
            self.name = name
        rng = rng or np.random.default_rng(0)
        fan_in = self.kernel[0] * self.kernel[1]
        scale = np.sqrt(2.0 / fan_in)
        self.params["weight"] = (
            rng.normal(0.0, scale, size=(channels, *self.kernel))
        ).astype(np.float32)
        self.params["bias"] = np.zeros(channels, dtype=np.float32)
        self.grads = {key: np.zeros_like(value) for key, value in self.params.items()}
        self._cache: tuple[list[np.ndarray], tuple[int, int, int, int]] | None = None

    def output_shape(self, input_shape: tuple[int, ...]) -> tuple[int, ...]:
        n, c, h, w = input_shape
        if c != self.channels:
            raise ValueError(f"expected {self.channels} channels, got {c}")
        kh, kw = self.kernel
        oh = (h + 2 * self.padding - kh) // self.stride + 1
        ow = (w + 2 * self.padding - kw) // self.stride + 1
        return (n, c, oh, ow)

    def forward(self, x: np.ndarray) -> np.ndarray:
        n, c, h, w = x.shape
        if c != self.channels:
            raise ValueError(f"expected {self.channels} channels, got {c}")
        kh, kw = self.kernel
        oh = (h + 2 * self.padding - kh) // self.stride + 1
        ow = (w + 2 * self.padding - kw) // self.stride + 1
        outputs = np.empty((n, c, oh, ow), dtype=x.dtype)
        cache: list[np.ndarray] = []
        for channel in range(c):
            columns, _ = _im2col(
                x[:, channel : channel + 1], self.kernel, self.padding, self.stride
            )
            cache.append(columns)
            kernel_vector = self.params["weight"][channel].reshape(-1)
            outputs[:, channel] = (columns @ kernel_vector).reshape(n, oh, ow)
            outputs[:, channel] += self.params["bias"][channel]
        self._cache = (cache, (n, c, h, w))
        return outputs

    def backward(self, dout: np.ndarray) -> np.ndarray:
        if self._cache is None:
            raise RuntimeError("forward must be called before backward")
        columns_list, (n, c, h, w) = self._cache
        kh, kw = self.kernel
        oh = (h + 2 * self.padding - kh) // self.stride + 1
        ow = (w + 2 * self.padding - kw) // self.stride + 1
        dx = np.zeros((n, c, h, w), dtype=dout.dtype)
        dweight = np.empty_like(self.params["weight"])
        dbias = np.empty(c, dtype=dout.dtype)
        for channel in range(c):
            dout_channel = dout[:, channel].reshape(-1, 1)
            columns = columns_list[channel]
            dweight[channel] = (dout_channel.T @ columns).reshape(kh, kw)
            dbias[channel] = float(dout_channel.sum())
            dcolumns = dout_channel @ self.params["weight"][channel].reshape(1, -1)
            dx[:, channel : channel + 1] = _col2im(
                dcolumns, (n, 1, h, w), self.kernel, self.padding, self.stride
            )
        self.grads["weight"] = dweight
        self.grads["bias"] = dbias
        self._cache = None
        return dx

    def macs(self, input_shape: tuple[int, ...]) -> int:
        n, c, h, w = input_shape
        kh, kw = self.kernel
        oh = (h + 2 * self.padding - kh) // self.stride + 1
        ow = (w + 2 * self.padding - kw) // self.stride + 1
        multiplications = oh * ow * c * kh * kw
        bias_additions = oh * ow * c
        return int(multiplications + bias_additions)


class Dense(Layer):
    """Fully connected layer over the last axis."""

    name = "dense"

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        rng: np.random.Generator | None = None,
        name: str | None = None,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        if name is not None:
            self.name = name
        rng = rng or np.random.default_rng(0)
        scale = np.sqrt(2.0 / in_features)
        self.params["weight"] = (
            rng.normal(0.0, scale, size=(out_features, in_features))
        ).astype(np.float32)
        self.params["bias"] = np.zeros(out_features, dtype=np.float32)
        self.grads = {key: np.zeros_like(value) for key, value in self.params.items()}
        self._cache: np.ndarray | None = None

    def output_shape(self, input_shape: tuple[int, ...]) -> tuple[int, ...]:
        if input_shape[-1] != self.in_features:
            raise ValueError(
                f"expected last dimension {self.in_features}, got {input_shape[-1]}"
            )
        return (*input_shape[:-1], self.out_features)

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._cache = x
        return x @ self.params["weight"].T + self.params["bias"]

    def backward(self, dout: np.ndarray) -> np.ndarray:
        if self._cache is None:
            raise RuntimeError("forward must be called before backward")
        x = self._cache
        flattened_x = x.reshape(-1, self.in_features)
        flattened_dout = dout.reshape(-1, self.out_features)
        self.grads["weight"] = (flattened_dout.T @ flattened_x).reshape(
            self.params["weight"].shape
        )
        self.grads["bias"] = flattened_dout.sum(axis=0)
        dx = dout @ self.params["weight"]
        self._cache = None
        return dx

    def macs(self, input_shape: tuple[int, ...]) -> int:
        features = int(np.prod(input_shape[:-1]))
        return int(features * self.in_features * self.out_features + features * self.out_features)


class ReLU(Layer):
    name = "relu"

    def __init__(self) -> None:
        super().__init__()
        self._mask: np.ndarray | None = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._mask = x > 0
        return x * self._mask

    def backward(self, dout: np.ndarray) -> np.ndarray:
        if self._mask is None:
            raise RuntimeError("forward must be called before backward")
        dx = dout * self._mask
        self._mask = None
        return dx

    def output_shape(self, input_shape: tuple[int, ...]) -> tuple[int, ...]:
        return input_shape


class Flatten(Layer):
    name = "flatten"

    def __init__(self) -> None:
        super().__init__()
        self._input_shape: tuple[int, ...] | None = None

    def output_shape(self, input_shape: tuple[int, ...]) -> tuple[int, ...]:
        return (input_shape[0], int(np.prod(input_shape[1:])))

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._input_shape = x.shape
        return x.reshape(x.shape[0], -1)

    def backward(self, dout: np.ndarray) -> np.ndarray:
        if self._input_shape is None:
            raise RuntimeError("forward must be called before backward")
        shape = self._input_shape
        self._input_shape = None
        return dout.reshape(shape)


class GlobalAveragePool(Layer):
    name = "global_average_pool"

    def __init__(self) -> None:
        super().__init__()
        self._input_shape: tuple[int, ...] | None = None

    def output_shape(self, input_shape: tuple[int, ...]) -> tuple[int, ...]:
        return (input_shape[0], input_shape[1])

    def forward(self, x: np.ndarray) -> np.ndarray:
        self._input_shape = x.shape
        return x.mean(axis=(2, 3))

    def backward(self, dout: np.ndarray) -> np.ndarray:
        if self._input_shape is None:
            raise RuntimeError("forward must be called before backward")
        n, c, h, w = self._input_shape
        self._input_shape = None
        return (dout[:, :, None, None] / (h * w)) * np.ones(
            (n, c, h, w), dtype=dout.dtype
        )


def count_parameters(layers: list[Layer]) -> int:
    return sum(layer.parameter_count() for layer in layers)


def count_macs(layers: list[Layer], input_shape: tuple[int, ...]) -> dict[str, Any]:
    """Return total MACs and a per-layer breakdown (per single inference)."""
    shape = input_shape
    breakdown: list[dict[str, Any]] = []
    total = 0
    for index, layer in enumerate(layers):
        macs = layer.macs(shape)
        output = layer.output_shape(shape)
        breakdown.append(
            {
                "index": index,
                "layer": layer.name,
                "input_shape": list(shape),
                "output_shape": list(output),
                "macs": macs,
                "parameters": layer.parameter_count(),
            }
        )
        total += macs
        shape = output
    return {"total_macs": total, "layers": breakdown}
