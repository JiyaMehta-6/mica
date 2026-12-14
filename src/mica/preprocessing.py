"""Input preprocessing: normalisation, image resizing and MFCC features.

Everything here is implemented from small, explicit operations so that a
deployment pipeline can be compared with a training pipeline step by step. The
audio path uses framed FFT, a triangular mel filterbank and an orthonormal DCT;
it is a reference implementation, not a wrapper around a feature library.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .quantization import QuantParams, asymmetric_params, round_half_away_from_zero


def _as_image(image: np.ndarray) -> np.ndarray:
    array = np.asarray(image)
    if array.ndim != 2:
        raise ValueError(f"image must be 2-D, got shape {array.shape}")
    if array.shape[0] < 1 or array.shape[1] < 1:
        raise ValueError("image dimensions must be positive")
    return array


def resize_bilinear(image: np.ndarray, output_shape: tuple[int, int]) -> np.ndarray:
    """Resize a 2-D image with bilinear interpolation.

    Output pixel centres are mapped to input coordinates with
    ``(dst + 0.5) * in / out - 0.5`` and clamped at the edges. This is the
    half-pixel convention used by most image pipelines; it is stated explicitly
    because nearest vs half-pixel bilinear changes parity results.
    """
    source = _as_image(image).astype(np.float64)
    out_height, out_width = (int(value) for value in output_shape)
    if out_height < 1 or out_width < 1:
        raise ValueError("output shape must be positive")
    in_height, in_width = source.shape

    y = (np.arange(out_height) + 0.5) * in_height / out_height - 0.5
    x = (np.arange(out_width) + 0.5) * in_width / out_width - 0.5
    y = np.clip(y, 0.0, in_height - 1)
    x = np.clip(x, 0.0, in_width - 1)
    y0 = np.floor(y).astype(np.int64)
    x0 = np.floor(x).astype(np.int64)
    y1 = np.minimum(y0 + 1, in_height - 1)
    x1 = np.minimum(x0 + 1, in_width - 1)
    wy = y - y0
    wx = x - x0

    top = (
        source[np.ix_(y0, x0)] * (1.0 - wx)[None, :]
        + source[np.ix_(y0, x1)] * wx[None, :]
    )
    bottom = (
        source[np.ix_(y1, x0)] * (1.0 - wx)[None, :]
        + source[np.ix_(y1, x1)] * wx[None, :]
    )
    result = top * (1.0 - wy)[:, None] + bottom * wy[:, None]
    return result.astype(np.float32)


def resize_nearest(image: np.ndarray, output_shape: tuple[int, int]) -> np.ndarray:
    """Resize a 2-D image with nearest-neighbour sampling."""
    source = _as_image(image)
    out_height, out_width = (int(value) for value in output_shape)
    if out_height < 1 or out_width < 1:
        raise ValueError("output shape must be positive")
    in_height, in_width = source.shape
    y = np.floor((np.arange(out_height) + 0.5) * in_height / out_height).astype(
        np.int64
    )
    x = np.floor((np.arange(out_width) + 0.5) * in_width / out_width).astype(
        np.int64
    )
    y = np.clip(y, 0, in_height - 1)
    x = np.clip(x, 0, in_width - 1)
    return source[np.ix_(y, x)].astype(np.float32)


def center_crop(image: np.ndarray, output_shape: tuple[int, int]) -> np.ndarray:
    """Crop the centred region without resampling."""
    source = _as_image(image)
    out_height, out_width = (int(value) for value in output_shape)
    in_height, in_width = source.shape
    if out_height > in_height or out_width > in_width:
        raise ValueError("crop must not exceed the image dimensions")
    top = (in_height - out_height) // 2
    left = (in_width - out_width) // 2
    return source[top : top + out_height, left : left + out_width].astype(np.float32)


def zscore_normalize(
    values: np.ndarray,
    *,
    mean: float | np.ndarray | None = None,
    std: float | np.ndarray | None = None,
    eps: float = 1e-8,
) -> tuple[np.ndarray, float | np.ndarray, float | np.ndarray]:
    """Standardise values, returning ``(normalised, mean, std)``.

    If ``mean`` and ``std`` are omitted they are computed from the input. The
    standard deviation is the population value. A near-zero deviation is
    replaced by 1.0 to keep the output finite.
    """
    array = np.asarray(values, dtype=np.float64)
    computed_mean = float(np.mean(array)) if mean is None else mean
    computed_std = float(np.std(array)) if std is None else std
    safe_std = computed_std if np.all(np.asarray(computed_std) > eps) else 1.0
    return (array - computed_mean) / safe_std, computed_mean, safe_std


def normalize_q15(
    values: np.ndarray,
    *,
    mean: float,
    std: float,
    reciprocal_fraction_bits: int = 8,
    value_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Fixed-point z-score normalisation with an explicit output range.

    Inputs and the mean are Q1.15. The reciprocal of ``std * value_scale`` is
    stored in Q8.8, and products are accumulated in int64. ``value_scale`` sets
    the largest normalised magnitude the Q1.15 output can represent: 1.0 means
    ``[-1, 1)``, while 2.0 behaves like Q2.14 and avoids saturation when
    z-scores exceed one. Returns ``(q15_codes, reconstructed_float)``.
    """
    if not np.isfinite(mean) or not np.isfinite(std):
        raise ValueError("mean and std must be finite")
    if std <= 0:
        raise ValueError("std must be positive")
    if not np.isfinite(value_scale) or value_scale <= 0:
        raise ValueError("value_scale must be finite and positive")
    if not 1 <= reciprocal_fraction_bits <= 15:
        raise ValueError("reciprocal_fraction_bits must be in [1, 15]")

    array = np.asarray(values, dtype=np.float64)
    q_values = np.clip(
        round_half_away_from_zero(array * 32768.0), -32768, 32767
    ).astype(np.int64)
    q_mean = int(
        np.clip(round_half_away_from_zero(mean * 32768.0), -32768, 32767)
    )
    q_reciprocal = int(
        round((1.0 / (std * value_scale)) * (1 << reciprocal_fraction_bits))
    )
    if q_reciprocal > np.iinfo(np.int32).max:
        raise ValueError("reciprocal does not fit in the chosen format")

    difference = q_values - q_mean
    product = difference * q_reciprocal
    rounding = 1 << (reciprocal_fraction_bits - 1)
    shifted = (product + rounding) >> reciprocal_fraction_bits
    q_normalised = np.clip(shifted, -32768, 32767).astype(np.int16)
    reconstructed = q_normalised.astype(np.float64) * (value_scale / 32768.0)
    return q_normalised, reconstructed


def affine_round_trip(
    values: np.ndarray,
    *,
    qmin: int = -128,
    qmax: int = 127,
) -> tuple[np.ndarray, np.ndarray, QuantParams]:
    """Quantise and immediately dequantise one tensor with affine int8.

    Returns ``(dequantised, integer_codes, params)``. Parameters are chosen from
    the observed range of the tensor, so this is a per-tensor deployment
    simulation rather than calibrated quantisation.
    """
    params = asymmetric_params(values, qmin=qmin, qmax=qmax)
    codes = params.quantize(values)
    return params.dequantize(codes), codes, params


def hamming_window(length: int, *, periodic: bool = True) -> np.ndarray:
    """Hamming window, periodic by default (the STFT convention)."""
    if length < 1:
        raise ValueError("window length must be positive")
    if length == 1:
        return np.ones(1, dtype=np.float64)
    denominator = length if periodic else length - 1
    n = np.arange(length, dtype=np.float64)
    return 0.54 - 0.46 * np.cos(2.0 * np.pi * n / denominator)


def frame_signal(
    signal: np.ndarray,
    frame_length: int,
    hop_length: int,
    *,
    pad_end: bool = False,
) -> np.ndarray:
    """Split a 1-D signal into overlapping frames.

    With ``pad_end=False`` only complete frames are returned. With
    ``pad_end=True`` a final partial frame is zero-padded, but only when new
    samples remain after the last complete frame.
    """
    array = np.asarray(signal)
    if array.ndim != 1:
        raise ValueError(f"signal must be 1-D, got shape {array.shape}")
    if frame_length < 1:
        raise ValueError("frame_length must be positive")
    if not 1 <= hop_length <= frame_length:
        raise ValueError("hop_length must be in [1, frame_length]")

    length = array.size
    if length < frame_length:
        if not pad_end:
            return np.empty((0, frame_length), dtype=array.dtype)
        frame_count = 1
    else:
        extra = length - frame_length
        frame_count = 1 + extra // hop_length
        if pad_end and extra % hop_length:
            frame_count += 1

    padded_length = frame_length + (frame_count - 1) * hop_length
    if padded_length > length:
        padded = np.zeros(padded_length, dtype=array.dtype)
        padded[:length] = array
    else:
        padded = array
    windows = np.lib.stride_tricks.sliding_window_view(padded, frame_length)
    return np.ascontiguousarray(windows[::hop_length])


def power_spectrum(frames: np.ndarray, n_fft: int | None = None) -> np.ndarray:
    """Squared-magnitude spectrum of framed real signal."""
    array = np.asarray(frames, dtype=np.float64)
    if array.ndim not in (1, 2):
        raise ValueError("frames must be 1-D or 2-D")
    spectrum = np.fft.rfft(array, n=n_fft, axis=-1)
    return np.abs(spectrum) ** 2


def hz_to_mel(frequency: float | np.ndarray) -> float | np.ndarray:
    """HTK mel conversion."""
    return 2595.0 * np.log10(1.0 + np.asarray(frequency) / 700.0)


def mel_to_hz(mel: float | np.ndarray) -> float | np.ndarray:
    """Inverse HTK mel conversion."""
    return 700.0 * (10.0 ** (np.asarray(mel) / 2595.0) - 1.0)


def mel_filterbank(
    sample_rate: float,
    n_fft: int,
    n_mels: int,
    *,
    fmin: float = 0.0,
    fmax: float | None = None,
) -> np.ndarray:
    """Triangular mel filters evaluated at FFT bin frequencies.

    Filters are equally spaced on the HTK mel scale and have unit peak gain.
    No area normalisation is applied; that choice changes coefficient scale and
    is recorded here so a deployment pipeline can match it.
    """
    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive")
    if n_fft < 2:
        raise ValueError("n_fft must be at least 2")
    if n_mels < 1:
        raise ValueError("n_mels must be positive")
    nyquist = sample_rate / 2.0
    upper = nyquist if fmax is None else float(fmax)
    if not 0.0 <= fmin < upper <= nyquist:
        raise ValueError("require 0 <= fmin < fmax <= sample_rate / 2")

    mel_points = np.linspace(hz_to_mel(fmin), hz_to_mel(upper), n_mels + 2)
    hz_points = mel_to_hz(mel_points)
    frequencies = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)

    filters = np.zeros((n_mels, frequencies.size), dtype=np.float64)
    for index in range(n_mels):
        lower, centre, higher = hz_points[index : index + 3]
        rising = (frequencies - lower) / max(centre - lower, 1e-12)
        falling = (higher - frequencies) / max(higher - centre, 1e-12)
        filters[index] = np.maximum(0.0, np.minimum(rising, falling))
    return filters


def dct_matrix(n_mels: int, n_mfcc: int, *, orthonormal: bool = True) -> np.ndarray:
    """DCT-II matrix mapping mel energies to cepstral coefficients."""
    if n_mels < 1 or n_mfcc < 1:
        raise ValueError("n_mels and n_mfcc must be positive")
    if n_mfcc > n_mels:
        raise ValueError("n_mfcc must not exceed n_mels")
    k = np.arange(n_mfcc)[:, None]
    n = np.arange(n_mels)[None, :]
    matrix = np.cos(np.pi * k * (2 * n + 1) / (2.0 * n_mels))
    if orthonormal:
        scaling = np.full((n_mfcc, 1), np.sqrt(2.0 / n_mels))
        scaling[0, 0] = np.sqrt(1.0 / n_mels)
        matrix = matrix * scaling
    return matrix


@dataclass(frozen=True)
class MFCCConfig:
    """Feature-extraction settings shared by batch and streaming paths."""

    sample_rate: float = 4000.0
    frame_length: int = 256
    hop_length: int = 128
    n_fft: int = 256
    n_mels: int = 26
    n_mfcc: int = 13
    fmin: float = 0.0
    fmax: float | None = None
    eps: float = 1e-10

    def __post_init__(self) -> None:
        if self.frame_length < 1 or self.hop_length < 1:
            raise ValueError("frame and hop lengths must be positive")
        if self.hop_length > self.frame_length:
            raise ValueError("hop_length must not exceed frame_length")
        if self.n_fft < self.frame_length:
            raise ValueError("n_fft must be at least frame_length")


def _features_from_frames(
    frames: np.ndarray, config: MFCCConfig, window: np.ndarray, filters: np.ndarray, dct: np.ndarray
) -> np.ndarray:
    windowed = frames.astype(np.float64) * window[None, :]
    spectrum = power_spectrum(windowed, config.n_fft)
    mel_energies = spectrum @ filters.T
    log_mel = np.log(np.maximum(mel_energies, config.eps))
    return log_mel @ dct.T


def mfcc(signal: np.ndarray, config: MFCCConfig | None = None, *, pad_end: bool = False) -> np.ndarray:
    """Compute MFCCs for a 1-D signal.

    Returns a ``(frames, n_mfcc)`` float64 array. The first coefficient is the
    orthonormal DCT DC term; no delta or delta-delta features are added.
    """
    config = config or MFCCConfig()
    frames = frame_signal(
        signal, config.frame_length, config.hop_length, pad_end=pad_end
    )
    if frames.shape[0] == 0:
        return np.empty((0, config.n_mfcc), dtype=np.float64)
    window = hamming_window(config.frame_length, periodic=True)
    filters = mel_filterbank(
        config.sample_rate,
        config.n_fft,
        config.n_mels,
        fmin=config.fmin,
        fmax=config.fmax,
    )
    dct = dct_matrix(config.n_mels, config.n_mfcc, orthonormal=True)
    return _features_from_frames(frames, config, window, filters, dct)


class StreamingMFCC:
    """Frame-wise MFCC with sample state carried across pushes.

    ``push`` accepts arbitrary chunk sizes and returns every frame completed by
    the new samples. ``flush`` emits the final partial frame if ``pad_end`` was
    requested and new samples remain after the last complete frame.
    """

    def __init__(self, config: MFCCConfig | None = None, *, pad_end: bool = True) -> None:
        self.config = config or MFCCConfig()
        self.pad_end = pad_end
        self._window = hamming_window(self.config.frame_length, periodic=True)
        self._filters = mel_filterbank(
            self.config.sample_rate,
            self.config.n_fft,
            self.config.n_mels,
            fmin=self.config.fmin,
            fmax=self.config.fmax,
        )
        self._dct = dct_matrix(
            self.config.n_mels, self.config.n_mfcc, orthonormal=True
        )
        self._buffer = np.zeros(0, dtype=np.float64)
        self.frames_emitted = 0
        self.samples_received = 0

    @property
    def buffered_samples(self) -> int:
        return int(self._buffer.size)

    def push(self, samples: np.ndarray) -> np.ndarray:
        chunk = np.asarray(samples, dtype=np.float64).reshape(-1)
        self.samples_received += int(chunk.size)
        self._buffer = np.concatenate([self._buffer, chunk])
        frame_length = self.config.frame_length
        if self._buffer.size < frame_length:
            return np.empty((0, self.config.n_mfcc), dtype=np.float64)

        available = 1 + (self._buffer.size - frame_length) // self.config.hop_length
        frames = frame_signal(
            self._buffer, frame_length, self.config.hop_length, pad_end=False
        )[:available]
        features = _features_from_frames(
            frames, self.config, self._window, self._filters, self._dct
        )
        consumed = available * self.config.hop_length
        self._buffer = self._buffer[consumed:].copy()
        self.frames_emitted += available
        return features

    def flush(self) -> np.ndarray:
        if not self.pad_end or self._buffer.size == 0:
            return np.empty((0, self.config.n_mfcc), dtype=np.float64)
        overlap = self.config.frame_length - self.config.hop_length
        if self.frames_emitted > 0 and self._buffer.size <= overlap:
            return np.empty((0, self.config.n_mfcc), dtype=np.float64)
        frame = np.zeros(self.config.frame_length, dtype=np.float64)
        frame[: self._buffer.size] = self._buffer
        features = _features_from_frames(
            frame[None, :], self.config, self._window, self._filters, self._dct
        )
        self._buffer = np.zeros(0, dtype=np.float64)
        self.frames_emitted += 1
        return features


def stream_mfcc(
    signal: np.ndarray,
    chunk_size: int,
    config: MFCCConfig | None = None,
    *,
    pad_end: bool = True,
) -> np.ndarray:
    """Run :class:`StreamingMFCC` over a signal in fixed-size chunks."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    config = config or MFCCConfig()
    extractor = StreamingMFCC(config, pad_end=pad_end)
    pieces = []
    for start in range(0, len(signal), chunk_size):
        features = extractor.push(signal[start : start + chunk_size])
        if features.size:
            pieces.append(features)
    tail = extractor.flush()
    if tail.size:
        pieces.append(tail)
    if not pieces:
        return np.empty((0, config.n_mfcc), dtype=np.float64)
    return np.concatenate(pieces, axis=0)


def sensor_window_features(window: np.ndarray) -> np.ndarray:
    """Reduce a sensor window to per-channel summary statistics.

    ``window`` has shape ``(samples, channels)``. Six statistics are computed
    per channel in a fixed order: maximum, minimum, mean, standard deviation,
    peak-to-peak range and the largest absolute sample-to-sample change. The
    result is a flat ``(6 * channels,)`` float32 vector, which is the input
    expected by the shared ``sensor-mlp`` reference model.

    The statistics are deliberately simple: a deployment can compute them with
    a few additions and comparisons per sample and no transcendentals, and
    they stay meaningful under the integer pipelines of Domain 15.
    """
    array = np.asarray(window, dtype=np.float64)
    if array.ndim != 2 or array.shape[0] < 2 or array.shape[1] < 1:
        raise ValueError(
            f"window must have shape (samples >= 2, channels >= 1), got {array.shape}"
        )
    features: list[float] = []
    for channel in range(array.shape[1]):
        data = array[:, channel]
        features.extend(
            [
                float(data.max()),
                float(data.min()),
                float(data.mean()),
                float(data.std()),
                float(data.max() - data.min()),
                float(np.abs(np.diff(data)).max()),
            ]
        )
    return np.asarray(features, dtype=np.float32)
