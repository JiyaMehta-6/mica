"""Sensor acquisition, ADC quantisation and calibration.

These are explicit signal-chain models: an ADC transfer function, additive
noise, sample-time jitter, linear calibration and robust noise/drift estimates.
They are deterministic given a seed and are not measurements of a specific
sensor or board.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .quantization import round_half_away_from_zero


@dataclass(frozen=True)
class ADCSpec:
    """Unipolar ADC with ``bits`` resolution over ``[0, vref]``."""

    vref: float = 3.3
    bits: int = 12

    def __post_init__(self) -> None:
        if not np.isfinite(self.vref) or self.vref <= 0:
            raise ValueError("vref must be finite and positive")
        if not 1 <= self.bits <= 24:
            raise ValueError("bits must be in [1, 24]")

    @property
    def levels(self) -> int:
        return 1 << self.bits

    @property
    def lsb(self) -> float:
        """Voltage step between adjacent codes."""
        return self.vref / (self.levels - 1)


def adc_quantize(
    volts: np.ndarray, spec: ADCSpec | None = None
) -> tuple[np.ndarray, np.ndarray, float]:
    """Quantise voltages and reconstruct them.

    Returns ``(codes, reconstructed_volts, clipped_fraction)``. Values outside
    ``[0, vref]`` are clipped and counted; the transfer function is ideal apart
    from that clipping and rounding.
    """
    spec = spec or ADCSpec()
    values = np.asarray(volts, dtype=np.float64)
    clipped = np.mean((values < 0.0) | (values > spec.vref))
    normalised = np.clip(values / spec.vref, 0.0, 1.0)
    codes = round_half_away_from_zero(
        normalised * (spec.levels - 1)
    ).astype(np.int64)
    reconstructed = codes.astype(np.float64) * spec.lsb
    return codes, reconstructed, float(clipped)


def sine_snr_db(reference: np.ndarray, measured: np.ndarray) -> float:
    """Signal-to-noise ratio in dB for a full-scale sinusoid."""
    reference = np.asarray(reference, dtype=np.float64)
    measured = np.asarray(measured, dtype=np.float64)
    if reference.shape != measured.shape:
        raise ValueError("reference and measured must have the same shape")
    error = measured - reference
    signal_power = float(np.sum(reference * reference))
    error_power = float(np.sum(error * error))
    if signal_power <= 0:
        raise ValueError("reference has no signal energy")
    if error_power <= 0:
        return float("inf")
    return float(10.0 * np.log10(signal_power / error_power))


def enob_from_snr(snr_db: float) -> float:
    """Effective number of bits from an RMS SNR estimate of a sine wave.

    This is the usual ``(SNR - 1.76) / 6.02`` conversion. It assumes the error
    is noise-like and the input is a full-scale sinusoid; it is not a substitute
    for a SINAD measurement with a specified bandwidth.
    """
    return float((snr_db - 1.76) / 6.02)


def sample_sinusoid(
    frequency: float,
    sample_rate: float,
    n_samples: int,
    *,
    amplitude: float = 1.0,
    phase: float = 0.0,
    jitter_std: float = 0.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Sample a sine wave, optionally with independent timing jitter."""
    if frequency <= 0 or sample_rate <= 0:
        raise ValueError("frequency and sample_rate must be positive")
    if n_samples < 1:
        raise ValueError("n_samples must be positive")
    if jitter_std < 0:
        raise ValueError("jitter_std must be non-negative")
    times = np.arange(n_samples, dtype=np.float64) / sample_rate
    if jitter_std > 0:
        generator = rng or np.random.default_rng(0)
        times = times + generator.normal(0.0, jitter_std, size=n_samples)
    return amplitude * np.sin(2.0 * np.pi * frequency * times + phase)


def fit_linear_correction(
    measured: np.ndarray, reference: np.ndarray
) -> tuple[float, float]:
    """Least-squares fit of ``reference = slope * measured + intercept``."""
    measured = np.asarray(measured, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)
    if measured.shape != reference.shape:
        raise ValueError("measured and reference must have the same shape")
    if measured.size < 2:
        raise ValueError("at least two calibration points are required")
    if np.ptp(measured) == 0.0:
        raise ValueError("measured values must not all be equal")
    slope, intercept = np.polyfit(measured, reference, 1)
    return float(slope), float(intercept)


def apply_linear_correction(
    measured: np.ndarray, slope: float, intercept: float
) -> np.ndarray:
    """Apply ``slope * measured + intercept``."""
    return np.asarray(measured, dtype=np.float64) * slope + intercept


def quantize_q16(value: float) -> int:
    """Quantise a coefficient to signed Q16.16."""
    scaled = round_half_away_from_zero(np.asarray(value) * 65536.0)
    limit = (1 << 63) - 1
    if abs(float(scaled)) > limit:
        raise ValueError("coefficient does not fit in Q16.16")
    return int(scaled)


def apply_q16_correction(
    measured: np.ndarray, slope_q16: int, intercept_q16: int
) -> np.ndarray:
    """Apply a Q16.16 linear correction to numeric measurements."""
    values = np.asarray(measured, dtype=np.float64)
    return (slope_q16 * values + intercept_q16) / 65536.0


def robust_noise_std(values: np.ndarray) -> float:
    """Noise estimate from the median absolute deviation.

    The 1.4826 factor makes MAD a consistent estimator of the standard
    deviation for Gaussian noise while remaining insensitive to a minority of
    spikes.
    """
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        raise ValueError("values must not be empty")
    centre = float(np.median(array))
    mad = float(np.median(np.abs(array - centre)))
    return 1.4826 * mad


def estimate_drift(
    values: np.ndarray, *, sample_period: float = 1.0
) -> tuple[float, float]:
    """Least-squares linear drift ``(slope_per_sample, intercept)``."""
    array = np.asarray(values, dtype=np.float64)
    if array.size < 2:
        raise ValueError("at least two samples are required")
    if sample_period <= 0:
        raise ValueError("sample_period must be positive")
    x = np.arange(array.size, dtype=np.float64) * sample_period
    slope, intercept = np.polyfit(x, array, 1)
    return float(slope), float(intercept)


def theil_sen_slope(values: np.ndarray, *, sample_period: float = 1.0) -> float:
    """Median of pairwise slopes: a drift estimate robust to spikes."""
    array = np.asarray(values, dtype=np.float64)
    if array.size < 2:
        raise ValueError("at least two samples are required")
    if sample_period <= 0:
        raise ValueError("sample_period must be positive")
    row, column = np.triu_indices(array.size, 1)
    slopes = (array[column] - array[row]) / ((column - row) * sample_period)
    return float(np.median(slopes))


def detect_spikes(
    values: np.ndarray, *, threshold_sigma: float = 5.0
) -> np.ndarray:
    """Boolean mask of samples far from the median in robust-sigma units."""
    if threshold_sigma <= 0:
        raise ValueError("threshold_sigma must be positive")
    array = np.asarray(values, dtype=np.float64)
    centre = float(np.median(array))
    scale = robust_noise_std(array)
    if scale == 0.0:
        return np.abs(array - centre) > 0.0
    return np.abs(array - centre) > threshold_sigma * scale
