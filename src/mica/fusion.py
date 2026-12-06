"""Sensor fusion primitives: orientation filters, alignment and fusion models.

The filters here are small, explicit scalar/2-state implementations. They are
used to compare algorithms on simulated sensors with known ground truth, not to
claim performance on a specific IMU or board.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class OrientationStream:
    time: np.ndarray
    truth: np.ndarray
    gyro_rate: np.ndarray
    accel_angle: np.ndarray
    sample_period: float


def simulate_orientation(
    n_samples: int,
    *,
    sample_period: float = 0.01,
    amplitude_deg: float = 30.0,
    frequency_hz: float = 0.1,
    drift_deg_per_s: float = 0.0,
    gyro_bias_deg_per_s: float = 0.5,
    gyro_noise_deg_per_s: float = 0.5,
    accel_noise_deg: float = 2.0,
    seed: int = 0,
) -> OrientationStream:
    """Simulate a single-axis angle, a rate gyro and an accelerometer angle.

    The true angle is ``amplitude * sin(2π f t) + drift * t``. The gyro reports
    its analytic derivative plus a constant bias and white noise. The
    accelerometer reports the true angle plus white noise. This is a 1-D
    abstraction of tilt sensing, not a full 3-D IMU model.
    """
    if n_samples < 2:
        raise ValueError("n_samples must be at least 2")
    if sample_period <= 0:
        raise ValueError("sample_period must be positive")
    rng = np.random.default_rng(seed)
    time = np.arange(n_samples, dtype=np.float64) * sample_period
    omega = 2.0 * np.pi * frequency_hz
    truth = amplitude_deg * np.sin(omega * time) + drift_deg_per_s * time
    true_rate = amplitude_deg * omega * np.cos(omega * time) + drift_deg_per_s
    gyro = true_rate + gyro_bias_deg_per_s + rng.normal(
        0.0, gyro_noise_deg_per_s, n_samples
    )
    accel = truth + rng.normal(0.0, accel_noise_deg, n_samples)
    return OrientationStream(
        time=time,
        truth=truth,
        gyro_rate=gyro,
        accel_angle=accel,
        sample_period=sample_period,
    )


def integrate_gyro(
    gyro_rate: np.ndarray, sample_period: float, initial: float = 0.0
) -> np.ndarray:
    """Integrate a rate signal with a forward-rectangle rule."""
    rates = np.asarray(gyro_rate, dtype=np.float64)
    if rates.ndim != 1 or rates.size == 0:
        raise ValueError("gyro_rate must be a non-empty 1-D array")
    if sample_period <= 0:
        raise ValueError("sample_period must be positive")
    return initial + np.cumsum(rates) * sample_period


def complementary_filter(
    accel_angle: np.ndarray,
    gyro_rate: np.ndarray,
    alpha: float,
    sample_period: float,
    *,
    initial: float | None = None,
) -> np.ndarray:
    """Blend integrated gyro and accelerometer angle.

    ``alpha`` weights the gyro prediction; ``1 - alpha`` weights the
    accelerometer correction. ``alpha = 1`` is pure integration and
    ``alpha = 0`` is the raw accelerometer angle. The first output uses
    ``initial`` (default: the first accelerometer sample).
    """
    accel = np.asarray(accel_angle, dtype=np.float64)
    gyro = np.asarray(gyro_rate, dtype=np.float64)
    if accel.shape != gyro.shape:
        raise ValueError("accel_angle and gyro_rate must have the same shape")
    if accel.ndim != 1 or accel.size == 0:
        raise ValueError("inputs must be non-empty 1-D arrays")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    if sample_period <= 0:
        raise ValueError("sample_period must be positive")

    output = np.empty_like(accel)
    angle = float(accel[0] if initial is None else initial)
    output[0] = angle
    for index in range(1, accel.size):
        predicted = angle + gyro[index] * sample_period
        angle = alpha * predicted + (1.0 - alpha) * accel[index]
        output[index] = angle
    return output


class KalmanFilter1D:
    """Two-state (angle, gyro bias) linear Kalman filter.

    The process model is a constant-rate angle with a random-walk bias. This is
    the classic 1-D tilt filter. It is intentionally scalar and inspectable,
    not a general matrix filter.
    """

    def __init__(
        self,
        *,
        angle: float = 0.0,
        bias: float = 0.0,
        q_angle: float = 1e-4,
        q_bias: float = 1e-5,
        r_measure: float = 4.0,
    ) -> None:
        if q_angle < 0 or q_bias < 0 or r_measure <= 0:
            raise ValueError("q values must be non-negative and r positive")
        self.angle = float(angle)
        self.bias = float(bias)
        self.q_angle = float(q_angle)
        self.q_bias = float(q_bias)
        self.r_measure = float(r_measure)
        self.covariance = np.eye(2, dtype=np.float64)

    def reset(self) -> None:
        self.angle = 0.0
        self.bias = 0.0
        self.covariance = np.eye(2, dtype=np.float64)

    def predict(self, gyro_rate: float, sample_period: float) -> None:
        if sample_period <= 0:
            raise ValueError("sample_period must be positive")
        self.angle += sample_period * (gyro_rate - self.bias)
        p = self.covariance
        p[0, 0] += sample_period * (
            sample_period * p[1, 1] - p[0, 1] - p[1, 0] + self.q_angle
        )
        p[0, 1] -= sample_period * p[1, 1]
        p[1, 0] -= sample_period * p[1, 1]
        p[1, 1] += self.q_bias * sample_period

    def update(self, accel_angle: float) -> None:
        innovation = accel_angle - self.angle
        innovation_covariance = self.covariance[0, 0] + self.r_measure
        gain_angle = self.covariance[0, 0] / innovation_covariance
        gain_bias = self.covariance[1, 0] / innovation_covariance
        self.angle += gain_angle * innovation
        self.bias += gain_bias * innovation
        p = self.covariance
        p00 = p[0, 0]
        p01 = p[0, 1]
        p[0, 0] = p00 - gain_angle * p00
        p[0, 1] = p01 - gain_angle * p01
        p[1, 0] = p[1, 0] - gain_bias * p00
        p[1, 1] = p[1, 1] - gain_bias * p01

    def step(self, gyro_rate: float, accel_angle: float, sample_period: float) -> float:
        self.predict(gyro_rate, sample_period)
        self.update(accel_angle)
        return self.angle


def run_kalman(
    gyro_rate: np.ndarray,
    accel_angle: np.ndarray,
    sample_period: float,
    *,
    q_angle: float = 1e-4,
    q_bias: float = 1e-5,
    r_measure: float = 4.0,
) -> np.ndarray:
    """Run the 1-D Kalman filter over two equal-length signals."""
    gyro = np.asarray(gyro_rate, dtype=np.float64)
    accel = np.asarray(accel_angle, dtype=np.float64)
    if gyro.shape != accel.shape or gyro.ndim != 1 or gyro.size == 0:
        raise ValueError("inputs must be equal non-empty 1-D arrays")
    if sample_period <= 0:
        raise ValueError("sample_period must be positive")
    kalman = KalmanFilter1D(
        angle=float(accel[0]),
        q_angle=q_angle,
        q_bias=q_bias,
        r_measure=r_measure,
    )
    output = np.empty_like(accel)
    output[0] = kalman.angle
    for index in range(1, accel.size):
        output[index] = kalman.step(
            float(gyro[index]), float(accel[index]), sample_period
        )
    return output


def cross_correlation_delay(
    reference: np.ndarray, measured: np.ndarray, max_lag: int
) -> int:
    """Integer lag that maximises the normalised cross-correlation.

    Positive lags mean ``measured`` is delayed relative to ``reference``. The
    signals are mean-centred and searched over ``[-max_lag, max_lag]``.
    """
    reference = np.asarray(reference, dtype=np.float64)
    measured = np.asarray(measured, dtype=np.float64)
    if reference.shape != measured.shape or reference.ndim != 1:
        raise ValueError("inputs must be equal non-empty 1-D arrays")
    if reference.size == 0:
        raise ValueError("inputs must not be empty")
    if max_lag < 0 or max_lag >= reference.size:
        raise ValueError("max_lag must be in [0, length)")

    ref = reference - np.mean(reference)
    sig = measured - np.mean(measured)
    ref_norm = np.sqrt(np.sum(ref * ref))
    sig_norm = np.sqrt(np.sum(sig * sig))
    if ref_norm == 0 or sig_norm == 0:
        raise ValueError("inputs must have non-zero variance")

    best_lag = 0
    best_score = -np.inf
    for lag in range(-max_lag, max_lag + 1):
        if lag < 0:
            ref_slice = ref[-lag:]
            sig_slice = sig[: ref_slice.size]
        elif lag > 0:
            sig_slice = sig[lag:]
            ref_slice = ref[: sig_slice.size]
        else:
            ref_slice = ref
            sig_slice = sig
        score = float(np.sum(ref_slice * sig_slice)) / (
            ref_norm * sig_norm
        )
        if score > best_score:
            best_score = score
            best_lag = lag
    return int(best_lag)


def resample_linear(
    signal: np.ndarray, source_rate: float, target_rate: float
) -> np.ndarray:
    """Linearly resample a 1-D signal to a different rate.

    The output covers the same time span as the input. This is a simple
    interpolation baseline, not an anti-aliased resampler.
    """
    values = np.asarray(signal, dtype=np.float64)
    if values.ndim != 1 or values.size < 2:
        raise ValueError("signal must be a 1-D array with at least two samples")
    if source_rate <= 0 or target_rate <= 0:
        raise ValueError("rates must be positive")
    duration = (values.size - 1) / source_rate
    count = int(round(duration * target_rate)) + 1
    target_times = np.arange(count, dtype=np.float64) / target_rate
    source_times = np.arange(values.size, dtype=np.float64) / source_rate
    return np.interp(target_times, source_times, values)


def synthetic_multisensor_dataset(
    n_per_class: int,
    *,
    n_classes: int = 4,
    features: int = 3,
    noise_a: float = 0.6,
    noise_b: float = 1.0,
    separation: float = 2.5,
    seed: int = 0,
    mean_seed: int = 1234,
) -> dict[str, np.ndarray]:
    """Two noisy views of the same class-dependent latent vector.

    Sensor A and sensor B observe the same class centre with independent
    Gaussian noise. The class centres are drawn once from ``mean_seed`` so every
    dataset with the same arguments has the same layout.
    """
    if n_per_class < 1 or n_classes < 2 or features < 1:
        raise ValueError("invalid dataset size or shape")
    if noise_a < 0 or noise_b < 0:
        raise ValueError("noise levels must be non-negative")
    mean_rng = np.random.default_rng(mean_seed)
    centres = mean_rng.normal(0.0, separation, size=(n_classes, features))
    rng = np.random.default_rng(seed)
    labels = np.repeat(np.arange(n_classes, dtype=np.int64), n_per_class)
    latent = centres[labels]
    sensor_a = latent + rng.normal(0.0, noise_a, latent.shape)
    sensor_b = latent + rng.normal(0.0, noise_b, latent.shape)
    order = rng.permutation(labels.size)
    return {
        "sensor_a": sensor_a[order].astype(np.float32),
        "sensor_b": sensor_b[order].astype(np.float32),
        "labels": labels[order],
        "centres": centres.astype(np.float32),
    }


def sample_multitone(
    frequencies: list[float],
    amplitudes: list[float],
    phases: list[float],
    times: np.ndarray,
) -> np.ndarray:
    """Evaluate a sum of sinusoids at arbitrary times."""
    if not (len(frequencies) == len(amplitudes) == len(phases)):
        raise ValueError("frequency, amplitude and phase lists must match")
    values = np.zeros_like(np.asarray(times, dtype=np.float64))
    for frequency, amplitude, phase in zip(frequencies, amplitudes, phases, strict=True):
        values += amplitude * np.sin(2.0 * np.pi * frequency * times + phase)
    return values
