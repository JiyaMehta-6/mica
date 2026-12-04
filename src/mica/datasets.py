"""Deterministic synthetic datasets.

The repository must be useful without a physical board and without downloading
external datasets. These generators produce small, seeded datasets with known
structure so that experiments are reproducible and fast.

They are *not* substitutes for real benchmarks. Every experiment documents
whether it uses synthetic or real data.
"""

from __future__ import annotations

import numpy as np


def make_synthetic_images(
    n_per_class: int = 120,
    *,
    image_shape: tuple[int, int] = (8, 8),
    n_classes: int = 3,
    noise: float = 0.15,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate small grayscale images with class-specific spatial patterns.

    Class 0 contains horizontal bars, class 1 vertical bars and class 2 a
    diagonal pattern. Additive Gaussian noise and random shifts prevent a
    trivial nearest-neighbour solution while keeping 8x8 models trainable on
    a CPU in seconds.

    Returns
    -------
    images:
        ``float32`` array of shape ``(n_samples, height, width)`` in [0, 1].
    labels:
        ``int64`` array of shape ``(n_samples,)``.
    """
    if n_per_class < 1:
        raise ValueError("n_per_class must be >= 1")
    if n_classes < 1:
        raise ValueError("n_classes must be >= 1")
    height, width = image_shape
    if height < 2 or width < 2:
        raise ValueError("image dimensions must be at least 2x2")

    rng = np.random.default_rng(seed)
    samples: list[np.ndarray] = []
    labels: list[int] = []

    for class_index in range(n_classes):
        for _ in range(n_per_class):
            image = np.zeros((height, width), dtype=np.float32)
            if class_index % 3 == 0:
                # Horizontal bars with random thickness and phase.
                period = int(rng.integers(2, max(3, height // 2 + 1)))
                offset = int(rng.integers(0, period))
                for row in range(height):
                    if (row + offset) % period < max(1, period // 2):
                        image[row, :] = 1.0
            elif class_index % 3 == 1:
                # Vertical bars.
                period = int(rng.integers(2, max(3, width // 2 + 1)))
                offset = int(rng.integers(0, period))
                for column in range(width):
                    if (column + offset) % period < max(1, period // 2):
                        image[:, column] = 1.0
            else:
                # Diagonal stripe with random slope direction.
                direction = 1 if rng.random() < 0.5 else -1
                shift = int(rng.integers(0, width))
                for row in range(height):
                    column = (direction * row + shift) % width
                    image[row, column] = 1.0
                    if width > 3:
                        image[row, (column + 1) % width] = 1.0

            shift_y = int(rng.integers(-1, 2))
            shift_x = int(rng.integers(-1, 2))
            image = np.roll(image, shift=(shift_y, shift_x), axis=(0, 1))
            image += rng.normal(0.0, noise, size=image.shape).astype(np.float32)
            image = np.clip(image, 0.0, 1.0)
            samples.append(image)
            labels.append(class_index)

    order = rng.permutation(len(samples))
    images = np.stack(samples, axis=0)[order]
    targets = np.asarray(labels, dtype=np.int64)[order]
    return images, targets


def make_sensor_windows(
    n_normal: int = 300,
    n_anomaly: int = 100,
    *,
    window_size: int = 64,
    n_channels: int = 3,
    sample_rate_hz: float = 100.0,
    noise_std: float = 0.08,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate multi-channel accelerometer-like windows for anomaly detection.

    Normal windows contain a low-frequency sinusoid, a DC offset and Gaussian
    noise. Anomalous windows add one of three defects chosen at random:
    an impulse, a sustained level shift or a high-frequency oscillation.

    Returns
    -------
    windows:
        ``float32`` array ``(n_windows, window_size, n_channels)``.
    labels:
        ``int64`` array where 0 is normal and 1 is anomalous.
    """
    if n_normal < 1 or n_anomaly < 1:
        raise ValueError("n_normal and n_anomaly must be >= 1")
    if window_size < 8:
        raise ValueError("window_size must be >= 8")
    if n_channels < 1:
        raise ValueError("n_channels must be >= 1")

    rng = np.random.default_rng(seed)
    t = np.arange(window_size, dtype=np.float32) / np.float32(sample_rate_hz)
    windows: list[np.ndarray] = []
    labels: list[int] = []

    def base_window() -> np.ndarray:
        channel_data = []
        for channel in range(n_channels):
            frequency = rng.uniform(0.5, 4.0)
            phase = rng.uniform(0.0, 2.0 * np.pi)
            amplitude = rng.uniform(0.5, 1.5)
            offset = rng.uniform(-0.2, 0.2)
            signal = amplitude * np.sin(2.0 * np.pi * frequency * t + phase) + offset
            signal += rng.normal(0.0, noise_std, size=window_size)
            channel_data.append(signal.astype(np.float32))
        return np.stack(channel_data, axis=1)

    for _ in range(n_normal):
        windows.append(base_window())
        labels.append(0)

    for _ in range(n_anomaly):
        window = base_window()
        defect = int(rng.integers(0, 3))
        channel = int(rng.integers(0, n_channels))
        start = int(rng.integers(0, window_size - 4))
        if defect == 0:
            window[start : start + 3, channel] += rng.uniform(2.5, 4.0)
        elif defect == 1:
            window[start:, channel] += rng.uniform(1.0, 2.0)
        else:
            high_frequency = np.sin(
                2.0 * np.pi * rng.uniform(20.0, 40.0) * t[start:]
            ).astype(np.float32)
            window[start:, channel] += 0.8 * high_frequency
        windows.append(window)
        labels.append(1)

    order = rng.permutation(len(windows))
    data = np.stack(windows, axis=0)[order]
    targets = np.asarray(labels, dtype=np.int64)[order]
    return data, targets


def make_tone_clips(
    n_per_class: int = 60,
    *,
    duration_s: float = 0.25,
    sample_rate_hz: int = 4000,
    n_classes: int = 3,
    noise_std: float = 0.02,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate short tone bursts for audio feature-extraction experiments.

    Class frequencies are spread across the band and each clip contains a
    short fade-in/fade-out and additive noise. This is intentionally simple:
    it exercises preprocessing and streaming code without pretending to be a
    speech benchmark.
    """
    if n_per_class < 1:
        raise ValueError("n_per_class must be >= 1")
    if not 0.01 <= duration_s <= 5.0:
        raise ValueError("duration_s must be between 0.01 and 5.0")

    rng = np.random.default_rng(seed)
    n_samples = int(round(duration_s * sample_rate_hz))
    t = np.arange(n_samples, dtype=np.float32) / np.float32(sample_rate_hz)
    band = np.linspace(300.0, 1800.0, max(1, n_classes))
    fade = max(1, n_samples // 20)

    clips: list[np.ndarray] = []
    labels: list[int] = []
    for class_index, frequency in enumerate(band):
        for _ in range(n_per_class):
            phase = rng.uniform(0.0, 2.0 * np.pi)
            signal = 0.6 * np.sin(2.0 * np.pi * frequency * t + phase)
            signal += 0.2 * np.sin(2.0 * np.pi * 2.0 * frequency * t)
            envelope = np.ones_like(t)
            envelope[:fade] = np.linspace(0.0, 1.0, fade)
            envelope[-fade:] = np.linspace(1.0, 0.0, fade)
            signal = signal * envelope
            signal += rng.normal(0.0, noise_std, size=n_samples).astype(np.float32)
            clips.append(signal.astype(np.float32))
            labels.append(class_index)

    order = rng.permutation(len(clips))
    waveforms = np.stack(clips, axis=0)[order]
    targets = np.asarray(labels, dtype=np.int64)[order]
    return waveforms, targets


def load_sample_dataset(name: str) -> tuple[np.ndarray, np.ndarray]:
    """Load a committed synthetic sample by name, e.g. ``tone-clips``.

    The files under ``shared/synthetic-data/samples`` are generated by the
    committed script and are not downloaded. A missing file is an instruction
    to run that script, not a reason to fetch data at runtime.
    """
    from .paths import SYNTHETIC_DATA_DIR

    path = SYNTHETIC_DATA_DIR / "samples" / f"{name}.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"missing synthetic sample {path}; run "
            "shared/synthetic-data/generate_samples.py"
        )
    with np.load(path, allow_pickle=False) as data:
        return data["features"], data["labels"]


def train_test_split_arrays(
    arrays: list[np.ndarray] | np.ndarray,
    *,
    test_fraction: float = 0.25,
    seed: int = 42,
) -> list[np.ndarray]:
    """Deterministically split arrays along the first axis.

    The same permutation is applied to every array, which keeps inputs and
    labels aligned. Returns a flat list ``[train..., test...]``.
    """
    if not 0.0 < test_fraction < 1.0:
        raise ValueError("test_fraction must be between 0 and 1")
    if isinstance(arrays, np.ndarray):
        arrays = [arrays]
    if not arrays:
        raise ValueError("at least one array is required")
    length = arrays[0].shape[0]
    if any(array.shape[0] != length for array in arrays):
        raise ValueError("all arrays must have the same length")
    rng = np.random.default_rng(seed)
    order = rng.permutation(length)
    split = int(round(length * (1.0 - test_fraction)))
    train_indices, test_indices = order[:split], order[split:]
    output: list[np.ndarray] = []
    for array in arrays:
        output.append(array[train_indices])
    for array in arrays:
        output.append(array[test_indices])
    return output
