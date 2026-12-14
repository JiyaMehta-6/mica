"""Reference image architectures used across domains."""

from __future__ import annotations

import numpy as np

from .layers import Conv2D, Dense, DepthwiseConv2D, Flatten, GlobalAveragePool, ReLU
from .model import Sequential

IMAGE_SHAPE = (1, 1, 8, 8)
NUM_CLASSES = 3


def TinyMLP(
    *,
    hidden: int = 32,
    classes: int = NUM_CLASSES,
    seed: int = 42,
) -> Sequential:
    """Flattened baseline: 64 -> hidden -> classes."""
    rng = np.random.default_rng(seed)
    return Sequential(
        [
            Flatten(),
            Dense(64, hidden, rng=rng, name="hidden"),
            ReLU(),
            Dense(hidden, classes, rng=rng, name="classifier"),
        ],
        input_shape=(1, 1, 8, 8),
    )


def TinyCNN(*, classes: int = NUM_CLASSES, seed: int = 42) -> Sequential:
    """Two standard convolutions with global average pooling."""
    rng = np.random.default_rng(seed)
    return Sequential(
        [
            Conv2D(1, 8, 3, rng=rng, name="conv1"),
            ReLU(),
            Conv2D(8, 16, 3, rng=rng, name="conv2"),
            ReLU(),
            GlobalAveragePool(),
            Dense(16, classes, rng=rng, name="classifier"),
        ],
        input_shape=IMAGE_SHAPE,
    )


def TinyDepthwiseCNN(*, classes: int = NUM_CLASSES, seed: int = 42) -> Sequential:
    """Standard stem, depthwise + pointwise block, global average pooling."""
    rng = np.random.default_rng(seed)
    return Sequential(
        [
            Conv2D(1, 8, 3, rng=rng, name="stem"),
            ReLU(),
            DepthwiseConv2D(8, 3, padding=1, rng=rng, name="depthwise"),
            ReLU(),
            Conv2D(8, 16, 1, rng=rng, name="pointwise"),
            ReLU(),
            GlobalAveragePool(),
            Dense(16, classes, rng=rng, name="classifier"),
        ],
        input_shape=IMAGE_SHAPE,
    )


def TinyDepthwiseCNNNoPad(*, classes: int = NUM_CLASSES, seed: int = 42) -> Sequential:
    """Depthwise variant without padding, kept for ablation experiments."""
    rng = np.random.default_rng(seed)
    return Sequential(
        [
            Conv2D(1, 8, 3, rng=rng, name="stem"),
            ReLU(),
            DepthwiseConv2D(8, 3, padding=0, rng=rng, name="depthwise"),
            ReLU(),
            Conv2D(8, 16, 1, rng=rng, name="pointwise"),
            ReLU(),
            GlobalAveragePool(),
            Dense(16, classes, rng=rng, name="classifier"),
        ],
        input_shape=IMAGE_SHAPE,
    )


def SensorMLP(
    *,
    n_features: int = 18,
    hidden: int = 16,
    classes: int = 2,
    seed: int = 42,
) -> Sequential:
    """Sensor-window classifier over per-channel statistics.

    The input is the 18 statistics produced by
    ``mica.preprocessing.sensor_window_features`` for a 64x3 window: six
    values per axis (max, min, mean, standard deviation, peak-to-peak and
    largest sample-to-sample change). Statistics are used instead of the raw
    window because a dense layer cannot learn a position-invariant detector
    from raw samples, which is documented in the reference-model README.
    """
    rng = np.random.default_rng(seed)
    return Sequential(
        [
            Dense(n_features, hidden, rng=rng, name="hidden"),
            ReLU(),
            Dense(hidden, classes, rng=rng, name="classifier"),
        ],
        input_shape=(1, n_features),
    )


def AudioMFCCMLP(
    *,
    n_frames: int = 25,
    n_coeffs: int = 20,
    hidden: int = 16,
    classes: int = 3,
    seed: int = 42,
) -> Sequential:
    """Flattened MFCC-clip baseline: frames*coefficients -> hidden -> classes."""
    rng = np.random.default_rng(seed)
    return Sequential(
        [
            Flatten(),
            Dense(n_frames * n_coeffs, hidden, rng=rng, name="hidden"),
            ReLU(),
            Dense(hidden, classes, rng=rng, name="classifier"),
        ],
        input_shape=(1, n_frames, n_coeffs),
    )


def build_image_models(seed: int = 42) -> dict[str, Sequential]:
    """Return fresh models keyed by a stable comparison name."""
    return {
        "mlp": TinyMLP(seed=seed),
        "cnn": TinyCNN(seed=seed),
        "depthwise-cnn": TinyDepthwiseCNN(seed=seed),
    }


def architecture_spec(name: str, seed: int = 42) -> dict:
    """Serialisable description used in model files and results."""
    return {
        "name": name,
        "seed": seed,
        "input_shape": list(IMAGE_SHAPE),
        "num_classes": NUM_CLASSES,
    }
