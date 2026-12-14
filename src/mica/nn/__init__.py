"""Small, inspectable neural-network primitives in NumPy.

MICA does not hide the arithmetic behind a framework for experiments where the
arithmetic is the subject. These layers are intentionally limited: 2-D
convolution, depthwise convolution, dense, ReLU, flatten and global average
pooling — enough to build the reference image model and to study quantisation,
pruning, memory and latency.

Everything is float32 forward/backward efficient enough for 8x8 inputs on a
laptop CPU. They are reference implementations, not production inference
kernels.
"""

from .architectures import (
    AudioMFCCMLP,
    SensorMLP,
    TinyCNN,
    TinyDepthwiseCNN,
    TinyMLP,
    build_image_models,
)
from .layers import (
    Conv2D,
    Dense,
    DepthwiseConv2D,
    Flatten,
    GlobalAveragePool,
    Layer,
    ReLU,
)
from .model import Sequential
from .training import SGD, Adam, accuracy, cross_entropy, predict, train

__all__ = [
    "AudioMFCCMLP",
    "Conv2D",
    "Dense",
    "DepthwiseConv2D",
    "Flatten",
    "GlobalAveragePool",
    "Layer",
    "ReLU",
    "SGD",
    "SensorMLP",
    "Sequential",
    "TinyCNN",
    "TinyDepthwiseCNN",
    "TinyMLP",
    "accuracy",
    "build_image_models",
    "cross_entropy",
    "predict",
    "train",
]
