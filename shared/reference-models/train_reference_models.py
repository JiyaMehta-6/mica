"""Train and package the shared reference models.

Three models are produced, one per input family, so that experiments in
different domains speak about the same weights and input shapes:

* ``image-tiny-cnn``  - 8x8 synthetic image classification (the original model).
* ``sensor-mlp``      - six per-channel statistics of a 64x3 window, normal vs
  anomaly.
* ``audio-mfcc-mlp``  - 25 frames x 20 MFCC coefficients, 3-class tone burst.

All three are trained on MICA's deterministic synthetic generators, so the
reported accuracies are controlled-task results, not general capability claims.

Regeneration is idempotent: a model file is rewritten only when the trained
weights differ from the committed ones, which keeps already-published digests
and downstream results stable when nothing has changed.

Run from the repository root:

    python shared/reference-models/train_reference_models.py
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from mica.datasets import (
    make_sensor_windows,
    make_synthetic_images,
    make_tone_clips,
    train_test_split_arrays,
)
from mica.nn import AudioMFCCMLP, SensorMLP, TinyCNN, accuracy, train
from mica.nn.architectures import IMAGE_SHAPE, NUM_CLASSES
from mica.paths import SHARED_DIR, relative_to_root
from mica.preprocessing import MFCCConfig, mfcc, sensor_window_features
from mica.reference_models import load_model_file

MODEL_DIR = SHARED_DIR / "reference-models"
SEED = 2026
EPOCHS = 80
N_PER_CLASS = 80

# Sensor window model: six statistics per axis of a 64x3 window, binary
# normal/anomaly. Balanced classes so both outcomes are represented.
SENSOR_WINDOW = 64
SENSOR_CHANNELS = 3
SENSOR_CLASSES = 2
SENSOR_FEATURES = 6 * SENSOR_CHANNELS
SENSOR_N_NORMAL = 400
SENSOR_N_ANOMALY = 400
SENSOR_HIDDEN = 16

# Audio model: 1 s tone clips at 4 kHz, 40 ms non-overlapping frames.
TONE_N_PER_CLASS = 60
TONE_DURATION_S = 1.0
TONE_SAMPLE_RATE = 4000
FRAME_LENGTH = 160
HOP_LENGTH = 160
AUDIO_FRAMES = 25
AUDIO_COEFFS = 20
AUDIO_CLASSES = 3
AUDIO_HIDDEN = 16


def macro_f1(predictions: np.ndarray, labels: np.ndarray, classes: int) -> float:
    scores = []
    for label in range(classes):
        true_positive = int(np.sum((predictions == label) & (labels == label)))
        false_positive = int(np.sum((predictions == label) & (labels != label)))
        false_negative = int(np.sum((predictions != label) & (labels == label)))
        precision = true_positive / max(1, true_positive + false_positive)
        recall = true_positive / max(1, true_positive + false_negative)
        scores.append(2 * precision * recall / max(1e-12, precision + recall))
    return float(np.mean(scores))


def _weights_match(model, path: Path, builder: str) -> bool:
    """True when the committed file already holds these exact weights."""
    if not path.exists():
        return False
    try:
        existing, architecture, _ = load_model_file(path)
    except (OSError, ValueError, KeyError):
        return False
    if architecture.get("builder") != builder:
        return False
    current, saved = model.state_dict(), existing.state_dict()
    if current.keys() != saved.keys():
        return False
    return all(np.array_equal(current[key], saved[key]) for key in current)


def _store(
    model,
    *,
    filename: str,
    name: str,
    builder: str,
    input_shape: tuple[int, ...],
    num_classes: int,
    metadata: dict,
    final_train_loss: float,
    dataset: dict,
) -> dict:
    """Save a model unless the committed file already matches, then describe it."""
    path = MODEL_DIR / filename
    if not _weights_match(model, path, builder):
        model.save(
            path,
            architecture={
                "builder": builder,
                "name": name,
                "input_shape": list(input_shape),
                "num_classes": num_classes,
                "training_seed": SEED,
            },
            metadata=metadata,
        )
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return {
        "file": filename,
        "sha256": digest,
        "input_shape": list(input_shape),
        "parameters": model.parameter_count(),
        "macs": model.macs()["total_macs"],
        "model_bytes": path.stat().st_size,
        "test_accuracy": metadata["test_accuracy"],
        "macro_f1": metadata["macro_f1"],
        "final_train_loss": final_train_loss,
        "kind": "desktop-synthetic",
        "dataset": dataset,
    }


def _evaluate(model, x_test: np.ndarray, y_test: np.ndarray) -> tuple[float, np.ndarray]:
    probabilities = model.predict_proba(x_test)
    predictions = np.argmax(probabilities, axis=1)
    return accuracy(probabilities, y_test), predictions


def _fit(model, x_train, y_train, x_test, y_test) -> dict:
    return train(
        model,
        x_train,
        y_train,
        epochs=EPOCHS,
        batch_size=16,
        learning_rate=1e-2,
        seed=SEED,
        x_val=x_test,
        y_val=y_test,
        verbose=True,
    )


def train_image_model() -> dict:
    images, labels = make_synthetic_images(
        n_per_class=N_PER_CLASS, image_shape=(8, 8), n_classes=NUM_CLASSES, seed=SEED
    )
    images = images[:, None, :, :]
    x_train, y_train, x_test, y_test = train_test_split_arrays(
        [images, labels], test_fraction=0.25, seed=SEED
    )

    model = TinyCNN(seed=SEED)
    history = _fit(model, x_train, y_train, x_test, y_test)
    test_accuracy, predictions = _evaluate(model, x_test, y_test)
    metadata = {
        "dataset": "mica.datasets.make_synthetic_images",
        "n_per_class": N_PER_CLASS,
        "epochs": EPOCHS,
        "batch_size": 16,
        "learning_rate": 0.01,
        "test_accuracy": test_accuracy,
        "macro_f1": macro_f1(predictions, y_test, NUM_CLASSES),
    }
    return _store(
        model,
        filename="image-tiny-cnn.npz",
        name="image-tiny-cnn",
        builder="TinyCNN",
        input_shape=IMAGE_SHAPE,
        num_classes=NUM_CLASSES,
        metadata=metadata,
        final_train_loss=history["loss"][-1],
        dataset={
            "generator": "mica.datasets.make_synthetic_images",
            "n_per_class": N_PER_CLASS,
            "image_shape": [8, 8],
            "classes": NUM_CLASSES,
            "split": "75/25 deterministic",
        },
    )


def train_sensor_model() -> dict:
    windows, labels = make_sensor_windows(
        n_normal=SENSOR_N_NORMAL,
        n_anomaly=SENSOR_N_ANOMALY,
        window_size=SENSOR_WINDOW,
        n_channels=SENSOR_CHANNELS,
        seed=SEED,
    )
    statistics = np.stack([sensor_window_features(window) for window in windows])
    x_train, y_train, x_test, y_test = train_test_split_arrays(
        [statistics, labels], test_fraction=0.25, seed=SEED
    )

    model = SensorMLP(
        n_features=SENSOR_FEATURES, hidden=SENSOR_HIDDEN, classes=SENSOR_CLASSES, seed=SEED
    )
    history = _fit(model, x_train, y_train, x_test, y_test)
    test_accuracy, predictions = _evaluate(model, x_test, y_test)
    return _store(
        model,
        filename="sensor-mlp.npz",
        name="sensor-mlp",
        builder="SensorMLP",
        input_shape=(1, SENSOR_FEATURES),
        num_classes=SENSOR_CLASSES,
        metadata={
            "dataset": "mica.datasets.make_sensor_windows + mica.preprocessing.sensor_window_features",
            "n_normal": SENSOR_N_NORMAL,
            "n_anomaly": SENSOR_N_ANOMALY,
            "window_size": SENSOR_WINDOW,
            "n_channels": SENSOR_CHANNELS,
            "features": "6 per-channel statistics",
            "epochs": EPOCHS,
            "batch_size": 16,
            "learning_rate": 0.01,
            "test_accuracy": test_accuracy,
            "macro_f1": macro_f1(predictions, y_test, SENSOR_CLASSES),
        },
        final_train_loss=history["loss"][-1],
        dataset={
            "generator": "mica.datasets.make_sensor_windows",
            "features": "mica.preprocessing.sensor_window_features",
            "n_normal": SENSOR_N_NORMAL,
            "n_anomaly": SENSOR_N_ANOMALY,
            "window_size": SENSOR_WINDOW,
            "n_channels": SENSOR_CHANNELS,
            "feature_vector": SENSOR_FEATURES,
            "classes": SENSOR_CLASSES,
            "split": "75/25 deterministic",
        },
    )


def train_audio_model() -> dict:
    clips, labels = make_tone_clips(
        TONE_N_PER_CLASS,
        duration_s=TONE_DURATION_S,
        sample_rate_hz=TONE_SAMPLE_RATE,
        n_classes=AUDIO_CLASSES,
        seed=SEED,
    )
    config = MFCCConfig(
        sample_rate=float(TONE_SAMPLE_RATE),
        frame_length=FRAME_LENGTH,
        hop_length=HOP_LENGTH,
        n_fft=FRAME_LENGTH,
        n_mfcc=AUDIO_COEFFS,
    )
    features = np.stack([mfcc(clip, config) for clip in clips]).astype(np.float32)
    if features.shape[1:] != (AUDIO_FRAMES, AUDIO_COEFFS):
        raise AssertionError(
            f"expected {(AUDIO_FRAMES, AUDIO_COEFFS)} MFCC frames, got {features.shape[1:]}"
        )

    x_train, y_train, x_test, y_test = train_test_split_arrays(
        [features, labels], test_fraction=0.25, seed=SEED
    )
    model = AudioMFCCMLP(
        n_frames=AUDIO_FRAMES,
        n_coeffs=AUDIO_COEFFS,
        hidden=AUDIO_HIDDEN,
        classes=AUDIO_CLASSES,
        seed=SEED,
    )
    history = _fit(model, x_train, y_train, x_test, y_test)
    test_accuracy, predictions = _evaluate(model, x_test, y_test)
    return _store(
        model,
        filename="audio-mfcc-mlp.npz",
        name="audio-mfcc-mlp",
        builder="AudioMFCCMLP",
        input_shape=(1, AUDIO_FRAMES, AUDIO_COEFFS),
        num_classes=AUDIO_CLASSES,
        metadata={
            "dataset": "mica.datasets.make_tone_clips + mica.preprocessing.mfcc",
            "n_per_class": TONE_N_PER_CLASS,
            "duration_s": TONE_DURATION_S,
            "sample_rate_hz": TONE_SAMPLE_RATE,
            "frame_length": FRAME_LENGTH,
            "hop_length": HOP_LENGTH,
            "n_mfcc": AUDIO_COEFFS,
            "epochs": EPOCHS,
            "batch_size": 16,
            "learning_rate": 0.01,
            "test_accuracy": test_accuracy,
            "macro_f1": macro_f1(predictions, y_test, AUDIO_CLASSES),
        },
        final_train_loss=history["loss"][-1],
        dataset={
            "generator": "mica.datasets.make_tone_clips",
            "features": "mica.preprocessing.mfcc",
            "n_per_class": TONE_N_PER_CLASS,
            "duration_s": TONE_DURATION_S,
            "sample_rate_hz": TONE_SAMPLE_RATE,
            "frame_length": FRAME_LENGTH,
            "hop_length": HOP_LENGTH,
            "n_mfcc": AUDIO_COEFFS,
            "classes": AUDIO_CLASSES,
            "split": "75/25 deterministic",
        },
    )


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    entries = {
        "image-tiny-cnn": train_image_model(),
        "sensor-mlp": train_sensor_model(),
        "audio-mfcc-mlp": train_audio_model(),
    }

    manifest = {
        "manifest_version": "1.0",
        "generator": "shared/reference-models/train_reference_models.py",
        "note": (
            "Trained on deterministic synthetic data: 8x8 images, sensor "
            "windows and tone clips. Accuracy is a controlled-task result, "
            "not a general benchmark."
        ),
        "seed": SEED,
        "dataset": {
            "generator": "mica.datasets.make_synthetic_images",
            "n_per_class": N_PER_CLASS,
            "image_shape": [8, 8],
            "classes": NUM_CLASSES,
            "split": "75/25 deterministic",
        },
        "models": entries,
    }
    (MODEL_DIR / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )

    for name, entry in entries.items():
        print(f"{name}:")
        print(f"  file:       {relative_to_root(MODEL_DIR / entry['file'])}")
        print(f"  parameters: {entry['parameters']} | MACs: {entry['macs']}")
        print(f"  test accuracy: {entry['test_accuracy']:.4f} | macro F1: {entry['macro_f1']:.4f}")
        print(f"  sha256:     {entry['sha256']}")


if __name__ == "__main__":
    main()
