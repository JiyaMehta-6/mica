"""Train and package the shared reference image model.

This model is used by quantisation, compression, memory, latency, parity and
regression experiments so that they all speak about the same weights and input
shape. It is trained on MICA's deterministic synthetic image generator; the
accuracy is therefore a controlled-task result, not a general vision claim.

Run from the repository root:

    python shared/reference-models/train_reference_models.py
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from mica.datasets import make_synthetic_images, train_test_split_arrays
from mica.nn import TinyCNN, accuracy, train
from mica.nn.architectures import IMAGE_SHAPE, NUM_CLASSES
from mica.paths import SHARED_DIR, relative_to_root

MODEL_DIR = SHARED_DIR / "reference-models"
SEED = 2026
EPOCHS = 80
N_PER_CLASS = 80


def macro_f1(predictions: np.ndarray, labels: np.ndarray, classes: int = NUM_CLASSES) -> float:
    scores = []
    for label in range(classes):
        true_positive = int(np.sum((predictions == label) & (labels == label)))
        false_positive = int(np.sum((predictions == label) & (labels != label)))
        false_negative = int(np.sum((predictions != label) & (labels == label)))
        precision = true_positive / max(1, true_positive + false_positive)
        recall = true_positive / max(1, true_positive + false_negative)
        scores.append(2 * precision * recall / max(1e-12, precision + recall))
    return float(np.mean(scores))


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    images, labels = make_synthetic_images(
        n_per_class=N_PER_CLASS, image_shape=(8, 8), n_classes=NUM_CLASSES, seed=SEED
    )
    images = images[:, None, :, :]
    x_train, y_train, x_test, y_test = train_test_split_arrays(
        [images, labels], test_fraction=0.25, seed=SEED
    )

    model = TinyCNN(seed=SEED)
    history = train(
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

    probabilities = model.predict_proba(x_test)
    predictions = np.argmax(probabilities, axis=1)
    test_accuracy = accuracy(probabilities, y_test)
    model_path = MODEL_DIR / "image-tiny-cnn.npz"
    model.save(
        model_path,
        architecture={
            "builder": "TinyCNN",
            "name": "image-tiny-cnn",
            "input_shape": list(IMAGE_SHAPE),
            "num_classes": NUM_CLASSES,
            "training_seed": SEED,
        },
        metadata={
            "dataset": "mica.datasets.make_synthetic_images",
            "n_per_class": N_PER_CLASS,
            "epochs": EPOCHS,
            "batch_size": 16,
            "learning_rate": 0.01,
            "test_accuracy": test_accuracy,
            "macro_f1": macro_f1(predictions, y_test),
        },
    )

    digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
    manifest = {
        "manifest_version": "1.0",
        "generator": "shared/reference-models/train_reference_models.py",
        "note": (
            "Trained on deterministic synthetic 8x8 images. Accuracy is a "
            "controlled-task result, not a general vision benchmark."
        ),
        "seed": SEED,
        "dataset": {
            "generator": "mica.datasets.make_synthetic_images",
            "n_per_class": N_PER_CLASS,
            "image_shape": [8, 8],
            "classes": NUM_CLASSES,
            "split": "75/25 deterministic",
        },
        "models": {
            "image-tiny-cnn": {
                "file": model_path.name,
                "sha256": digest,
                "input_shape": list(IMAGE_SHAPE),
                "parameters": model.parameter_count(),
                "macs": model.macs()["total_macs"],
                "model_bytes": model_path.stat().st_size,
                "test_accuracy": test_accuracy,
                "macro_f1": macro_f1(predictions, y_test),
                "final_train_loss": history["loss"][-1],
                "kind": "desktop-synthetic",
            }
        },
    }
    (MODEL_DIR / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(f"model: {relative_to_root(model_path)}")
    print(f"test accuracy: {test_accuracy:.4f} | macro F1: {manifest['models']['image-tiny-cnn']['macro_f1']:.4f}")
    print(f"parameters: {model.parameter_count()} | MACs: {model.macs()['total_macs']}")
    print(f"sha256: {digest}")


if __name__ == "__main__":
    main()
