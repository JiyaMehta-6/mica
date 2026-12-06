"""End-to-end image classification with the committed reference CNN.

Pipeline: synthetic 8x8 image -> channel dimension -> TinyCNN -> softmax ->
argmax -> accuracy and confusion matrix. The script writes ``results.json``
next to itself and prints a short summary.

This is a controlled pipeline check on synthetic data, not a vision benchmark.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from mica.datasets import make_synthetic_images
from mica.metrics import accuracy, confusion_matrix, macro_f1
from mica.reference_models import load_reference_model

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results.json"
CLASS_NAMES = ["horizontal", "vertical", "diagonal"]


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / np.sum(exponentials, axis=1, keepdims=True)


def main() -> dict:
    model, metadata = load_reference_model("image-tiny-cnn")
    images, labels = make_synthetic_images(150, noise=0.15, seed=99)
    inputs = images[:, None, :, :]

    logits = model.forward(inputs, cache=False)
    probabilities = softmax(logits)
    predictions = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)

    matrix = confusion_matrix(predictions, labels, num_classes=3)
    per_class = {
        name: accuracy(predictions[labels == index], labels[labels == index])
        for index, name in enumerate(CLASS_NAMES)
    }
    document = {
        "example": "image-classification",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "measurement_kind": "desktop",
        "model": "image-tiny-cnn",
        "model_sha256": metadata.get("sha256"),
        "samples": int(len(labels)),
        "classes": CLASS_NAMES,
        "accuracy": accuracy(predictions, labels),
        "macro_f1": macro_f1(predictions, labels, num_classes=3),
        "mean_confidence": float(np.mean(confidence)),
        "min_confidence": float(np.min(confidence)),
        "per_class_accuracy": per_class,
        "confusion_matrix": matrix.tolist(),
        "note": (
            "Synthetic 8x8 patterns and a 1,299-parameter model on a desktop CPU. "
            "Not a vision benchmark or an MCU measurement."
        ),
    }
    RESULTS.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")

    print(f"Image classification - {document['samples']} synthetic 8x8 images")
    print(f"  accuracy:        {document['accuracy']:.4f}")
    print(f"  macro F1:        {document['macro_f1']:.4f}")
    print(f"  mean confidence: {document['mean_confidence']:.4f}")
    print("  per class:")
    for name, value in per_class.items():
        print(f"    {name:<10} {value:.4f}")
    print("  confusion matrix (rows=true, cols=predicted):")
    for name, row in zip(CLASS_NAMES, matrix):
        print(f"    {name:<10} {row.tolist()}")
    print(f"  result: {RESULTS.relative_to(HERE.parent.parent)}")
    return document


if __name__ == "__main__":
    main()
