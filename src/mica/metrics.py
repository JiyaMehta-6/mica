"""Task metrics used across experiments."""

from __future__ import annotations

import numpy as np


def accuracy(predictions: np.ndarray, labels: np.ndarray) -> float:
    predictions = np.asarray(predictions)
    labels = np.asarray(labels)
    if predictions.shape != labels.shape:
        raise ValueError("predictions and labels must have the same shape")
    return float(np.mean(predictions == labels))


def confusion_matrix(
    predictions: np.ndarray,
    labels: np.ndarray,
    *,
    num_classes: int | None = None,
) -> np.ndarray:
    labels = np.asarray(labels, dtype=np.int64)
    predictions = np.asarray(predictions, dtype=np.int64)
    classes = num_classes or int(max(labels.max(), predictions.max())) + 1
    matrix = np.zeros((classes, classes), dtype=np.int64)
    for truth, prediction in zip(labels, predictions, strict=True):
        matrix[truth, prediction] += 1
    return matrix


def macro_f1(
    predictions: np.ndarray,
    labels: np.ndarray,
    *,
    num_classes: int | None = None,
) -> float:
    """Macro-averaged F1 with zero division defined as zero."""
    matrix = confusion_matrix(predictions, labels, num_classes=num_classes)
    scores = []
    for label in range(matrix.shape[0]):
        true_positive = matrix[label, label]
        false_positive = matrix[:, label].sum() - true_positive
        false_negative = matrix[label, :].sum() - true_positive
        precision = true_positive / max(1, true_positive + false_positive)
        recall = true_positive / max(1, true_positive + false_negative)
        scores.append(2 * precision * recall / max(1e-12, precision + recall))
    return float(np.mean(scores))


def expected_calibration_error(
    probabilities: np.ndarray,
    labels: np.ndarray,
    *,
    bins: int = 10,
) -> float:
    """Standard binned expected calibration error."""
    probabilities = np.asarray(probabilities, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    confidence = probabilities.max(axis=1)
    predictions = probabilities.argmax(axis=1)
    correct = (predictions == labels).astype(np.float64)
    edges = np.linspace(0.0, 1.0, bins + 1)
    error = 0.0
    for lower, upper in zip(edges[:-1], edges[1:], strict=True):
        mask = (confidence > lower) & (confidence <= upper)
        if not np.any(mask):
            continue
        gap = abs(confidence[mask].mean() - correct[mask].mean())
        error += gap * mask.mean()
    return float(error)
