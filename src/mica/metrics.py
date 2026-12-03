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


def wilson_interval(successes: int, total: int, *, z: float = 1.959963984540054) -> dict[str, float]:
    """Wilson score interval for a binomial proportion.

    The normal approximation is unreliable when the observed rate is close to
    0 or 1, which is common in fuzz and soak campaigns. The Wilson interval
    stays inside [0, 1] and behaves sensibly with few failures.
    """
    if total <= 0:
        raise ValueError("total must be > 0")
    if successes < 0 or successes > total:
        raise ValueError("successes must lie in [0, total]")
    proportion = successes / total
    denominator = 1.0 + z * z / total
    centre = (proportion + z * z / (2.0 * total)) / denominator
    half_width = (
        z
        * float(
            np.sqrt(
                proportion * (1.0 - proportion) / total
                + z * z / (4.0 * total * total)
            )
        )
        / denominator
    )
    return {
        "rate": float(proportion),
        "lower": 0.0 if successes == 0 else float(max(0.0, centre - half_width)),
        "upper": 1.0 if successes == total else float(min(1.0, centre + half_width)),
    }
