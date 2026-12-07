"""Robustness helpers: uncertainty scores, missing data and detection metrics.

The functions here are deliberately small and inspectable:

* calibrated softmax, log-sum-exp and energy scores for out-of-distribution
  detection;
* deterministic missing-data masks for random pixels, whole rows and blocks,
  with zero or observed-mean filling;
* AUROC and true-positive-rate-at-fixed-false-positive-rate, with explicit tie
  handling.

They do not train anything and they do not measure hardware. They exist so that
robustness claims can be reproduced from committed inputs and results.
"""

from __future__ import annotations

import numpy as np


def _as_2d(values: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError(f"{name} must be a 2-D array of shape (samples, scores)")
    if array.shape[0] < 1 or array.shape[1] < 1:
        raise ValueError(f"{name} must not be empty")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite")
    return array


def softmax(logits: np.ndarray) -> np.ndarray:
    """Row-wise softmax, stable against large logits."""
    array = _as_2d(logits, "logits")
    shifted = array - np.max(array, axis=1, keepdims=True)
    exponentiated = np.exp(shifted)
    return exponentiated / np.sum(exponentiated, axis=1, keepdims=True)


def logsumexp(logits: np.ndarray) -> np.ndarray:
    """Row-wise log-sum-exp, stable against large logits."""
    array = _as_2d(logits, "logits")
    maximum = np.max(array, axis=1)
    shifted = array - maximum[:, None]
    return maximum + np.log(np.sum(np.exp(shifted), axis=1))


def max_softmax(logits: np.ndarray) -> np.ndarray:
    """Largest softmax probability for each row (higher means more in-distribution)."""
    return np.max(softmax(logits), axis=1)


def max_logit(logits: np.ndarray) -> np.ndarray:
    """Largest raw logit for each row (higher means more in-distribution)."""
    return np.max(_as_2d(logits, "logits"), axis=1)


def energy_score(logits: np.ndarray, *, temperature: float = 1.0) -> np.ndarray:
    """Energy score ``−T · logsumexp(logits / T)``.

    Higher values indicate more out-of-distribution. This is the score from
    Liu et al. (2020); with ``T = 1`` it is simply the negative log-sum-exp.
    """
    if temperature <= 0.0 or not np.isfinite(temperature):
        raise ValueError("temperature must be finite and positive")
    return -temperature * logsumexp(
        _as_2d(logits, "logits") / temperature
    )


def predictive_entropy(probabilities: np.ndarray) -> np.ndarray:
    """Shannon entropy of each row's predictive distribution, in nats."""
    array = _as_2d(probabilities, "probabilities")
    if np.any(array < 0.0) or np.any(array > 1.0):
        raise ValueError("probabilities must lie in [0, 1]")
    return -np.sum(array * np.log(np.clip(array, 1e-12, None)), axis=1)


def negative_log_likelihood(
    logits: np.ndarray,
    labels: np.ndarray,
    *,
    temperature: float = 1.0,
) -> float:
    """Mean negative log-likelihood after temperature scaling.

    ``p = softmax(logits / T)``; the NLL is the average ``-log p[label]``.
    """
    array = _as_2d(logits, "logits")
    labels = np.asarray(labels, dtype=np.int64).ravel()
    if labels.size != array.shape[0]:
        raise ValueError("labels must have one entry per logit row")
    if np.any(labels < 0) or np.any(labels >= array.shape[1]):
        raise ValueError("labels must be valid class indices")
    if temperature <= 0.0 or not np.isfinite(temperature):
        raise ValueError("temperature must be finite and positive")
    scaled = array / temperature
    maximum = np.max(scaled, axis=1)
    log_sum_exp = maximum + np.log(
        np.sum(np.exp(scaled - maximum[:, None]), axis=1)
    )
    selected = scaled[np.arange(array.shape[0]), labels]
    return float(np.mean(log_sum_exp - selected))


def fit_temperature(
    logits: np.ndarray,
    labels: np.ndarray,
    *,
    minimum: float = 0.05,
    maximum: float = 20.0,
    grid_points: int = 400,
) -> dict[str, float]:
    """Choose a single temperature by minimising validation NLL on a grid.

    A deterministic log-spaced grid is used instead of an optimiser so the
    result does not depend on an initial value or a convergence tolerance. The
    returned temperature is the best grid point; report the grid so the
    resolution is visible.
    """
    if minimum <= 0.0 or maximum <= minimum:
        raise ValueError("require 0 < minimum < maximum")
    if grid_points < 3:
        raise ValueError("grid_points must be >= 3")
    array = _as_2d(logits, "logits")
    labels = np.asarray(labels, dtype=np.int64).ravel()
    if labels.size != array.shape[0]:
        raise ValueError("labels must have one entry per logit row")

    grid = np.logspace(
        np.log10(minimum), np.log10(maximum), int(grid_points)
    )
    losses = np.array(
        [negative_log_likelihood(array, labels, temperature=float(t)) for t in grid]
    )
    best = int(np.argmin(losses))
    return {
        "temperature": float(grid[best]),
        "nll": float(losses[best]),
        "grid_min": float(minimum),
        "grid_max": float(maximum),
        "grid_points": int(grid_points),
    }


def auroc(positive_scores: np.ndarray, negative_scores: np.ndarray) -> float:
    """Area under the ROC curve for scores where higher means positive.

    Ties between a positive and a negative sample count as one half. The
    Mann–Whitney formulation is used, so the result does not depend on a
    particular threshold grid.
    """
    positive = np.asarray(positive_scores, dtype=np.float64).ravel()
    negative = np.asarray(negative_scores, dtype=np.float64).ravel()
    if positive.size < 1 or negative.size < 1:
        raise ValueError("both score sets must be non-empty")
    if not np.all(np.isfinite(positive)) or not np.all(np.isfinite(negative)):
        raise ValueError("scores must be finite")

    combined = np.concatenate([positive, negative])
    order = np.argsort(combined, kind="mergesort")
    ranks = np.empty(combined.size, dtype=np.float64)
    ranks[order] = np.arange(1, combined.size + 1, dtype=np.float64)

    unique, inverse, counts = np.unique(
        combined, return_inverse=True, return_counts=True
    )
    rank_sums = np.zeros(unique.size, dtype=np.float64)
    np.add.at(rank_sums, inverse, ranks)
    average_ranks = rank_sums / counts
    ranks = average_ranks[inverse]

    positive_rank_sum = float(np.sum(ranks[: positive.size]))
    statistic = positive_rank_sum - positive.size * (positive.size + 1) / 2.0
    return float(statistic / (positive.size * negative.size))


def tpr_at_fpr(
    positive_scores: np.ndarray,
    negative_scores: np.ndarray,
    *,
    fpr: float = 0.05,
) -> dict[str, float]:
    """True-positive rate at a threshold chosen for a fixed false-positive rate.

    The threshold is the ``1 − fpr`` quantile of the negative scores. Scores
    strictly above it are called positive, which makes the measured false
    positive rate at most ``fpr`` on the supplied negatives.
    """
    if not 0.0 < fpr < 1.0:
        raise ValueError("fpr must lie strictly between 0 and 1")
    positive = np.asarray(positive_scores, dtype=np.float64).ravel()
    negative = np.asarray(negative_scores, dtype=np.float64).ravel()
    if positive.size < 1 or negative.size < 1:
        raise ValueError("both score sets must be non-empty")
    threshold = float(np.quantile(negative, 1.0 - fpr, method="higher"))
    measured_fpr = float(np.mean(negative > threshold))
    tpr = float(np.mean(positive > threshold))
    return {
        "threshold": threshold,
        "tpr": tpr,
        "measured_fpr": measured_fpr,
    }


def mask_arrays(
    shape: tuple[int, int, int, int],
    fraction: float,
    rng: np.random.Generator,
    *,
    mode: str = "pixels",
) -> np.ndarray:
    """Boolean missing-data mask for ``(n, c, h, w)`` inputs.

    Modes:

    * ``pixels`` — each element is missing independently with probability
      ``fraction``;
    * ``rows`` — whole spatial rows are missing, all channels at once;
    * ``block`` — a square block of side ``round(sqrt(fraction) · min(h, w))``
      is removed from each sample at a random position.

    The returned mask is deterministic for a given generator and fraction.
    """
    if len(shape) != 4:
        raise ValueError("shape must be (n, c, h, w)")
    n, channels, height, width = (int(value) for value in shape)
    if min(n, channels, height, width) < 1:
        raise ValueError("all dimensions must be positive")
    if not 0.0 <= fraction <= 1.0 or not np.isfinite(fraction):
        raise ValueError("fraction must lie in [0, 1]")

    mask = np.zeros((n, channels, height, width), dtype=bool)
    if fraction == 0.0:
        return mask

    if mode == "pixels":
        return rng.random((n, channels, height, width)) < fraction

    if mode == "rows":
        rows_to_drop = int(round(fraction * height))
        rows_to_drop = min(max(rows_to_drop, 1), height)
        for sample in range(n):
            for channel in range(channels):
                rows = rng.choice(height, rows_to_drop, replace=False)
                mask[sample, channel, rows, :] = True
        return mask

    if mode == "block":
        side = int(round(np.sqrt(fraction) * min(height, width)))
        side = min(max(side, 1), min(height, width))
        for sample in range(n):
            top = int(rng.integers(0, height - side + 1))
            left = int(rng.integers(0, width - side + 1))
            mask[sample, :, top : top + side, left : left + side] = True
        return mask

    raise ValueError("mode must be 'pixels', 'rows' or 'block'")


def fill_masked(
    images: np.ndarray,
    masks: np.ndarray,
    *,
    fill: str = "zero",
) -> np.ndarray:
    """Fill masked inputs with zero or the observed per-sample mean.

    ``images`` must have shape ``(n, c, h, w)`` and ``masks`` the same shape.
    With mean filling, the mean is taken over all unmasked elements of a
    sample across channels and space. A fully masked sample is filled with
    zero rather than NaN.
    """
    array = np.asarray(images, dtype=np.float32)
    mask = np.asarray(masks)
    if array.shape != mask.shape:
        raise ValueError("images and masks must have the same shape")
    if array.ndim != 4:
        raise ValueError("images must have shape (n, c, h, w)")
    if mask.dtype != bool:
        raise ValueError("masks must be boolean")

    if fill == "zero":
        return np.where(mask, np.float32(0.0), array).astype(np.float32)

    if fill == "mean":
        observed = np.where(mask, np.float32(0.0), array)
        counts = np.sum(~mask, axis=(1, 2, 3), keepdims=True)
        sums = np.sum(observed, axis=(1, 2, 3), keepdims=True)
        means = np.divide(
            sums,
            counts,
            out=np.zeros_like(sums, dtype=np.float64),
            where=counts > 0,
        )
        return np.where(mask, means, array).astype(np.float32)

    raise ValueError("fill must be 'zero' or 'mean'")
