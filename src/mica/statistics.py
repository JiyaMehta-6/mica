"""Resampling statistics for benchmark uncertainty.

A single benchmark run produces a point estimate. Reporting only that number
hides two questions: how much would it move under a different sample, and how
large a difference between two configurations can this measurement resolve?

This module answers both with deterministic, dependency-free tools:

* percentile bootstrap confidence intervals for any statistic;
* bootstrap confidence intervals for the difference between two measurements,
  including a paired variant for samples collected in the same session;
* the normal-approximation minimum detectable difference and the sample count
  needed to reach a target difference.

Bootstrap resampling assumes observations are exchangeable within a run. It
does not repair a biased sample, a drifting clock, or a change in the
environment. Those require repeated independent sessions, which the
measurement experiment also reports.
"""

from __future__ import annotations

from statistics import NormalDist
from typing import Callable, Sequence

import numpy as np

Statistic = Callable[[np.ndarray], float]


def _as_samples(values: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64).ravel()
    if array.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite")
    return array


def _bootstrap_indices(
    n: int, resamples: int, rng: np.random.Generator
) -> np.ndarray:
    if resamples < 1:
        raise ValueError("resamples must be >= 1")
    return rng.integers(0, n, size=(resamples, n))


def bootstrap_ci(
    values: np.ndarray,
    statistic: Statistic,
    *,
    resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> dict:
    """Percentile bootstrap interval for ``statistic(values)``.

    Returns the observed value, the lower and upper bounds, the bootstrap
    standard error and the number of resamples. The percentile method is used
    rather than a normal approximation because tail statistics such as P99 are
    skewed.
    """
    array = _as_samples(values, "values")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must lie in (0, 1)")
    point = float(statistic(array))
    rng = np.random.default_rng(seed)
    indices = _bootstrap_indices(array.size, resamples, rng)
    estimates = np.array([statistic(array[index]) for index in indices])
    alpha = 1.0 - confidence
    lower, upper = np.percentile(estimates, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return {
        "value": point,
        "lower": float(lower),
        "upper": float(upper),
        "standard_error": float(np.std(estimates, ddof=1)),
        "resamples": int(resamples),
        "confidence": float(confidence),
    }


def bootstrap_percentile_ci(
    values: np.ndarray,
    percentile: float,
    *,
    resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> dict:
    """Bootstrap interval for a percentile (for example P99 latency)."""
    if not 0.0 < percentile < 100.0:
        raise ValueError("percentile must lie in (0, 100)")
    return bootstrap_ci(
        values,
        lambda sample: float(np.percentile(sample, percentile)),
        resamples=resamples,
        confidence=confidence,
        seed=seed,
    )


def paired_bootstrap_difference(
    first: np.ndarray,
    second: np.ndarray,
    statistic: Statistic,
    *,
    resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> dict:
    """Bootstrap the difference ``statistic(first) - statistic(second)``.

    The samples must have the same length and are resampled together, which
    preserves the pairing created by measuring both configurations in the same
    session. Use this for A/B measurements that share iteration indices.
    """
    a = _as_samples(first, "first")
    b = _as_samples(second, "second")
    if a.size != b.size:
        raise ValueError("paired samples must have the same length")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must lie in (0, 1)")
    point = float(statistic(a) - statistic(b))
    rng = np.random.default_rng(seed)
    indices = _bootstrap_indices(a.size, resamples, rng)
    estimates = np.array(
        [statistic(a[index]) - statistic(b[index]) for index in indices]
    )
    alpha = 1.0 - confidence
    lower, upper = np.percentile(
        estimates, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)]
    )
    return {
        "value": point,
        "lower": float(lower),
        "upper": float(upper),
        "standard_error": float(np.std(estimates, ddof=1)),
        "resamples": int(resamples),
        "confidence": float(confidence),
        "excludes_zero": bool(lower > 0.0 or upper < 0.0),
    }


def minimum_detectable_difference(
    standard_deviation: float,
    samples_per_group: int,
    *,
    alpha: float = 0.05,
    power: float = 0.8,
) -> float:
    """Minimum detectable difference between two independent means.

    Normal approximation for a two-sided test:

        MDE = (z_{1-alpha/2} + z_{power}) * sigma * sqrt(2 / n)

    This is the effect size detected with the stated power. It is a planning
    estimate, not a guarantee for a heavy-tailed statistic such as P99.
    """
    if not np.isfinite(standard_deviation) or standard_deviation < 0.0:
        raise ValueError("standard_deviation must be finite and non-negative")
    if samples_per_group < 2:
        raise ValueError("samples_per_group must be >= 2")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    if not 0.0 < power < 1.0:
        raise ValueError("power must lie in (0, 1)")
    z_alpha = NormalDist().inv_cdf(1.0 - alpha / 2.0)
    z_power = NormalDist().inv_cdf(power)
    return float(
        (z_alpha + z_power)
        * standard_deviation
        * np.sqrt(2.0 / samples_per_group)
    )


def required_samples_for_difference(
    difference: float,
    standard_deviation: float,
    *,
    alpha: float = 0.05,
    power: float = 0.8,
) -> int:
    """Samples per group needed to detect ``difference`` at the stated power."""
    if difference <= 0.0 or not np.isfinite(difference):
        raise ValueError("difference must be finite and positive")
    if not np.isfinite(standard_deviation) or standard_deviation <= 0.0:
        raise ValueError("standard_deviation must be finite and positive")
    z_alpha = NormalDist().inv_cdf(1.0 - alpha / 2.0)
    z_power = NormalDist().inv_cdf(power)
    n = 2.0 * ((z_alpha + z_power) * standard_deviation / difference) ** 2
    return int(np.ceil(n))


def proportion_standard_error(proportion: float, samples: int) -> float:
    """Standard error of a binomial proportion."""
    if not 0.0 <= proportion <= 1.0:
        raise ValueError("proportion must lie in [0, 1]")
    if samples < 1:
        raise ValueError("samples must be >= 1")
    return float(np.sqrt(proportion * (1.0 - proportion) / samples))
