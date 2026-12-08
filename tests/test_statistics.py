from __future__ import annotations

import numpy as np
import pytest

from mica.statistics import (
    bootstrap_ci,
    bootstrap_percentile_ci,
    minimum_detectable_difference,
    paired_bootstrap_difference,
    proportion_standard_error,
    required_samples_for_difference,
)


def test_bootstrap_ci_contains_mean_and_narrows_with_more_samples() -> None:
    rng = np.random.default_rng(3)
    small = rng.normal(10.0, 2.0, size=40)
    large = rng.normal(10.0, 2.0, size=400)
    small_ci = bootstrap_ci(small, np.mean, resamples=800, seed=7)
    large_ci = bootstrap_ci(large, np.mean, resamples=800, seed=7)
    assert small_ci["lower"] <= small_ci["value"] <= small_ci["upper"]
    assert large_ci["lower"] <= large_ci["value"] <= large_ci["upper"]
    assert large_ci["upper"] - large_ci["lower"] < small_ci["upper"] - small_ci["lower"]
    assert small_ci["standard_error"] > 0.0


def test_percentile_bootstrap_is_deterministic_and_brackets_the_estimate() -> None:
    values = np.arange(1, 201, dtype=np.float64)
    first = bootstrap_percentile_ci(values, 99.0, resamples=500, seed=11)
    second = bootstrap_percentile_ci(values, 99.0, resamples=500, seed=11)
    assert first == second
    assert first["lower"] <= first["value"] <= first["upper"]
    assert first["value"] == pytest.approx(float(np.percentile(values, 99.0)))


def test_paired_bootstrap_difference_detects_shift_and_preserves_null() -> None:
    rng = np.random.default_rng(5)
    baseline = rng.normal(1.0, 0.1, size=300)
    shifted = baseline + 0.5 + rng.normal(0.0, 0.01, size=300)
    result = paired_bootstrap_difference(
        shifted, baseline, np.mean, resamples=600, seed=5
    )
    assert result["value"] > 0.0
    assert result["excludes_zero"]
    null = paired_bootstrap_difference(
        baseline, baseline.copy(), np.mean, resamples=600, seed=5
    )
    assert null["value"] == 0.0
    assert not null["excludes_zero"]


def test_minimum_detectable_difference_and_required_samples_are_consistent() -> None:
    mde = minimum_detectable_difference(1.0, 100)
    assert 0.2 < mde < 0.6
    needed = required_samples_for_difference(mde, 1.0)
    assert 95 <= needed <= 105
    assert minimum_detectable_difference(0.0, 100) == 0.0


def test_statistics_reject_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        bootstrap_ci([], np.mean)
    with pytest.raises(ValueError):
        bootstrap_ci([1.0, np.nan], np.mean)
    with pytest.raises(ValueError):
        bootstrap_percentile_ci([1.0, 2.0], 0.0)
    with pytest.raises(ValueError):
        paired_bootstrap_difference([1.0, 2.0], [1.0], np.mean)
    with pytest.raises(ValueError):
        minimum_detectable_difference(-1.0, 10)
    with pytest.raises(ValueError):
        required_samples_for_difference(0.0, 1.0)
    with pytest.raises(ValueError):
        proportion_standard_error(1.2, 10)
