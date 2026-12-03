from __future__ import annotations

import numpy as np
import pytest

from mica.benchmarking import (
    measure_cold_start_ns,
    measure_latency_ns,
    summarize_latency_ms,
)
from mica.datasets import (
    make_sensor_windows,
    make_synthetic_images,
    make_tone_clips,
    train_test_split_arrays,
)
from mica.testing import assert_allclose, load_golden, save_golden, sha256_arrays
from mica.metrics import wilson_interval


def test_wilson_interval_stays_in_unit_range_with_zero_failures() -> None:
    interval = wilson_interval(0, 100)
    assert interval["rate"] == 0.0
    assert interval["lower"] == 0.0
    assert 0.0 < interval["upper"] < 0.05
    with pytest.raises(ValueError):
        wilson_interval(0, 0)
    with pytest.raises(ValueError):
        wilson_interval(11, 10)


def test_latency_summary_ordering() -> None:
    samples = np.linspace(1_000_000, 2_000_000, 100)
    summary = summarize_latency_ms(samples)
    assert summary["count"] == 100
    assert summary["min_ms"] <= summary["p50_ms"] <= summary["p90_ms"] <= summary["p99_ms"]
    assert summary["p99_ms"] <= summary["max_ms"]
    assert summary["mean_ms"] == pytest.approx(1.5)


def test_latency_measurement_returns_requested_samples() -> None:
    samples = measure_latency_ns(lambda: sum(range(10)), iterations=5, warmup=1)
    assert samples.shape == (5,)
    assert np.all(samples >= 0)
    assert measure_cold_start_ns(lambda: None) >= 0


def test_latency_rejects_empty_samples() -> None:
    with pytest.raises(ValueError):
        summarize_latency_ms([])


def test_synthetic_images_are_deterministic_and_balanced() -> None:
    first_x, first_y = make_synthetic_images(n_per_class=10, seed=5)
    second_x, second_y = make_synthetic_images(n_per_class=10, seed=5)
    assert first_x.shape == (30, 8, 8)
    assert np.array_equal(first_y, second_y)
    assert np.array_equal(first_x, second_x)
    assert set(np.unique(first_y)) == {0, 1, 2}
    assert first_x.dtype == np.float32
    assert 0.0 <= float(first_x.min()) and float(first_x.max()) <= 1.0


def test_sensor_windows_have_expected_shape_and_labels() -> None:
    windows, labels = make_sensor_windows(n_normal=4, n_anomaly=2, window_size=32, seed=3)
    assert windows.shape == (6, 32, 3)
    assert labels.shape == (6,)
    assert labels.sum() == 2
    assert windows.dtype == np.float32


def test_tone_clips_are_normalised_audio_like() -> None:
    clips, labels = make_tone_clips(n_per_class=3, duration_s=0.1, sample_rate_hz=2000, seed=9)
    assert clips.shape == (9, 200)
    assert set(np.unique(labels)) == {0, 1, 2}
    assert clips.dtype == np.float32


def test_train_test_split_keeps_alignment_and_balance() -> None:
    x = np.arange(20).reshape(10, 2)
    y = np.arange(10)
    x_train, y_train, x_test, y_test = train_test_split_arrays([x, y], test_fraction=0.2, seed=1)
    assert len(x_train) == 8 and len(x_test) == 2
    assert np.array_equal(x_train[:, 0] // 2, y_train)
    assert np.array_equal(x_test[:, 0] // 2, y_test)


def test_golden_roundtrip_and_digest(tmp_path) -> None:
    arrays = {"a": np.arange(4), "b": np.ones((2, 2), dtype=np.float32)}
    path = tmp_path / "golden.npz"
    save_golden(path, arrays, note="unit test")
    loaded, metadata = load_golden(path)
    assert metadata["note"] == "unit test"
    assert np.array_equal(loaded["a"], arrays["a"])
    assert_allclose(loaded["b"], arrays["b"])
    assert sha256_arrays(loaded) == sha256_arrays(arrays)
