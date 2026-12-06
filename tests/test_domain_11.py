from __future__ import annotations

import json

import numpy as np
import pytest

from mica.fusion import (
    KalmanFilter1D,
    complementary_filter,
    cross_correlation_delay,
    integrate_gyro,
    resample_linear,
    run_kalman,
    sample_multitone,
    simulate_orientation,
    synthetic_multisensor_dataset,
)
from mica.paths import REPO_ROOT

DOMAIN = REPO_ROOT / "11-sensor-fusion"


def load_result(slug: str) -> dict:
    path = DOMAIN / "experiments" / slug / "results" / "latest.json"
    assert path.exists(), f"missing committed result: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


def test_simulated_orientation_shapes_and_truth() -> None:
    stream = simulate_orientation(
        200,
        sample_period=0.01,
        amplitude_deg=10.0,
        frequency_hz=0.5,
        drift_deg_per_s=0.0,
        gyro_bias_deg_per_s=0.0,
        gyro_noise_deg_per_s=0.0,
        accel_noise_deg=0.0,
        seed=1,
    )
    assert stream.time.shape == (200,)
    assert stream.truth.shape == (200,)
    assert stream.gyro_rate.shape == (200,)
    assert stream.accel_angle.shape == (200,)
    assert np.allclose(stream.accel_angle, stream.truth)
    # The gyro is the derivative of the analytic truth.
    derivative = np.gradient(stream.truth, 0.01)
    assert np.max(np.abs(stream.gyro_rate[5:-5] - derivative[5:-5])) < 1e-2

    with pytest.raises(ValueError):
        simulate_orientation(1)
    with pytest.raises(ValueError):
        simulate_orientation(10, sample_period=0.0)


def test_gyro_integration_and_complementary_endpoints() -> None:
    rates = np.array([0.0, 0.1, 0.2, 0.3])
    integrated = integrate_gyro(rates, 0.5, initial=1.0)
    assert integrated.tolist() == pytest.approx([1.0, 1.05, 1.15, 1.3])

    accel = np.array([0.0, 1.0, 2.0, 3.0])
    assert np.allclose(
        complementary_filter(accel, rates, 0.0, 0.5),
        accel,
    )
    pure = complementary_filter(accel, rates, 1.0, 0.5, initial=0.5)
    assert pure[0] == 0.5
    assert pure[1] == pytest.approx(0.55)
    assert pure[-1] == pytest.approx(0.80)

    with pytest.raises(ValueError):
        complementary_filter(accel, rates[:-1], 0.5, 0.5)
    with pytest.raises(ValueError):
        complementary_filter(accel, rates, 1.5, 0.5)
    with pytest.raises(ValueError):
        integrate_gyro(np.array([]), 0.5)


def test_kalman_filter_converges_to_clean_measurement() -> None:
    accel = np.full(400, 5.0)
    gyro = np.zeros(400)
    estimate = run_kalman(gyro, accel, 0.01, q_angle=1e-3, r_measure=1.0)
    assert abs(estimate[-1] - 5.0) < 0.05
    assert abs(estimate[10] - 5.0) < 0.2

    kalman = KalmanFilter1D(angle=0.0)
    kalman.predict(0.0, 0.01)
    assert np.isfinite(kalman.covariance).all()
    value = kalman.step(0.0, 1.0, 0.01)
    assert np.isfinite(value)
    kalman.reset()
    assert kalman.angle == 0.0

    with pytest.raises(ValueError):
        KalmanFilter1D(r_measure=0.0)
    with pytest.raises(ValueError):
        run_kalman(gyro, accel[:-1], 0.01)


def test_cross_correlation_recovers_integer_lag() -> None:
    reference = np.sin(np.linspace(0.0, 20.0, 300))
    measured = np.concatenate([np.zeros(4), reference[:-4]])
    assert cross_correlation_delay(reference, measured, 10) == 4
    assert cross_correlation_delay(reference, reference, 10) == 0

    leading = np.concatenate([reference[4:], np.zeros(4)])
    assert cross_correlation_delay(reference, leading, 10) == -4

    with pytest.raises(ValueError):
        cross_correlation_delay(reference, measured[:-1], 10)
    with pytest.raises(ValueError):
        cross_correlation_delay(reference, measured, 300)
    with pytest.raises(ValueError):
        cross_correlation_delay(np.zeros(10), np.zeros(10), 2)


def test_resampling_and_multitone() -> None:
    signal = np.arange(21, dtype=np.float64)
    same = resample_linear(signal, 10.0, 10.0)
    assert np.allclose(same, signal)
    doubled = resample_linear(signal, 10.0, 20.0)
    assert doubled.size == 41
    assert doubled[0] == pytest.approx(0.0)
    assert doubled[-1] == pytest.approx(20.0)

    times = np.array([0.0, 0.25, 0.5])
    values = sample_multitone([1.0], [2.0], [0.0], times)
    assert values.tolist() == pytest.approx([0.0, 2.0, 0.0])
    with pytest.raises(ValueError):
        sample_multitone([1.0], [1.0, 2.0], [0.0], times)
    with pytest.raises(ValueError):
        resample_linear(np.array([1.0]), 10.0, 20.0)


def test_multisensor_dataset_layout() -> None:
    data = synthetic_multisensor_dataset(
        20, n_classes=3, features=2, noise_a=0.1, noise_b=0.1, seed=5
    )
    assert data["sensor_a"].shape == (60, 2)
    assert data["sensor_b"].shape == (60, 2)
    assert data["labels"].shape == (60,)
    assert np.bincount(data["labels"]).tolist() == [20, 20, 20]
    assert data["centres"].shape == (3, 2)
    assert data["sensor_a"].dtype == np.float32

    with pytest.raises(ValueError):
        synthetic_multisensor_dataset(0)


def test_complementary_result_tradeoff() -> None:
    result = load_result("complementary-filter")
    metrics = result["metrics"]
    assert metrics["best_alpha"]["value"] == 0.95
    assert metrics["best_rmse"]["value"] < 0.5
    assert metrics["accel_only_rmse"]["value"] < 2.1
    assert metrics["gyro_only_rmse"]["value"] > 5.0
    assert metrics["gyro_final_drift"]["value"] > 10.0
    assert metrics["alpha_0_98_rmse"]["value"] > metrics["best_rmse"]["value"]
    rows = {row.get("alpha"): row for row in result["measurements"] if row["kind"] == "alpha"}
    assert rows[0.98]["max_abs_error_deg"] < rows[0.95]["max_abs_error_deg"]


def test_kalman_result_beats_complementary_on_held_out() -> None:
    result = load_result("kalman-filter")
    metrics = result["metrics"]
    assert metrics["tuning_cases"]["value"] == 15
    assert metrics["tuning_seed"]["value"] == 2026
    assert metrics["evaluation_seed"]["value"] == 777
    assert metrics["best_q_angle"]["value"] == 0.01
    assert metrics["kalman_eval_rmse"]["value"] < metrics["complementary_eval_rmse"]["value"]
    assert metrics["kalman_eval_rmse"]["value"] < 0.2
    assert metrics["gyro_eval_rmse"]["value"] > 5.0
    assert metrics["kalman_step_p50_ns"]["value"] > 0
    assert metrics["kalman_step_p99_ns"]["value"] >= metrics["kalman_step_p50_ns"]["value"]


def test_fusion_result_shows_robustness_gap() -> None:
    result = load_result("early-vs-late-fusion")
    metrics = result["metrics"]
    assert metrics["early_params"]["value"] == 136
    assert metrics["late_params"]["value"] == 136
    assert metrics["late_accuracy"]["value"] >= metrics["early_accuracy"]["value"]
    assert metrics["sensor_b_accuracy"]["value"] < metrics["sensor_a_accuracy"]["value"]
    assert metrics["late_corrupted_accuracy"]["value"] > metrics["early_corrupted_accuracy"]["value"]
    assert metrics["late_retained_fraction_under_corruption"]["value"] > 0.98
    assert metrics["early_retained_fraction_under_corruption"]["value"] < 0.95
    assert metrics["sensor_a_accuracy"]["value"] > 0.99


def test_synchronization_result_reports_quantisation_limit() -> None:
    result = load_result("synchronization")
    metrics = result["metrics"]
    assert metrics["settings"]["value"] == 18
    assert metrics["estimate_20ms_error_samples"]["value"] == 0.0
    assert metrics["estimate_50ms_error_samples"]["value"] == 0.0
    assert metrics["max_abs_lag_error_samples"]["value"] < 0.51
    assert metrics["all_lags_exact"]["value"] == 0
    assert metrics["aligned_rmse_20ms"]["value"] < 0.1
    assert metrics["unaligned_rmse_20ms"]["value"] > 4 * metrics["aligned_rmse_20ms"]["value"]
    rows = {
        (row["offset_ms"], row["noise_std"]): row for row in result["measurements"]
    }
    assert rows[(50.0, 0.02)]["estimated_lag_samples"] == 5
    assert rows[(5.0, 0.02)]["estimated_lag_samples"] == 0
    assert abs(rows[(35.0, 0.02)]["lag_error_samples"]) == pytest.approx(0.5)
