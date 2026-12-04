from __future__ import annotations

import json

import numpy as np
import pytest

from mica.acquisition import (
    ADCSpec,
    adc_quantize,
    apply_linear_correction,
    apply_q16_correction,
    detect_spikes,
    enob_from_snr,
    estimate_drift,
    fit_linear_correction,
    quantize_q16,
    robust_noise_std,
    sample_sinusoid,
    sine_snr_db,
    theil_sen_slope,
)
from mica.paths import REPO_ROOT

DOMAIN = REPO_ROOT / "09-sensor-acquisition"


def load_result(slug: str) -> dict:
    path = DOMAIN / "experiments" / slug / "results" / "latest.json"
    assert path.exists(), f"missing committed result: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


def test_adc_spec_and_quantisation() -> None:
    spec = ADCSpec(vref=3.3, bits=12)
    assert spec.levels == 4096
    assert spec.lsb == pytest.approx(3.3 / 4095)

    codes, reconstructed, clipped = adc_quantize(np.array([0.0, 1.65, 3.3]), spec)
    assert codes.tolist() == [0, 2048, 4095]
    assert reconstructed.tolist() == pytest.approx([0.0, 2048 * spec.lsb, 3.3])
    assert clipped == 0.0

    _, _, clipped = adc_quantize(np.array([-1.0, 4.0, 1.0]), spec)
    assert clipped == pytest.approx(2 / 3)

    with pytest.raises(ValueError):
        ADCSpec(vref=0.0, bits=12)
    with pytest.raises(ValueError):
        ADCSpec(vref=3.3, bits=0)


def test_snr_and_enob_helpers() -> None:
    reference = np.sin(np.linspace(0.0, 10.0, 1000))
    assert sine_snr_db(reference, reference) == float("inf")
    assert enob_from_snr(74.0) == pytest.approx(12.0)
    with pytest.raises(ValueError):
        sine_snr_db(np.zeros(10), np.zeros(10))
    with pytest.raises(ValueError):
        sine_snr_db(reference, reference[:-1])


def test_sampled_sine_and_jitter() -> None:
    clean = sample_sinusoid(300.0, 4000.0, 1000)
    assert clean.shape == (1000,)
    assert np.max(np.abs(clean)) <= 1.0 + 1e-12

    jittered = sample_sinusoid(
        300.0, 4000.0, 1000, jitter_std=1e-5, rng=np.random.default_rng(3)
    )
    assert jittered.shape == clean.shape
    assert not np.array_equal(jittered, clean)
    assert np.max(np.abs(jittered)) <= 1.0 + 1e-12

    with pytest.raises(ValueError):
        sample_sinusoid(-1.0, 4000.0, 10)
    with pytest.raises(ValueError):
        sample_sinusoid(300.0, 4000.0, 10, jitter_std=-1.0)


def test_linear_calibration_and_q16_storage() -> None:
    rng = np.random.default_rng(11)
    measured = rng.uniform(0.0, 3.0, 200)
    reference = 1.25 * measured - 0.25
    slope, intercept = fit_linear_correction(measured, reference)
    assert slope == pytest.approx(1.25, rel=1e-10)
    assert intercept == pytest.approx(-0.25, abs=1e-10)

    corrected = apply_linear_correction(measured, slope, intercept)
    assert np.max(np.abs(corrected - reference)) < 1e-10

    slope_q16 = quantize_q16(slope)
    intercept_q16 = quantize_q16(intercept)
    fixed = apply_q16_correction(measured, slope_q16, intercept_q16)
    assert np.max(np.abs(fixed - reference)) < 1e-4

    with pytest.raises(ValueError):
        fit_linear_correction(np.ones(4), np.ones(4))
    with pytest.raises(ValueError):
        fit_linear_correction(np.array([1.0]), np.array([1.0]))


def test_robust_statistics_and_spike_detection() -> None:
    rng = np.random.default_rng(5)
    values = rng.normal(10.0, 0.5, 1000)
    values[[10, 200, 700]] += 20.0
    assert robust_noise_std(values) == pytest.approx(0.5, rel=0.15)
    assert np.std(values) > 1.0

    slope, intercept = estimate_drift(np.array([1.0, 2.0, 3.0]), sample_period=2.0)
    assert slope == pytest.approx(0.5)
    assert intercept == pytest.approx(1.0)
    assert theil_sen_slope(np.array([1.0, 2.0, 3.0]), sample_period=2.0) == pytest.approx(
        0.5
    )

    mask = detect_spikes(values, threshold_sigma=5.0)
    assert mask[[10, 200, 700]].all()
    assert mask.sum() == 3

    with pytest.raises(ValueError):
        robust_noise_std(np.array([]))
    with pytest.raises(ValueError):
        theil_sen_slope(np.array([1.0]))


def test_adc_result_reports_resolution_and_noise_cost() -> None:
    result = load_result("adc-quantization")
    metrics = result["metrics"]
    assert metrics["bit_depths"]["value"] == 6
    assert metrics["noise_levels"]["value"] == 4
    assert metrics["enob_8bit_clean"]["value"] < metrics["enob_12bit_clean"]["value"]
    assert metrics["enob_12bit_clean"]["value"] < metrics["enob_16bit_clean"]["value"]
    assert metrics["enob_12bit_0_5lsb"]["value"] < metrics["enob_12bit_clean"]["value"]
    assert metrics["enob_12bit_1lsb"]["value"] < metrics["enob_12bit_0_5lsb"]["value"]
    assert metrics["enob_12bit_2lsb"]["value"] < metrics["enob_12bit_1lsb"]["value"]
    assert metrics["lsb_12bit_microvolts"]["value"] == pytest.approx(805.86, rel=1e-4)
    assert metrics["lsb_16bit_microvolts"]["value"] == pytest.approx(50.355, rel=1e-4)


def test_calibration_result_residual_is_noise_limited() -> None:
    result = load_result("calibration-offset")
    metrics = result["metrics"]
    assert metrics["improvement_factor"]["value"] > 20.0
    assert metrics["calibrated_rmse"]["value"] < metrics["uncalibrated_rmse"]["value"]
    assert metrics["q16_penalty_ratio"]["value"] < 1.01
    assert metrics["slope_relative_error"]["value"] < 0.01
    assert metrics["intercept_absolute_error"]["value"] < 0.02
    # 10 mV input noise through a slope of 1.25 leaves about 12.5 mV.
    assert 0.008 < metrics["calibrated_rmse"]["value"] < 0.020

    stages = {
        row["stage"]: row for row in result["measurements"] if row["kind"] == "stage"
    }
    assert set(stages) == {"uncalibrated", "float_calibration", "q16_calibration"}
    assert stages["float_calibration"]["rmse"] < stages["uncalibrated"]["rmse"]


def test_jitter_result_degrades_monotonically() -> None:
    result = load_result("sampling-jitter")
    rows = [row for row in result["measurements"] if row["jitter_fraction"] > 0]
    snr = [row["mean_snr_db"] for row in rows]
    mfcc = [row["mfcc_rmse"] for row in rows]
    assert all(a > b for a, b in zip(snr, snr[1:]))
    assert all(a < b for a, b in zip(mfcc, mfcc[1:]))
    assert result["metrics"]["snr_0_01"]["value"] > 40.0
    assert result["metrics"]["snr_0_50"]["value"] < 15.0
    assert result["metrics"]["mfcc_rmse_0_05"]["value"] > 1.0
    zero = next(
        row for row in result["measurements"] if row["jitter_fraction"] == 0.0
    )
    assert zero["mean_snr_db"] is None
    assert zero["mfcc_rmse"] == 0.0


def test_noise_characterisation_shows_outlier_sensitivity() -> None:
    result = load_result("noise-characterization")
    metrics = result["metrics"]
    assert metrics["samples"]["value"] == 2000
    assert metrics["injected_spikes"]["value"] > 0
    assert metrics["spike_precision"]["value"] == 1.0
    assert metrics["spike_recall"]["value"] == 1.0
    assert metrics["naive_std_raw"]["value"] > 10 * metrics["true_noise_std"]["value"]
    assert metrics["naive_std_detrended"]["value"] > 1.5 * metrics["true_noise_std"]["value"]
    assert metrics["robust_noise_relative_error"]["value"] < 0.1
    assert metrics["theil_sen_drift_error"]["value"] < metrics["ols_drift_error"]["value"]
    assert metrics["ols_drift_error"]["value"] < 1e-4
