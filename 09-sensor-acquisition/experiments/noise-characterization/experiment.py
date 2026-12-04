"""Estimate noise floor and drift in a synthetic sensor signal with spikes.

The signal contains a known linear drift, Gaussian noise and occasional large
spikes. Two estimators are compared:

- ordinary least squares for drift, which is pulled by spikes,
- the Theil-Sen median of pairwise slopes, which is robust to a minority of
  outliers.

Noise is then estimated on the detrended signal with the standard deviation and
with the median absolute deviation. Spikes are detected against a robust sigma.

This is a controlled demonstration of estimator choice, not a characterisation
of a real sensor.
"""

from __future__ import annotations

import numpy as np

from mica.acquisition import (
    detect_spikes,
    estimate_drift,
    robust_noise_std,
    theil_sen_slope,
)
from mica.experiment import ExperimentSpec, RunOutput, main
from mica.plotting import plot_histogram, plot_series

SPEC = ExperimentSpec(
    domain="09-sensor-acquisition",
    slug="noise-characterization",
    title="Noise floor and drift estimation with spikes",
    description=(
        "Compare least-squares and Theil-Sen drift estimates and standard-"
        "deviation versus MAD noise estimates on a synthetic sensor signal."
    ),
    kind="simulated-hardware",
    default_seed=2026,
)


def run(context):
    config = context.config
    n_samples = int(config.get("n_samples", 2000))
    sample_period = float(config.get("sample_period_s", 0.01))
    baseline = float(config.get("baseline", 1.0))
    true_noise = float(config.get("true_noise_std", 0.05))
    true_drift = float(config.get("drift_per_sample", 0.002))
    spike_rate = float(config.get("spike_rate", 0.01))
    spike_amplitude = float(config.get("spike_amplitude", 1.0))
    threshold = float(config.get("spike_threshold_sigma", 5.0))
    if n_samples < 10:
        raise ValueError("n_samples must be at least 10")
    if not 0.0 <= spike_rate < 1.0:
        raise ValueError("spike_rate must be in [0, 1)")

    rng = np.random.default_rng(context.seed)
    index = np.arange(n_samples, dtype=np.float64)
    time = index * sample_period
    clean = baseline + true_drift * index
    noise = rng.normal(0.0, true_noise, size=n_samples)
    injected = rng.random(n_samples) < spike_rate
    polarity = rng.choice([-1.0, 1.0], size=n_samples)
    values = clean + noise + injected * polarity * spike_amplitude

    ols_slope, ols_intercept = estimate_drift(values, sample_period=sample_period)
    ts_slope = theil_sen_slope(values, sample_period=sample_period)
    ts_intercept = float(np.median(values - ts_slope * time))

    ols_residual = values - (ols_intercept + ols_slope * time)
    ts_residual = values - (ts_intercept + ts_slope * time)
    naive_std_raw = float(np.std(values))
    naive_std_detrended = float(np.std(ts_residual))
    robust_std_detrended = robust_noise_std(ts_residual)
    detected = detect_spikes(ts_residual, threshold_sigma=threshold)
    true_positive = int(np.sum(detected & injected))
    false_positive = int(np.sum(detected & ~injected))
    false_negative = int(np.sum(~detected & injected))
    precision = true_positive / max(1, true_positive + false_positive)
    recall = true_positive / max(1, true_positive + false_negative)

    figure = plot_series(
        time,
        {
            "raw": values,
            "Theil-Sen trend": ts_intercept + ts_slope * time,
            "OLS trend": ols_intercept + ols_slope * time,
        },
        context.figure_path("raw-and-trends.png"),
        title="Synthetic sensor: raw signal and fitted trends",
        xlabel="time (s)",
        ylabel="sensor value",
    )
    residual_figure = plot_histogram(
        ts_residual,
        context.figure_path("detrended-residuals.png"),
        title="Detrended residuals (Theil-Sen)",
        xlabel="residual",
        bins=60,
        vline=0.0,
    )

    metrics = {
        "samples": {
            "value": n_samples,
            "unit": "samples",
            "direction": "neutral",
        },
        "true_noise_std": {
            "value": true_noise,
            "unit": "sensor units",
            "direction": "neutral",
        },
        "true_drift_per_sample": {
            "value": true_drift,
            "unit": "sensor units / sample",
            "direction": "neutral",
        },
        "injected_spikes": {
            "value": int(np.sum(injected)),
            "unit": "spikes",
            "direction": "neutral",
        },
        "detected_spikes": {
            "value": int(np.sum(detected)),
            "unit": "spikes",
            "direction": "neutral",
        },
        "spike_precision": {
            "value": precision,
            "unit": "fraction",
            "direction": "higher",
        },
        "spike_recall": {
            "value": recall,
            "unit": "fraction",
            "direction": "higher",
        },
        "naive_std_raw": {
            "value": naive_std_raw,
            "unit": "sensor units",
            "direction": "neutral",
        },
        "naive_std_detrended": {
            "value": naive_std_detrended,
            "unit": "sensor units",
            "direction": "lower",
        },
        "robust_std_detrended": {
            "value": robust_std_detrended,
            "unit": "sensor units",
            "direction": "lower",
        },
        "robust_noise_relative_error": {
            "value": abs(robust_std_detrended - true_noise) / true_noise,
            "unit": "fraction",
            "direction": "lower",
        },
        "ols_drift_per_sample": {
            "value": ols_slope * sample_period,
            "unit": "sensor units / sample",
            "direction": "neutral",
        },
        "theil_sen_drift_per_sample": {
            "value": ts_slope * sample_period,
            "unit": "sensor units / sample",
            "direction": "neutral",
        },
        "ols_drift_error": {
            "value": abs(ols_slope * sample_period - true_drift),
            "unit": "sensor units / sample",
            "direction": "lower",
        },
        "theil_sen_drift_error": {
            "value": abs(ts_slope * sample_period - true_drift),
            "unit": "sensor units / sample",
            "direction": "lower",
        },
        "ols_residual_std": {
            "value": float(np.std(ols_residual)),
            "unit": "sensor units",
            "direction": "neutral",
        },
    }

    notes = [
        "The model is baseline + drift * index + Gaussian noise + occasional +/- spike; all coefficients are known by construction.",
        "Ordinary least squares minimises squared error and is sensitive to the injected spikes.",
        "Theil-Sen uses the median of all pairwise slopes; with 2,000 samples it is deliberately O(n^2) and is a reference estimator, not a streaming implementation.",
        "The noise floor is estimated on the Theil-Sen detrended residual with 1.4826 * median absolute deviation.",
        "The naive detrended standard deviation still includes spike energy; the robust estimate is expected to be close to the injected noise.",
        "Spike detection uses a 5-sigma threshold against the robust sigma of the detrended residual.",
        "The signal is synthetic and stationary apart from the linear drift. Real sensors add 1/f noise, temperature effects, hysteresis and non-Gaussian outliers.",
        "No specific sensor or board was measured, and no real-time estimator is implemented.",
    ]

    return RunOutput(
        metrics=metrics,
        measurements=[
            {
                "kind": "estimate",
                "estimator": "naive_raw_std",
                "noise_std": naive_std_raw,
            },
            {
                "kind": "estimate",
                "estimator": "naive_detrended_std",
                "noise_std": naive_std_detrended,
            },
            {
                "kind": "estimate",
                "estimator": "robust_mad",
                "noise_std": robust_std_detrended,
            },
            {
                "kind": "estimate",
                "estimator": "ols_drift",
                "drift_per_sample": ols_slope * sample_period,
            },
            {
                "kind": "estimate",
                "estimator": "theil_sen_drift",
                "drift_per_sample": ts_slope * sample_period,
            },
            {
                "kind": "spikes",
                "injected": int(np.sum(injected)),
                "detected": int(np.sum(detected)),
                "precision": precision,
                "recall": recall,
            },
        ],
        artifacts=[figure, residual_figure],
        notes=notes,
        config={
            "n_samples": n_samples,
            "sample_period_s": sample_period,
            "baseline": baseline,
            "true_noise_std": true_noise,
            "drift_per_sample": true_drift,
            "spike_rate": spike_rate,
            "spike_amplitude": spike_amplitude,
            "spike_threshold_sigma": threshold,
        },
    )


if __name__ == "__main__":
    main(SPEC, run, __file__)
