"""Least-squares offset/gain calibration with held-out validation.

A synthetic sensor has a known gain and offset plus Gaussian noise. Its output
is read by a 12-bit ADC. A linear correction is fitted on a training set and
evaluated on a disjoint validation set. The same correction is also stored in
Q16.16 coefficients to measure the cost of fixed-point calibration.

The interesting comparison is not only before/after, but also how much of the
remaining error is noise and how much is coefficient quantisation.
"""

from __future__ import annotations

import numpy as np

from mica.acquisition import (
    ADCSpec,
    adc_quantize,
    apply_linear_correction,
    apply_q16_correction,
    fit_linear_correction,
    quantize_q16,
)
from mica.experiment import ExperimentSpec, RunOutput, main
from mica.plotting import plot_bars

SPEC = ExperimentSpec(
    domain="09-sensor-acquisition",
    slug="calibration-offset",
    title="Offset and gain calibration with held-out validation",
    description=(
        "Fit a linear sensor correction on training data, evaluate it on held-out "
        "data, and compare float and Q16.16 coefficient storage."
    ),
    kind="simulated-hardware",
    default_seed=2026,
)


def _error(reference: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    difference = np.asarray(prediction) - np.asarray(reference)
    return {
        "rmse": float(np.sqrt(np.mean(difference * difference))),
        "max_abs": float(np.max(np.abs(difference))),
        "mean_bias": float(np.mean(difference)),
    }


def run(context):
    config = context.config
    vref = float(config.get("vref", 5.0))
    bits = int(config.get("bits", 12))
    n_train = int(config.get("n_train", 64))
    n_validation = int(config.get("n_validation", 64))
    true_gain = float(config.get("true_gain", 0.8))
    true_offset = float(config.get("true_offset_volts", 0.2))
    noise_volts = float(config.get("noise_volts", 0.01))
    physical_min = float(config.get("physical_min", 0.2))
    physical_max = float(config.get("physical_max", 4.8))
    if physical_max <= physical_min:
        raise ValueError("physical_max must exceed physical_min")

    rng = np.random.default_rng(context.seed)
    spec = ADCSpec(vref=vref, bits=bits)

    def measure(count: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        physical = rng.uniform(physical_min, physical_max, size=count)
        sensor_volts = (
            true_gain * physical + true_offset + rng.normal(0.0, noise_volts, count)
        )
        codes, reconstructed, clipped = adc_quantize(sensor_volts, spec)
        return physical, codes, reconstructed

    train_physical, train_codes, train_volts = measure(n_train)
    validation_physical, validation_codes, validation_volts = measure(n_validation)

    slope, intercept = fit_linear_correction(train_volts, train_physical)
    calibrated = apply_linear_correction(validation_volts, slope, intercept)
    slope_q16 = quantize_q16(slope)
    intercept_q16 = quantize_q16(intercept)
    fixed_calibrated = apply_q16_correction(
        validation_volts, slope_q16, intercept_q16
    )

    uncalibrated_error = _error(validation_physical, validation_volts)
    calibrated_error = _error(validation_physical, calibrated)
    fixed_error = _error(validation_physical, fixed_calibrated)
    true_slope = 1.0 / true_gain
    true_intercept = -true_offset / true_gain

    stages = [
        ("uncalibrated", validation_volts, uncalibrated_error),
        ("float_calibration", calibrated, calibrated_error),
        ("q16_calibration", fixed_calibrated, fixed_error),
    ]
    rows = [
        {
            "kind": "stage",
            "stage": name,
            "rmse": error["rmse"],
            "max_abs_error": error["max_abs"],
            "mean_bias": error["mean_bias"],
        }
        for name, _, error in stages
    ]
    rows.append(
        {
            "kind": "coefficients",
            "slope": slope,
            "intercept": intercept,
            "slope_q16": slope_q16,
            "intercept_q16": intercept_q16,
            "true_slope": true_slope,
            "true_intercept": true_intercept,
            "slope_relative_error": abs(slope - true_slope) / abs(true_slope),
            "intercept_absolute_error": abs(intercept - true_intercept),
        }
    )

    figure = plot_bars(
        [name for name, _, _ in stages],
        [error["rmse"] for _, _, error in stages],
        context.figure_path("calibration-error.png"),
        title="Validation RMSE before and after calibration",
        ylabel="RMSE in physical units",
    )

    metrics = {
        "train_points": {
            "value": n_train,
            "unit": "samples",
            "direction": "neutral",
        },
        "validation_points": {
            "value": n_validation,
            "unit": "samples",
            "direction": "neutral",
        },
        "true_gain": {
            "value": true_gain,
            "unit": "sensor units / physical unit",
            "direction": "neutral",
        },
        "true_offset": {
            "value": true_offset,
            "unit": "sensor units",
            "direction": "neutral",
        },
        "noise_std": {
            "value": noise_volts,
            "unit": "volts",
            "direction": "neutral",
        },
        "uncalibrated_rmse": {
            "value": uncalibrated_error["rmse"],
            "unit": "physical units",
            "direction": "lower",
        },
        "calibrated_rmse": {
            "value": calibrated_error["rmse"],
            "unit": "physical units",
            "direction": "lower",
        },
        "q16_rmse": {
            "value": fixed_error["rmse"],
            "unit": "physical units",
            "direction": "lower",
        },
        "improvement_factor": {
            "value": uncalibrated_error["rmse"]
            / max(calibrated_error["rmse"], 1e-12),
            "unit": "ratio",
            "direction": "higher",
        },
        "q16_penalty_ratio": {
            "value": fixed_error["rmse"] / max(calibrated_error["rmse"], 1e-12),
            "unit": "ratio",
            "direction": "lower",
        },
        "fitted_slope": {
            "value": slope,
            "unit": "physical units / volt",
            "direction": "neutral",
        },
        "fitted_intercept": {
            "value": intercept,
            "unit": "physical units",
            "direction": "neutral",
        },
        "slope_relative_error": {
            "value": abs(slope - true_slope) / abs(true_slope),
            "unit": "fraction",
            "direction": "lower",
        },
        "intercept_absolute_error": {
            "value": abs(intercept - true_intercept),
            "unit": "physical units",
            "direction": "lower",
        },
        "adc_lsb": {
            "value": spec.lsb,
            "unit": "volts",
            "direction": "neutral",
        },
    }

    notes = [
        "The sensor model is sensor_volts = gain * physical + offset + Gaussian noise, followed by an ideal 12-bit ADC.",
        "Calibration fits physical = slope * adc_volts + intercept on 64 training points and evaluates on 64 disjoint points.",
        "The known true correction is slope = 1/gain and intercept = -offset/gain; fitted coefficient errors are reported against it.",
        "The Q16.16 path stores both coefficients as signed 16.16 integers and applies them to the ADC voltage reading.",
        "The residual after calibration is dominated by the additive sensor noise, not by the fit; the calibration cannot remove random noise.",
        "This is a simulation with a linear sensor. Real sensors have nonlinearity, hysteresis, temperature drift and unit-to-unit variation.",
        "No specific sensor, ADC or board was measured.",
    ]

    return RunOutput(
        metrics=metrics,
        measurements=rows,
        artifacts=[figure],
        notes=notes,
        config={
            "vref": vref,
            "bits": bits,
            "n_train": n_train,
            "n_validation": n_validation,
            "true_gain": true_gain,
            "true_offset_volts": true_offset,
            "noise_volts": noise_volts,
            "physical_range": [physical_min, physical_max],
        },
    )


if __name__ == "__main__":
    main(SPEC, run, __file__)
