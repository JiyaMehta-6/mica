"""Sweep the complementary-filter blend on a simulated tilt sensor.

A 0.1 Hz, 30-degree angle is measured by a rate gyro with a 0.5 deg/s bias and
0.5 deg/s noise and by an accelerometer angle with 2 degrees of noise. The
complementary filter blends integrated gyro with the accelerometer:

    angle <- alpha * (angle + gyro * dt) + (1 - alpha) * accel

alpha = 1 is pure integration, alpha = 0 is the raw accelerometer. The sweep
shows the bias/noise trade-off against the known true angle.

This is a 1-D simulation. It is not a 3-D IMU, a specific sensor or a board.
"""

from __future__ import annotations

import numpy as np

from mica.experiment import ExperimentSpec, RunOutput, main
from mica.fusion import (
    complementary_filter,
    integrate_gyro,
    simulate_orientation,
)
from mica.plotting import plot_series

SPEC = ExperimentSpec(
    domain="11-sensor-fusion",
    slug="complementary-filter",
    title="Complementary filter: gyro bias versus accelerometer noise",
    description=(
        "Sweep alpha on a simulated 1-D tilt sensor and measure angle RMSE "
        "against gyro-only integration and the raw accelerometer."
    ),
    kind="simulated-hardware",
    default_seed=2026,
)


def run(context):
    config = context.config
    n_samples = int(config.get("n_samples", 3000))
    sample_period = float(config.get("sample_period_s", 0.01))
    amplitude = float(config.get("amplitude_deg", 30.0))
    frequency = float(config.get("frequency_hz", 0.1))
    drift = float(config.get("drift_deg_per_s", 0.0))
    gyro_bias = float(config.get("gyro_bias_deg_per_s", 0.5))
    gyro_noise = float(config.get("gyro_noise_deg_per_s", 0.5))
    accel_noise = float(config.get("accel_noise_deg", 2.0))
    alphas = [float(value) for value in config.get("alphas", [0.0, 0.98, 1.0])]

    stream = simulate_orientation(
        n_samples,
        sample_period=sample_period,
        amplitude_deg=amplitude,
        frequency_hz=frequency,
        drift_deg_per_s=drift,
        gyro_bias_deg_per_s=gyro_bias,
        gyro_noise_deg_per_s=gyro_noise,
        accel_noise_deg=accel_noise,
        seed=context.seed,
    )
    truth = stream.truth
    gyro_only = integrate_gyro(
        stream.gyro_rate, sample_period, initial=float(stream.accel_angle[0])
    )

    rows = []
    for alpha in alphas:
        estimate = complementary_filter(
            stream.accel_angle,
            stream.gyro_rate,
            alpha,
            sample_period,
            initial=float(stream.accel_angle[0]),
        )
        error = estimate - truth
        rows.append(
            {
                "kind": "alpha",
                "alpha": alpha,
                "rmse_deg": float(np.sqrt(np.mean(error * error))),
                "max_abs_error_deg": float(np.max(np.abs(error))),
                "mean_error_deg": float(np.mean(error)),
                "final_error_deg": float(error[-1]),
            }
        )

    gyro_error = gyro_only - truth
    accel_error = stream.accel_angle - truth
    rows.append(
        {
            "kind": "reference",
            "method": "gyro_only",
            "rmse_deg": float(np.sqrt(np.mean(gyro_error * gyro_error))),
            "max_abs_error_deg": float(np.max(np.abs(gyro_error))),
            "mean_error_deg": float(np.mean(gyro_error)),
            "final_error_deg": float(gyro_error[-1]),
        }
    )
    rows.append(
        {
            "kind": "reference",
            "method": "accel_only",
            "rmse_deg": float(np.sqrt(np.mean(accel_error * accel_error))),
            "max_abs_error_deg": float(np.max(np.abs(accel_error))),
            "mean_error_deg": float(np.mean(accel_error)),
            "final_error_deg": float(accel_error[-1]),
        }
    )

    alpha_rows = [row for row in rows if row["kind"] == "alpha"]
    figure = plot_series(
        [row["alpha"] for row in alpha_rows],
        {"RMSE": [row["rmse_deg"] for row in alpha_rows]},
        context.figure_path("rmse-vs-alpha.png"),
        title="Complementary filter error versus blend coefficient",
        xlabel="alpha (1 = gyro, 0 = accelerometer)",
        ylabel="angle RMSE (degrees)",
    )
    trace_figure = plot_series(
        stream.time,
        {
            "truth": truth,
            "gyro only": gyro_only,
            "alpha 0.98": complementary_filter(
                stream.accel_angle,
                stream.gyro_rate,
                0.98,
                sample_period,
                initial=float(stream.accel_angle[0]),
            ),
        },
        context.figure_path("angle-trace.png"),
        title="True angle, gyro integration and complementary estimate",
        xlabel="time (s)",
        ylabel="angle (degrees)",
    )

    best = min(alpha_rows, key=lambda row: row["rmse_deg"])
    by_method = {row.get("method"): row for row in rows if row["kind"] == "reference"}
    metrics = {
        "samples": {
            "value": n_samples,
            "unit": "samples",
            "direction": "neutral",
        },
        "duration_s": {
            "value": n_samples * sample_period,
            "unit": "s",
            "direction": "neutral",
        },
        "alphas": {
            "value": len(alphas),
            "unit": "settings",
            "direction": "neutral",
        },
        "gyro_bias": {
            "value": gyro_bias,
            "unit": "deg/s",
            "direction": "neutral",
        },
        "gyro_noise": {
            "value": gyro_noise,
            "unit": "deg/s",
            "direction": "neutral",
        },
        "accel_noise": {
            "value": accel_noise,
            "unit": "deg",
            "direction": "neutral",
        },
        "gyro_only_rmse": {
            "value": by_method["gyro_only"]["rmse_deg"],
            "unit": "degrees",
            "direction": "lower",
        },
        "accel_only_rmse": {
            "value": by_method["accel_only"]["rmse_deg"],
            "unit": "degrees",
            "direction": "lower",
        },
        "best_alpha": {
            "value": best["alpha"],
            "unit": "coefficient",
            "direction": "neutral",
        },
        "best_rmse": {
            "value": best["rmse_deg"],
            "unit": "degrees",
            "direction": "lower",
        },
        "alpha_0_98_rmse": {
            "value": next(
                row["rmse_deg"] for row in alpha_rows if row["alpha"] == 0.98
            ),
            "unit": "degrees",
            "direction": "lower",
        },
        "alpha_1_rmse": {
            "value": next(
                row["rmse_deg"] for row in alpha_rows if row["alpha"] == 1.0
            ),
            "unit": "degrees",
            "direction": "lower",
        },
        "gyro_final_drift": {
            "value": by_method["gyro_only"]["final_error_deg"],
            "unit": "degrees",
            "direction": "lower",
        },
    }

    notes = [
        "The true angle is a 0.1 Hz, 30-degree sine with no added drift; the gyro reports its derivative plus a constant 0.5 deg/s bias and 0.5 deg/s white noise.",
        "The accelerometer reports the true angle plus 2 degrees of white noise; it is not affected by the gyro bias.",
        "The filter is initialised from the first accelerometer sample for every alpha so the comparison is not dominated by a different starting point.",
        "alpha = 1 is pure gyro integration and alpha = 0 is the raw accelerometer; intermediate values blend prediction and correction.",
        "RMSE is computed over the full 30 s including start-up; no warm-up is excluded.",
        "The simulation is single-axis. Real IMUs have 3-D coupling, gravity direction changes, vibration and temperature-dependent bias.",
        "No specific IMU, sample rate or board is measured.",
    ]

    return RunOutput(
        metrics=metrics,
        measurements=rows,
        artifacts=[figure, trace_figure],
        notes=notes,
        config={
            "n_samples": n_samples,
            "sample_period_s": sample_period,
            "amplitude_deg": amplitude,
            "frequency_hz": frequency,
            "drift_deg_per_s": drift,
            "gyro_bias_deg_per_s": gyro_bias,
            "gyro_noise_deg_per_s": gyro_noise,
            "accel_noise_deg": accel_noise,
            "alphas": alphas,
        },
    )


if __name__ == "__main__":
    main(SPEC, run, __file__)
