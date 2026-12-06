"""Tune and validate a 1-D angle/bias Kalman filter.

A two-state Kalman filter estimates angle and gyro bias from a noisy rate gyro
and a noisy accelerometer angle. The process and measurement variances are
tuned on one seeded simulation and evaluated on an independent seeded
simulation, so the reported error is not the grid-selection error.

The Kalman filter is compared with the best complementary filter from the
neighbouring experiment, with raw accelerometer and with gyro integration.
"""

from __future__ import annotations

import numpy as np

from mica.benchmarking import measure_latency_ns, summarize_latency_ms
from mica.experiment import ExperimentSpec, RunOutput, main
from mica.fusion import (
    complementary_filter,
    integrate_gyro,
    run_kalman,
    simulate_orientation,
)
from mica.plotting import plot_series

SPEC = ExperimentSpec(
    domain="11-sensor-fusion",
    slug="kalman-filter",
    title="Kalman filter tuning and held-out validation",
    description=(
        "Grid-search q_angle and r_measure on one simulated tilt stream, then "
        "evaluate the selected filter on a different seed against complementary "
        "and raw baselines."
    ),
    kind="simulated-hardware",
    default_seed=2026,
)


def _rmse(estimate: np.ndarray, truth: np.ndarray) -> float:
    error = np.asarray(estimate) - np.asarray(truth)
    return float(np.sqrt(np.mean(error * error)))


def run(context):
    config = context.config
    n_samples = int(config.get("n_samples", 3000))
    sample_period = float(config.get("sample_period_s", 0.01))
    amplitude = float(config.get("amplitude_deg", 30.0))
    frequency = float(config.get("frequency_hz", 0.1))
    gyro_bias = float(config.get("gyro_bias_deg_per_s", 0.5))
    gyro_noise = float(config.get("gyro_noise_deg_per_s", 0.5))
    accel_noise = float(config.get("accel_noise_deg", 2.0))
    tuning_seed = int(config.get("tuning_seed", context.seed))
    evaluation_seed = int(config.get("evaluation_seed", 777))
    q_angles = [float(value) for value in config.get("q_angles", [1e-4])]
    q_bias = float(config.get("q_bias", 1e-5))
    r_measures = [float(value) for value in config.get("r_measures", [4.0])]
    alpha = float(config.get("complementary_alpha", 0.95))
    iterations = int(config.get("iterations", 100))
    warmup = int(config.get("warmup", 10))
    inner_loops = int(config.get("inner_loops", 1000))

    def stream(seed: int):
        return simulate_orientation(
            n_samples,
            sample_period=sample_period,
            amplitude_deg=amplitude,
            frequency_hz=frequency,
            gyro_bias_deg_per_s=gyro_bias,
            gyro_noise_deg_per_s=gyro_noise,
            accel_noise_deg=accel_noise,
            seed=seed,
        )

    tuning = stream(tuning_seed)
    evaluation = stream(evaluation_seed)

    grid_rows = []
    for q_angle in q_angles:
        for r_measure in r_measures:
            estimate = run_kalman(
                tuning.gyro_rate,
                tuning.accel_angle,
                sample_period,
                q_angle=q_angle,
                q_bias=q_bias,
                r_measure=r_measure,
            )
            grid_rows.append(
                {
                    "kind": "tuning",
                    "q_angle": q_angle,
                    "q_bias": q_bias,
                    "r_measure": r_measure,
                    "rmse_deg": _rmse(estimate, tuning.truth),
                }
            )

    best = min(grid_rows, key=lambda row: row["rmse_deg"])
    kalman_eval = run_kalman(
        evaluation.gyro_rate,
        evaluation.accel_angle,
        sample_period,
        q_angle=best["q_angle"],
        q_bias=best["q_bias"],
        r_measure=best["r_measure"],
    )
    complementary_eval = complementary_filter(
        evaluation.accel_angle,
        evaluation.gyro_rate,
        alpha,
        sample_period,
        initial=float(evaluation.accel_angle[0]),
    )
    gyro_eval = integrate_gyro(
        evaluation.gyro_rate,
        sample_period,
        initial=float(evaluation.accel_angle[0]),
    )

    evaluation_rows = [
        {
            "kind": "evaluation",
            "method": "kalman",
            "rmse_deg": _rmse(kalman_eval, evaluation.truth),
            "max_abs_error_deg": float(
                np.max(np.abs(kalman_eval - evaluation.truth))
            ),
            "mean_error_deg": float(np.mean(kalman_eval - evaluation.truth)),
        },
        {
            "kind": "evaluation",
            "method": "complementary",
            "rmse_deg": _rmse(complementary_eval, evaluation.truth),
            "max_abs_error_deg": float(
                np.max(np.abs(complementary_eval - evaluation.truth))
            ),
            "mean_error_deg": float(
                np.mean(complementary_eval - evaluation.truth)
            ),
        },
        {
            "kind": "evaluation",
            "method": "accel_only",
            "rmse_deg": _rmse(evaluation.accel_angle, evaluation.truth),
            "max_abs_error_deg": float(
                np.max(np.abs(evaluation.accel_angle - evaluation.truth))
            ),
            "mean_error_deg": float(
                np.mean(evaluation.accel_angle - evaluation.truth)
            ),
        },
        {
            "kind": "evaluation",
            "method": "gyro_only",
            "rmse_deg": _rmse(gyro_eval, evaluation.truth),
            "max_abs_error_deg": float(
                np.max(np.abs(gyro_eval - evaluation.truth))
            ),
            "mean_error_deg": float(np.mean(gyro_eval - evaluation.truth)),
        },
    ]

    # Host cost of one predict+update step on a settled filter.
    from mica.fusion import KalmanFilter1D

    timed_filter = KalmanFilter1D(
        angle=float(evaluation.accel_angle[0]),
        q_angle=best["q_angle"],
        q_bias=best["q_bias"],
        r_measure=best["r_measure"],
    )
    samples_ns = measure_latency_ns(
        lambda: timed_filter.step(0.01, 0.02, sample_period),
        iterations=iterations,
        warmup=warmup,
        inner_loops=inner_loops,
    )
    timing = summarize_latency_ms(samples_ns)

    tuning_rmse = {
        (row["q_angle"], row["r_measure"]): row["rmse_deg"] for row in grid_rows
    }
    figure = plot_series(
        q_angles,
        {
            f"R={r_measure:g}": [
                tuning_rmse[(q_angle, r_measure)] for q_angle in q_angles
            ]
            for r_measure in r_measures
        },
        context.figure_path("tuning-rmse.png"),
        title="Kalman tuning RMSE on the tuning seed",
        xlabel="q_angle",
        ylabel="angle RMSE (degrees)",
    )
    eval_figure = plot_series(
        np.arange(len(evaluation_rows)),
        {
            "RMSE": [row["rmse_deg"] for row in evaluation_rows],
        },
        context.figure_path("evaluation-rmse.png"),
        title="Held-out RMSE by method",
        xlabel="method index (kalman, complementary, accel, gyro)",
        ylabel="angle RMSE (degrees)",
    )

    metrics = {
        "tuning_cases": {
            "value": len(grid_rows),
            "unit": "settings",
            "direction": "neutral",
        },
        "tuning_seed": {
            "value": tuning_seed,
            "unit": "seed",
            "direction": "neutral",
        },
        "evaluation_seed": {
            "value": evaluation_seed,
            "unit": "seed",
            "direction": "neutral",
        },
        "best_q_angle": {
            "value": best["q_angle"],
            "unit": "variance",
            "direction": "neutral",
        },
        "best_r_measure": {
            "value": best["r_measure"],
            "unit": "variance",
            "direction": "neutral",
        },
        "best_tuning_rmse": {
            "value": best["rmse_deg"],
            "unit": "degrees",
            "direction": "lower",
        },
        "kalman_eval_rmse": {
            "value": evaluation_rows[0]["rmse_deg"],
            "unit": "degrees",
            "direction": "lower",
        },
        "complementary_eval_rmse": {
            "value": evaluation_rows[1]["rmse_deg"],
            "unit": "degrees",
            "direction": "lower",
        },
        "accel_eval_rmse": {
            "value": evaluation_rows[2]["rmse_deg"],
            "unit": "degrees",
            "direction": "lower",
        },
        "gyro_eval_rmse": {
            "value": evaluation_rows[3]["rmse_deg"],
            "unit": "degrees",
            "direction": "lower",
        },
        "kalman_step_p50_ns": {
            "value": timing["p50_ms"] * 1e6,
            "unit": "ns (desktop)",
            "direction": "lower",
        },
        "kalman_step_p99_ns": {
            "value": timing["p99_ms"] * 1e6,
            "unit": "ns (desktop)",
            "direction": "lower",
        },
    }

    notes = [
        "The filter state is [angle, gyro bias]; the process model uses the measured rate minus the estimated bias and a random-walk bias.",
        "q_angle and r_measure are selected on the tuning seed and evaluated once on a different seed; the tuning grid is not reported as validation performance.",
        "The complementary baseline uses the best alpha from the complementary-filter experiment (0.95) on the same evaluation seed.",
        "The first output is initialised from the first accelerometer sample for all methods.",
        "RMSE is computed over the full 30 s including start-up; no warm-up is excluded.",
        "The tuned parameters are specific to this simulated noise model and would need re-tuning on real data.",
        "Host Python timing of one scalar predict+update step; it is not an MCU cycle count.",
        "Single-axis simulation only; no 3-D attitude, magnetometer, vibration or temperature effects.",
    ]

    return RunOutput(
        metrics=metrics,
        measurements=grid_rows + evaluation_rows,
        artifacts=[figure, eval_figure],
        notes=notes,
        config={
            "n_samples": n_samples,
            "sample_period_s": sample_period,
            "amplitude_deg": amplitude,
            "frequency_hz": frequency,
            "gyro_bias_deg_per_s": gyro_bias,
            "gyro_noise_deg_per_s": gyro_noise,
            "accel_noise_deg": accel_noise,
            "tuning_seed": tuning_seed,
            "evaluation_seed": evaluation_seed,
            "q_angles": q_angles,
            "q_bias": q_bias,
            "r_measures": r_measures,
            "complementary_alpha": alpha,
            "iterations": iterations,
            "warmup": warmup,
            "inner_loops": inner_loops,
        },
    )


if __name__ == "__main__":
    main(SPEC, run, __file__)
