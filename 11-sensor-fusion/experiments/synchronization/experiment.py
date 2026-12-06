"""Align two asynchronous sensor streams and measure the residual error.

A multi-tone signal is sampled at 100 Hz by sensor A and at 50 Hz by sensor B.
Sensor B is delayed by a known offset, from 0 to 50 ms. B is linearly resampled
to 100 Hz and the lag is estimated by normalised cross-correlation. The
experiment reports the lag error in samples and milliseconds, and the RMSE
before and after alignment.

This isolates timestamp alignment. It does not model clock drift, jitter,
non-uniform sampling or a particular sensor bus.
"""

from __future__ import annotations

import numpy as np

from mica.experiment import ExperimentSpec, RunOutput, main
from mica.fusion import cross_correlation_delay, resample_linear, sample_multitone
from mica.plotting import plot_series

SPEC = ExperimentSpec(
    domain="11-sensor-fusion",
    slug="synchronization",
    title="Asynchronous stream alignment by cross-correlation",
    description=(
        "Sample a multi-tone signal at two rates with known delays; estimate "
        "the lag and compare pre- and post-alignment RMSE."
    ),
    kind="simulated-hardware",
    default_seed=2026,
)


def run(context):
    config = context.config
    duration = float(config.get("duration_s", 4.0))
    rate_a = float(config.get("rate_a_hz", 100.0))
    rate_b = float(config.get("rate_b_hz", 50.0))
    offsets_ms = [float(value) for value in config.get("offsets_ms", [0.0])]
    noise_levels = [float(value) for value in config.get("noise_levels", [0.05])]
    frequencies = [float(value) for value in config.get("frequencies_hz", [3.0])]
    amplitudes = [float(value) for value in config.get("amplitudes", [1.0])]
    phases = [float(value) for value in config.get("phases", [0.0])]
    max_lag = int(config.get("max_lag_samples", 20))
    if max_lag < 1:
        raise ValueError("max_lag_samples must be positive")

    n_a = int(round(duration * rate_a)) + 1
    n_b = int(round(duration * rate_b)) + 1
    times_a = np.arange(n_a, dtype=np.float64) / rate_a
    times_b = np.arange(n_b, dtype=np.float64) / rate_b

    rows = []
    for noise_std in noise_levels:
        for offset_ms in offsets_ms:
            offset_s = offset_ms / 1000.0
            rng = np.random.default_rng(
                context.seed + int(round(offset_ms * 1000)) + int(noise_std * 1e4)
            )
            clean_a = sample_multitone(frequencies, amplitudes, phases, times_a)
            clean_b = sample_multitone(
                frequencies, amplitudes, phases, times_b - offset_s
            )
            sensor_a = clean_a + rng.normal(0.0, noise_std, n_a)
            sensor_b = clean_b + rng.normal(0.0, noise_std, n_b)
            aligned_b = resample_linear(sensor_b, rate_b, rate_a)
            truth = clean_a

            lag = cross_correlation_delay(sensor_a, aligned_b, max_lag)
            trim = n_a - max_lag
            unaligned_error = aligned_b[:trim] - truth[:trim]
            shifted = np.empty(trim)
            shifted[:] = np.nan
            if lag >= 0:
                valid = trim
                shifted[:valid] = aligned_b[lag : lag + valid]
            else:
                valid = trim + lag
                shifted[:-lag] = aligned_b[:valid]
            mask = ~np.isnan(shifted)
            aligned_error = shifted[mask] - truth[:trim][mask]
            fused = 0.5 * (sensor_a[:trim] + shifted)
            fused_error = fused[mask] - truth[:trim][mask]
            rows.append(
                {
                    "kind": "alignment",
                    "offset_ms": offset_ms,
                    "noise_std": noise_std,
                    "true_lag_samples": offset_s * rate_a,
                    "estimated_lag_samples": lag,
                    "lag_error_samples": lag - offset_s * rate_a,
                    "lag_error_ms": (lag - offset_s * rate_a) / rate_a * 1000.0,
                    "unaligned_rmse": float(
                        np.sqrt(np.mean(unaligned_error * unaligned_error))
                    ),
                    "aligned_rmse": float(
                        np.sqrt(np.mean(aligned_error * aligned_error))
                    ),
                    "fused_rmse": float(np.sqrt(np.mean(fused_error * fused_error))),
                    "sensor_a_rmse": float(
                        np.sqrt(
                            np.mean(
                                (sensor_a[:trim] - truth[:trim]) ** 2
                            )
                        )
                    ),
                }
            )

    selected = [row for row in rows if row["noise_std"] == noise_levels[0]]
    latency_figure = plot_series(
        [row["offset_ms"] for row in selected],
        {
            "true lag": [row["true_lag_samples"] for row in selected],
            "estimated lag": [row["estimated_lag_samples"] for row in selected],
        },
        context.figure_path("estimated-lag.png"),
        title="Estimated versus true lag at the lowest noise level",
        xlabel="true delay (ms)",
        ylabel="lag (100 Hz samples)",
    )
    error_figure = plot_series(
        [row["offset_ms"] for row in selected],
        {
            "unaligned": [row["unaligned_rmse"] for row in selected],
            "aligned": [row["aligned_rmse"] for row in selected],
        },
        context.figure_path("alignment-error.png"),
        title="Signal RMSE before and after alignment",
        xlabel="true delay (ms)",
        ylabel="RMSE",
    )

    by_key = {
        (row["offset_ms"], row["noise_std"]): row for row in rows
    }
    reference = by_key[(offsets_ms[0], noise_levels[0])]
    metrics = {
        "rate_a_hz": {
            "value": rate_a,
            "unit": "Hz",
            "direction": "neutral",
        },
        "rate_b_hz": {
            "value": rate_b,
            "unit": "Hz",
            "direction": "neutral",
        },
        "duration_s": {
            "value": duration,
            "unit": "s",
            "direction": "neutral",
        },
        "settings": {
            "value": len(rows),
            "unit": "settings",
            "direction": "neutral",
        },
        "max_lag_samples": {
            "value": max_lag,
            "unit": "samples",
            "direction": "neutral",
        },
        "estimate_50ms_error_samples": {
            "value": by_key[(50.0, noise_levels[0])]["lag_error_samples"],
            "unit": "samples",
            "direction": "lower",
        },
        "estimate_20ms_error_samples": {
            "value": by_key[(20.0, noise_levels[0])]["lag_error_samples"],
            "unit": "samples",
            "direction": "lower",
        },
        "unaligned_rmse_20ms": {
            "value": by_key[(20.0, noise_levels[0])]["unaligned_rmse"],
            "unit": "signal units",
            "direction": "lower",
        },
        "aligned_rmse_20ms": {
            "value": by_key[(20.0, noise_levels[0])]["aligned_rmse"],
            "unit": "signal units",
            "direction": "lower",
        },
        "aligned_rmse_50ms": {
            "value": by_key[(50.0, noise_levels[0])]["aligned_rmse"],
            "unit": "signal units",
            "direction": "lower",
        },
        "zero_delay_rmse": {
            "value": reference["aligned_rmse"],
            "unit": "signal units",
            "direction": "lower",
        },
        "max_abs_lag_error_samples": {
            "value": max(abs(row["lag_error_samples"]) for row in rows),
            "unit": "samples",
            "direction": "lower",
        },
        "all_lags_exact": {
            "value": int(
                all(abs(row["lag_error_samples"]) < 0.5 for row in rows)
            ),
            "unit": "boolean",
            "direction": "higher",
        },
    }

    notes = [
        "The underlying signal is a sum of 3, 7 and 13 Hz sinusoids sampled for 4 s; sensor A runs at 100 Hz and sensor B at 50 Hz.",
        "Sensor B is delayed by evaluating it at t - offset; the delay is applied before noise, and both sensors use independent noise draws.",
        "Sensor B is resampled to 100 Hz by linear interpolation before cross-correlation; no anti-alias filter is applied.",
        "The lag search is integer-valued at 100 Hz, so the best possible resolution is 10 ms; a 5 ms offset cannot be represented exactly.",
        "Alignment shifts B by the estimated lag; the first and last max_lag samples are excluded from the RMSE comparison.",
        "The fused estimate is a 50/50 average of sensor A and the aligned sensor B; no weighting or Kalman fusion is used.",
        "The experiment models timestamp offset, not clock-rate drift, jitter, packet loss or non-uniform sampling.",
        "No specific sensor, bus or clock is measured.",
    ]

    return RunOutput(
        metrics=metrics,
        measurements=rows,
        artifacts=[latency_figure, error_figure],
        notes=notes,
        config={
            "duration_s": duration,
            "rate_a_hz": rate_a,
            "rate_b_hz": rate_b,
            "offsets_ms": offsets_ms,
            "noise_levels": noise_levels,
            "frequencies_hz": frequencies,
            "amplitudes": amplitudes,
            "phases": phases,
            "max_lag_samples": max_lag,
        },
    )


if __name__ == "__main__":
    main(SPEC, run, __file__)
