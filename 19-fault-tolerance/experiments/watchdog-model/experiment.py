"""Watchdog timeout trade-off between false resets and detection latency.

A heartbeat task kicks a watchdog every ~10 ms. Scheduling jitter makes the
gap between kicks lognormal, so a short timeout fires during healthy operation
and a long timeout takes longer to notice a real hang.

The experiment sweeps timeout values, counts false resets on 50,000 healthy
gaps, and estimates the time from a simulated fault to reset. The fault stops
the heartbeat; with the fault arriving uniformly between kicks, the detection
latency is `timeout − phase`.

This is a `simulated-hardware` model. No watchdog peripheral, reset controller
or real scheduler was used.
"""

from __future__ import annotations

import numpy as np

from mica.experiment import ExperimentSpec, RunOutput, main
from mica.faults import detection_latency_s, lognormal_gaps_s, watchdog_summary
from mica.plotting import plot_series

SPEC = ExperimentSpec(
    domain="19-fault-tolerance",
    slug="watchdog-model",
    title="Watchdog timeout versus false resets and detection latency",
    description=(
        "Sweep watchdog timeouts against healthy lognormal heartbeat gaps and "
        "a simulated stopped heartbeat; show the false-reset/detection trade-off."
    ),
    kind="simulated-hardware",
    default_seed=2026,
)


def run(context):
    config = context.config
    gap_count = int(config.get("gaps", 50_000))
    median_ms = float(config.get("kick_median_ms", 10.0))
    sigma = float(config.get("jitter_sigma", 0.35))
    timeouts_ms = [float(value) for value in config.get("timeouts_ms", [10.0])]
    detection_trials = int(config.get("detection_trials", 2000))
    if gap_count < 1:
        raise ValueError("gaps must be >= 1")
    if any(timeout <= 0.0 for timeout in timeouts_ms):
        raise ValueError("timeouts must be positive")
    if detection_trials < 1:
        raise ValueError("detection_trials must be >= 1")

    gaps = lognormal_gaps_s(
        median_ms, sigma, gap_count, np.random.default_rng(context.seed)
    )
    detection_rng = np.random.default_rng(context.seed + 1)

    rows = []
    for timeout_ms in timeouts_ms:
        summary = watchdog_summary(gaps, timeout_ms / 1000.0)
        phases = detection_rng.uniform(0.0, timeout_ms / 1000.0, detection_trials)
        latencies = np.asarray(
            [detection_latency_s(timeout_ms / 1000.0, phase) for phase in phases]
        )
        rows.append(
            {
                "kind": "watchdog",
                "timeout_ms": timeout_ms,
                "gaps": summary["gaps"],
                "misses": summary["misses"],
                "false_reset_rate": summary["false_reset_rate"],
                "false_resets_per_1000": summary["false_resets_per_1000"],
                "mean_gap_ms": summary["mean_gap_s"] * 1000.0,
                "p99_gap_ms": summary["p99_gap_s"] * 1000.0,
                "longest_gap_ms": summary["longest_gap_s"] * 1000.0,
                "detection_latency_mean_ms": float(np.mean(latencies) * 1000.0),
                "detection_latency_p95_ms": float(
                    np.quantile(latencies, 0.95) * 1000.0
                ),
                "detection_latency_max_ms": float(np.max(latencies) * 1000.0),
            }
        )

    def first_at_most(limit_per_1000: float) -> float:
        for row in rows:
            if row["false_resets_per_1000"] <= limit_per_1000:
                return float(row["timeout_ms"])
        return -1.0

    by_timeout = {row["timeout_ms"]: row for row in rows}
    safe_1_per_1000 = first_at_most(1.0)
    safe_1_per_10000 = first_at_most(0.1)

    def at(timeout: float, key: str) -> float:
        return float(by_timeout[timeout][key]) if timeout in by_timeout else -1.0

    figure_false = plot_series(
        timeouts_ms,
        {
            "false resets per 1000 gaps": [
                row["false_resets_per_1000"] for row in rows
            ]
        },
        context.figure_path("false-resets-vs-timeout.png"),
        title="False watchdog resets versus timeout",
        xlabel="timeout (ms)",
        ylabel="false resets per 1000 gaps",
    )
    figure_detection = plot_series(
        timeouts_ms,
        {
            "mean detection latency": [
                row["detection_latency_mean_ms"] for row in rows
            ],
            "P95 detection latency": [
                row["detection_latency_p95_ms"] for row in rows
            ],
        },
        context.figure_path("detection-latency-vs-timeout.png"),
        title="Hang detection latency versus timeout",
        xlabel="timeout (ms)",
        ylabel="latency (ms)",
    )

    metrics = {
        "gaps": {"value": gap_count, "unit": "gaps", "direction": "neutral"},
        "kick_median_ms": {
            "value": median_ms,
            "unit": "ms",
            "direction": "neutral",
        },
        "jitter_sigma": {
            "value": sigma,
            "unit": "lognormal sigma",
            "direction": "neutral",
        },
        "timeout_settings": {
            "value": len(timeouts_ms),
            "unit": "settings",
            "direction": "neutral",
        },
        "mean_gap_ms": {
            "value": float(np.mean(gaps) * 1000.0),
            "unit": "ms",
            "direction": "lower",
        },
        "p99_gap_ms": {
            "value": float(np.quantile(gaps, 0.99) * 1000.0),
            "unit": "ms",
            "direction": "lower",
        },
        "longest_gap_ms": {
            "value": float(np.max(gaps) * 1000.0),
            "unit": "ms",
            "direction": "lower",
        },
        "timeout_for_1_per_1000": {
            "value": safe_1_per_1000,
            "unit": "ms",
            "direction": "lower",
        },
        "timeout_for_1_per_10000": {
            "value": safe_1_per_10000,
            "unit": "ms",
            "direction": "lower",
        },
        "detection_latency_at_1_per_1000_ms": {
            "value": at(safe_1_per_1000, "detection_latency_mean_ms"),
            "unit": "ms",
            "direction": "lower",
        },
        "false_resets_at_10ms": {
            "value": at(10.0, "false_resets_per_1000"),
            "unit": "per 1000",
            "direction": "lower",
        },
        "false_resets_at_20ms": {
            "value": at(20.0, "false_resets_per_1000"),
            "unit": "per 1000",
            "direction": "lower",
        },
        "detection_latency_at_10ms_ms": {
            "value": at(10.0, "detection_latency_mean_ms"),
            "unit": "ms",
            "direction": "lower",
        },
        "detection_latency_at_20ms_ms": {
            "value": at(20.0, "detection_latency_mean_ms"),
            "unit": "ms",
            "direction": "lower",
        },
    }

    notes = [
        "Heartbeat gaps are lognormal with median 10 ms and sigma 0.35; 50,000 gaps are generated once from seed 2026.",
        "A false reset is any healthy gap longer than the timeout. This models a watchdog kicked by a periodic task, not one kicked after each inference.",
        "Detection latency is timeout − phase, where the phase (time since the last kick) is uniform over [0, timeout]. A fault is assumed to stop kicks immediately.",
        "The model ignores the case where the watchdog has already false-fired before the fault arrives; that is captured separately by the false-reset curve.",
        "The two effects pull in opposite directions: a longer timeout reduces false resets but increases the worst-case detection latency.",
        "The timeout for 1 reset per 1000 gaps is chosen from the tested grid, so the true optimum may lie between grid points.",
        "No watchdog window, separate clock source, reset cause register, or brown-out detector is modelled.",
        "No real scheduler, interrupt latency or flash wait state is measured; the gaps are synthetic.",
        "This is a simulated-hardware study.",
    ]

    return RunOutput(
        metrics=metrics,
        measurements=rows,
        artifacts=[figure_false, figure_detection],
        notes=notes,
        config={
            "gaps": gap_count,
            "kick_median_ms": median_ms,
            "jitter_sigma": sigma,
            "timeouts_ms": timeouts_ms,
            "detection_trials": detection_trials,
        },
    )


if __name__ == "__main__":
    main(SPEC, run, __file__)
