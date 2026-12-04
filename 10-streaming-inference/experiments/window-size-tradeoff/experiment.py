"""Sweep window length at a fixed 25% hop and score detection.

The event is 80 samples long. A window much shorter than the event sees only
part of its energy; a window much longer than the event dilutes it and delays
the decision. This experiment measures that trade-off on the same seeded stream
and fixed threshold used by the window-strategy experiment.

Latency is reported in stream samples. Detector cost is a desktop batch RMS
measurement, not an MCU cycle count.
"""

from __future__ import annotations

import numpy as np

from mica.benchmarking import measure_latency_ns, summarize_latency_ms
from mica.experiment import ExperimentSpec, RunOutput, main
from mica.plotting import plot_series
from mica.streaming import (
    detection_latency_samples,
    sliding_windows,
    synthetic_event_stream,
    window_rms,
)

SPEC = ExperimentSpec(
    domain="10-streaming-inference",
    slug="window-size-tradeoff",
    title="Window length trade-off: detection delay versus misses and cost",
    description=(
        "Sweep 32-512 sample windows at 25% hop on a fixed event stream; report "
        "detection, delay, false positives and evaluation rate."
    ),
    kind="desktop",
    default_seed=2026,
)


def run(context):
    config = context.config
    n_samples = int(config.get("n_samples", 20000))
    sample_rate = float(config.get("sample_rate_hz", 1000))
    event_starts = [int(value) for value in config.get("event_starts", [])]
    event_length = int(config.get("event_length", 80))
    event_amplitude = float(config.get("event_amplitude", 0.6))
    noise_std = float(config.get("noise_std", 0.03))
    window_lengths = [
        int(value) for value in config.get("window_lengths", [128])
    ]
    hop_fraction = float(config.get("hop_fraction", 0.25))
    threshold = float(config.get("threshold", 0.2))
    iterations = int(config.get("iterations", 50))
    warmup = int(config.get("warmup", 5))
    if not 0.0 < hop_fraction <= 1.0:
        raise ValueError("hop_fraction must be in (0, 1]")

    stream = synthetic_event_stream(
        n_samples,
        event_starts,
        sample_rate=sample_rate,
        event_length=event_length,
        event_amplitude=event_amplitude,
        noise_std=noise_std,
        seed=context.seed,
    )
    duration = n_samples / sample_rate

    rows = []
    for window_length in window_lengths:
        hop = max(1, int(round(window_length * hop_fraction)))
        windows, starts = sliding_windows(stream.signal, window_length, hop)
        rms = window_rms(windows)
        overlaps = np.array(
            [
                bool(np.any(stream.truth[start : start + window_length]))
                for start in starts
            ]
        )
        detected = rms > threshold
        latencies = [
            detection_latency_samples(
                windows, starts, threshold, int(event), event_length
            )
            for event in stream.event_starts
        ]
        finite = [value for value in latencies if value is not None]
        samples_ns = measure_latency_ns(
            lambda w=windows: window_rms(w),
            iterations=iterations,
            warmup=warmup,
        )
        summary = summarize_latency_ms(samples_ns)
        rows.append(
            {
                "kind": "window",
                "window_length": window_length,
                "hop": hop,
                "windows": int(windows.shape[0]),
                "detected_events": len(finite),
                "missed_events": len(latencies) - len(finite),
                "false_positive_windows": int(np.sum(detected & ~overlaps)),
                "median_latency_samples": (
                    float(np.median(finite)) if finite else None
                ),
                "max_latency_samples": int(max(finite)) if finite else None,
                "evaluations_per_second": windows.shape[0] / duration,
                "rms_peak": float(np.max(rms)),
                "batch_rms_p50_ms": summary["p50_ms"],
            }
        )

    latency_figure = plot_series(
        [row["window_length"] for row in rows],
        {
            "median latency": [
                row["median_latency_samples"] or 0.0 for row in rows
            ],
            "max latency": [row["max_latency_samples"] or 0 for row in rows],
        },
        context.figure_path("latency-vs-window.png"),
        title="Detection latency versus window length (algorithmic samples)",
        xlabel="window length (samples)",
        ylabel="latency (samples)",
    )
    detection_figure = plot_series(
        [row["window_length"] for row in rows],
        {
            "detected": [row["detected_events"] for row in rows],
            "false positives": [
                row["false_positive_windows"] for row in rows
            ],
        },
        context.figure_path("detection-vs-window.png"),
        title="Detected events and false positives versus window length",
        xlabel="window length (samples)",
        ylabel="windows",
    )

    by_length = {row["window_length"]: row for row in rows}
    metrics = {
        "window_lengths": {
            "value": len(window_lengths),
            "unit": "settings",
            "direction": "neutral",
        },
        "events": {
            "value": len(event_starts),
            "unit": "events",
            "direction": "neutral",
        },
        "event_length": {
            "value": event_length,
            "unit": "samples",
            "direction": "neutral",
        },
        "best_detected": {
            "value": max(row["detected_events"] for row in rows),
            "unit": "events",
            "direction": "higher",
        },
        "window_32_detected": {
            "value": by_length[32]["detected_events"],
            "unit": "events",
            "direction": "higher",
        },
        "window_64_detected": {
            "value": by_length[64]["detected_events"],
            "unit": "events",
            "direction": "higher",
        },
        "window_128_detected": {
            "value": by_length[128]["detected_events"],
            "unit": "events",
            "direction": "higher",
        },
        "window_512_detected": {
            "value": by_length[512]["detected_events"],
            "unit": "events",
            "direction": "higher",
        },
        "window_32_latency_samples": {
            "value": by_length[32]["median_latency_samples"],
            "unit": "samples",
            "direction": "lower",
        },
        "window_128_latency_samples": {
            "value": by_length[128]["median_latency_samples"],
            "unit": "samples",
            "direction": "lower",
        },
        "window_512_latency_samples": {
            "value": by_length[512]["median_latency_samples"],
            "unit": "samples",
            "direction": "lower",
        },
        "window_32_evaluations_per_s": {
            "value": by_length[32]["evaluations_per_second"],
            "unit": "evaluations/s",
            "direction": "neutral",
        },
        "window_512_evaluations_per_s": {
            "value": by_length[512]["evaluations_per_second"],
            "unit": "evaluations/s",
            "direction": "neutral",
        },
    }

    notes = [
        "The event is an 80-sample Hann-windowed 50 Hz burst; a window much shorter than the event sees only a fraction of its energy.",
        "The hop is 25% of the window length, so overlap is held constant while the window changes.",
        "The detector threshold is fixed at 0.2 for every window length; it was not tuned per setting.",
        "Latency is stream samples from event start to the end of the first detecting window, including window fill time.",
        "A false positive is a detecting window that does not overlap any event sample.",
        "Detector cost is a desktop batch RMS measurement over all windows; it is not an MCU benchmark.",
        "Only one event amplitude, one noise level and one event length are swept; the optimum is specific to them.",
    ]

    return RunOutput(
        metrics=metrics,
        measurements=rows,
        artifacts=[latency_figure, detection_figure],
        notes=notes,
        config={
            "n_samples": n_samples,
            "sample_rate_hz": sample_rate,
            "event_starts": event_starts,
            "event_length": event_length,
            "event_amplitude": event_amplitude,
            "noise_std": noise_std,
            "window_lengths": window_lengths,
            "hop_fraction": hop_fraction,
            "threshold": threshold,
            "iterations": iterations,
            "warmup": warmup,
        },
    )


if __name__ == "__main__":
    main(SPEC, run, __file__)
