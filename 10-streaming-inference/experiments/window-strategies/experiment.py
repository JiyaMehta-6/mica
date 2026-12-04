"""Compare sliding and tumbling windows on a stream with known events.

A 20,000-sample stream contains five 80-sample bursts in low-level noise. The
detector is deliberately simple: compute the RMS of each window and compare it
with a fixed threshold. That keeps the scoring transparent and makes the
window strategy, not a learned model, the variable under test.

For each hop (and for non-overlapping tumbling windows) the experiment reports
detection latency in samples, missed events, false-positive windows and the
number of detector evaluations per second. Latency is algorithmic window delay;
the timing is a desktop measurement of this RMS detector.
"""

from __future__ import annotations

import json

import numpy as np

from mica.benchmarking import measure_latency_ns, summarize_latency_ms
from mica.experiment import ExperimentSpec, RunOutput, main
from mica.plotting import plot_series
from mica.streaming import (
    detection_latency_samples,
    sliding_windows,
    synthetic_event_stream,
    tumbling_windows,
    window_rms,
)

SPEC = ExperimentSpec(
    domain="10-streaming-inference",
    slug="window-strategies",
    title="Sliding versus tumbling windows: latency, misses and compute",
    description=(
        "Score a fixed RMS detector on a synthetic event stream across four "
        "window hops, reporting detection delay, missed events, false "
        "positives and evaluations per second."
    ),
    kind="desktop",
    default_seed=2026,
)


def _evaluate(
    windows: np.ndarray,
    starts: np.ndarray,
    truth: np.ndarray,
    event_starts: np.ndarray,
    event_length: int,
    threshold: float,
) -> dict[str, object]:
    rms = window_rms(windows)
    length = windows.shape[1]
    overlaps = np.array(
        [
            bool(np.any(truth[int(start) : int(start) + length]))
            for start in starts
        ]
    )
    detected = rms > threshold
    latencies = [
        detection_latency_samples(
            windows, starts, threshold, int(event), event_length
        )
        for event in event_starts
    ]
    detected_latencies = [value for value in latencies if value is not None]
    false_positives = int(np.sum(detected & ~overlaps))
    return {
        "windows": int(windows.shape[0]),
        "detected_events": len(detected_latencies),
        "missed_events": int(len(latencies) - len(detected_latencies)),
        "false_positive_windows": false_positives,
        "median_latency_samples": (
            float(np.median(detected_latencies)) if detected_latencies else None
        ),
        "max_latency_samples": (
            int(max(detected_latencies)) if detected_latencies else None
        ),
        "latencies": [None if value is None else int(value) for value in latencies],
        "rms_peak": float(np.max(rms)),
        "rms_median": float(np.median(rms)),
    }


def run(context):
    config = context.config
    n_samples = int(config.get("n_samples", 20000))
    sample_rate = float(config.get("sample_rate_hz", 1000))
    event_starts = [int(value) for value in config.get("event_starts", [])]
    event_length = int(config.get("event_length", 80))
    event_amplitude = float(config.get("event_amplitude", 0.6))
    noise_std = float(config.get("noise_std", 0.03))
    window_length = int(config.get("window_length", 128))
    threshold = float(config.get("threshold", 0.2))
    hops = [int(value) for value in config.get("hops", [16, 32, 64, 128])]
    iterations = int(config.get("iterations", 60))
    warmup = int(config.get("warmup", 5))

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

    strategies = []
    for hop in hops:
        windows, starts = sliding_windows(stream.signal, window_length, hop)
        result = _evaluate(
            windows,
            starts,
            stream.truth,
            stream.event_starts,
            event_length,
            threshold,
        )
        result.update({"strategy": f"sliding_hop_{hop}", "hop": hop})
        strategies.append(result)
    tumble_windows, tumble_starts = tumbling_windows(stream.signal, window_length)
    tumbling = _evaluate(
        tumble_windows,
        tumble_starts,
        stream.truth,
        stream.event_starts,
        event_length,
        threshold,
    )
    tumbling.update({"strategy": "tumbling", "hop": window_length})
    strategies.append(tumbling)

    rows = []
    for strategy in strategies:
        windows_count = int(strategy["windows"])
        sample_windows, _ = sliding_windows(
            stream.signal, window_length, int(strategy["hop"])
        )
        samples_ns = measure_latency_ns(
            lambda sw=sample_windows: window_rms(sw),
            iterations=iterations,
            warmup=warmup,
        )
        summary = summarize_latency_ms(samples_ns)
        rows.append(
            {
                "kind": "strategy",
                "strategy": strategy["strategy"],
                "hop": strategy["hop"],
                "windows": windows_count,
                "evaluations_per_second": windows_count / duration,
                "detected_events": strategy["detected_events"],
                "missed_events": strategy["missed_events"],
                "false_positive_windows": strategy["false_positive_windows"],
                "median_latency_samples": strategy["median_latency_samples"],
                "max_latency_samples": strategy["max_latency_samples"],
                "latencies": strategy["latencies"],
                "batch_rms_p50_ms": summary["p50_ms"],
                "batch_rms_p99_ms": summary["p99_ms"],
            }
        )

    sliding_rows = [row for row in rows if row["strategy"].startswith("sliding")]
    latency_figure = plot_series(
        [row["hop"] for row in sliding_rows],
        {
            "median": [row["median_latency_samples"] for row in sliding_rows],
            "max": [row["max_latency_samples"] for row in sliding_rows],
        },
        context.figure_path("latency-vs-hop.png"),
        title="Detection latency versus sliding hop (algorithmic samples)",
        xlabel="hop length (samples)",
        ylabel="latency (samples)",
    )
    compute_figure = plot_series(
        [row["hop"] for row in rows],
        {"evaluations/s": [row["evaluations_per_second"] for row in rows]},
        context.figure_path("evaluations-vs-hop.png"),
        title="Detector evaluations per second versus hop",
        xlabel="hop length (samples)",
        ylabel="evaluations per second",
    )

    by_name = {row["strategy"]: row for row in rows}
    total_events = len(event_starts)
    metrics = {
        "events": {
            "value": total_events,
            "unit": "events",
            "direction": "neutral",
        },
        "stream_duration_s": {
            "value": duration,
            "unit": "s",
            "direction": "neutral",
        },
        "window_length": {
            "value": window_length,
            "unit": "samples",
            "direction": "neutral",
        },
        "hop_16_detected": {
            "value": by_name["sliding_hop_16"]["detected_events"],
            "unit": "events",
            "direction": "higher",
        },
        "hop_16_latency_samples": {
            "value": by_name["sliding_hop_16"]["median_latency_samples"],
            "unit": "samples",
            "direction": "lower",
        },
        "hop_16_evaluations_per_s": {
            "value": by_name["sliding_hop_16"]["evaluations_per_second"],
            "unit": "evaluations/s",
            "direction": "neutral",
        },
        "hop_64_detected": {
            "value": by_name["sliding_hop_64"]["detected_events"],
            "unit": "events",
            "direction": "higher",
        },
        "hop_64_latency_samples": {
            "value": by_name["sliding_hop_64"]["median_latency_samples"],
            "unit": "samples",
            "direction": "lower",
        },
        "hop_64_evaluations_per_s": {
            "value": by_name["sliding_hop_64"]["evaluations_per_second"],
            "unit": "evaluations/s",
            "direction": "neutral",
        },
        "tumbling_detected": {
            "value": by_name["tumbling"]["detected_events"],
            "unit": "events",
            "direction": "higher",
        },
        "tumbling_latency_samples": {
            "value": by_name["tumbling"]["median_latency_samples"],
            "unit": "samples",
            "direction": "lower",
        },
        "tumbling_evaluations_per_s": {
            "value": by_name["tumbling"]["evaluations_per_second"],
            "unit": "evaluations/s",
            "direction": "neutral",
        },
        "evaluation_reduction_16_to_64": {
            "value": by_name["sliding_hop_16"]["evaluations_per_second"]
            / max(by_name["sliding_hop_64"]["evaluations_per_second"], 1e-12),
            "unit": "ratio",
            "direction": "neutral",
        },
        "false_positives_total": {
            "value": int(sum(row["false_positive_windows"] for row in rows)),
            "unit": "windows",
            "direction": "lower",
        },
    }

    notes = [
        "Events are Hann-windowed 50 Hz bursts of 80 samples in Gaussian baseline noise; the truth mask is known exactly.",
        "The detector is the window RMS compared with a fixed threshold of 0.2; it is not a learned model.",
        "Latency is measured in stream samples from event start to the end of the first detecting window; it is algorithmic delay, not wall-clock inference time.",
        "A false positive is a detecting window that does not overlap any event sample.",
        "Tumbling windows are non-overlapping 128-sample blocks; an event that straddles a block boundary is split between two windows.",
        "The RMS cost is measured on the host in batch over all windows of a strategy; it excludes buffer management and detection logic.",
        "Evaluations per second is windows divided by stream duration; it is the model-side compute rate for this detector, not an MCU benchmark.",
        "No interrupts, DMA, sensor clock, RTOS scheduling or real-time deadline is modelled.",
    ]

    return RunOutput(
        metrics=metrics,
        measurements=rows,
        artifacts=[latency_figure, compute_figure],
        notes=notes,
        config={
            "n_samples": n_samples,
            "sample_rate_hz": sample_rate,
            "event_starts": event_starts,
            "event_length": event_length,
            "event_amplitude": event_amplitude,
            "noise_std": noise_std,
            "window_length": window_length,
            "threshold": threshold,
            "hops": hops,
            "iterations": iterations,
            "warmup": warmup,
        },
    )


if __name__ == "__main__":
    main(SPEC, run, __file__)
