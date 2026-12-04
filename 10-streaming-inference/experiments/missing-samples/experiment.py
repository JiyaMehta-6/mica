"""Measure detection under dropped, duplicated and delayed samples.

The clean event stream is corrupted in three ways:

- ``drop``: a fraction of samples is missing; the consumer either holds the
  previous value or fills with zero,
- ``duplicate``: a fraction of samples repeats the previous value,
- ``delay``: the whole stream is shifted, as if timestamps were misaligned.

The same RMS window detector is scored against the uncorrupted event truth. The
experiment reports detections, latency, false positives and the filled-signal
error. The detector is deliberately unchanged so the effect of corruption is
visible rather than tuned away.
"""

from __future__ import annotations

import numpy as np

from mica.experiment import ExperimentSpec, RunOutput, main
from mica.plotting import plot_series
from mica.streaming import (
    corrupt_stream,
    detection_latency_samples,
    hold_missing,
    sliding_windows,
    synthetic_event_stream,
    window_rms,
)

SPEC = ExperimentSpec(
    domain="10-streaming-inference",
    slug="missing-samples",
    title="Detection under dropped, duplicated and delayed samples",
    description=(
        "Corrupt a known event stream and score a fixed RMS detector: note "
        "missed events, false positives, latency and filled-signal error."
    ),
    kind="simulated-hardware",
    default_seed=2026,
)


def _score(
    signal: np.ndarray,
    truth: np.ndarray,
    event_starts: np.ndarray,
    event_length: int,
    window_length: int,
    hop: int,
    threshold: float,
) -> dict[str, object]:
    windows, starts = sliding_windows(signal, window_length, hop)
    rms = window_rms(windows)
    overlaps = np.array(
        [
            bool(np.any(truth[int(start) : int(start) + window_length]))
            for start in starts
        ]
    )
    detected = np.nan_to_num(rms, nan=-np.inf) > threshold
    latencies = [
        detection_latency_samples(
            windows, starts, threshold, int(event), event_length
        )
        for event in event_starts
    ]
    finite = [value for value in latencies if value is not None]
    return {
        "windows": int(windows.shape[0]),
        "detected_events": len(finite),
        "missed_events": len(latencies) - len(finite),
        "false_positive_windows": int(np.sum(detected & ~overlaps)),
        "median_latency_samples": float(np.median(finite)) if finite else None,
        "max_latency_samples": int(max(finite)) if finite else None,
        "nan_windows": int(np.sum(np.all(np.isnan(windows), axis=1))),
        "latencies": [None if value is None else int(value) for value in latencies],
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
    hop = int(config.get("hop", 32))
    threshold = float(config.get("threshold", 0.2))
    drop_rates = [float(value) for value in config.get("drop_rates", [0.0])]
    duplicate_rates = [
        float(value) for value in config.get("duplicate_rates", [0.0])
    ]
    delays = [int(value) for value in config.get("delays", [0])]
    fill_strategies = list(config.get("fill_strategies", ["hold", "zero"]))

    stream = synthetic_event_stream(
        n_samples,
        event_starts,
        sample_rate=sample_rate,
        event_length=event_length,
        event_amplitude=event_amplitude,
        noise_std=noise_std,
        seed=context.seed,
    )

    def reference_error(signal: np.ndarray) -> float:
        difference = signal - stream.signal
        return float(np.sqrt(np.mean(difference * difference)))

    rows = []
    clean = _score(
        stream.signal,
        stream.truth,
        stream.event_starts,
        event_length,
        window_length,
        hop,
        threshold,
    )
    rows.append(
        {
            "kind": "clean",
            "mode": "clean",
            "rate": 0.0,
            "fill": "none",
            "rmse_vs_clean": 0.0,
            **clean,
        }
    )

    for rate in drop_rates:
        corrupted = corrupt_stream(
            stream.signal, "drop", rate, seed=context.seed + 1
        )
        for fill in fill_strategies:
            filled = (
                hold_missing(corrupted)
                if fill == "hold"
                else np.nan_to_num(corrupted, nan=0.0)
            )
            score = _score(
                filled,
                stream.truth,
                stream.event_starts,
                event_length,
                window_length,
                hop,
                threshold,
            )
            rows.append(
                {
                    "kind": "drop",
                    "mode": "drop",
                    "rate": rate,
                    "fill": fill,
                    "missing_samples": int(np.sum(np.isnan(corrupted))),
                    "rmse_vs_clean": reference_error(filled),
                    **score,
                }
            )

    for rate in duplicate_rates:
        corrupted = corrupt_stream(
            stream.signal, "duplicate", rate, seed=context.seed + 2
        )
        duplicated = int(np.sum(corrupted != stream.signal))
        score = _score(
            corrupted,
            stream.truth,
            stream.event_starts,
            event_length,
            window_length,
            hop,
            threshold,
        )
        rows.append(
            {
                "kind": "duplicate",
                "mode": "duplicate",
                "rate": rate,
                "fill": "none",
                "changed_samples": duplicated,
                "rmse_vs_clean": reference_error(corrupted),
                **score,
            }
        )

    for delay in delays:
        corrupted = corrupt_stream(
            stream.signal, "delay", 0.0, delay_samples=delay
        )
        score = _score(
            corrupted,
            stream.truth,
            stream.event_starts,
            event_length,
            window_length,
            hop,
            threshold,
        )
        rows.append(
            {
                "kind": "delay",
                "mode": "delay",
                "rate": 0.0,
                "fill": "zero",
                "delay_samples": delay,
                "rmse_vs_clean": reference_error(corrupted),
                **score,
            }
        )

    drop_rows = [row for row in rows if row["kind"] == "drop" and row["fill"] == "hold"]
    figure = plot_series(
        [row["rate"] for row in drop_rows],
        {
            "detected": [row["detected_events"] for row in drop_rows],
            "missed": [row["missed_events"] for row in drop_rows],
        },
        context.figure_path("drop-detection.png"),
        title="Detector outcome versus dropped-sample rate (hold fill)",
        xlabel="dropped fraction",
        ylabel="events",
    )
    error_figure = plot_series(
        [row["rate"] for row in drop_rows],
        {"RMSE": [row["rmse_vs_clean"] for row in drop_rows]},
        context.figure_path("drop-error.png"),
        title="Filled-signal RMSE versus dropped-sample rate",
        xlabel="dropped fraction",
        ylabel="RMSE (sensor units)",
    )

    by_key = {
        (row["kind"], row["rate"], row["fill"], row.get("delay_samples")): row
        for row in rows
    }
    metrics = {
        "events": {
            "value": len(event_starts),
            "unit": "events",
            "direction": "neutral",
        },
        "clean_detected": {
            "value": clean["detected_events"],
            "unit": "events",
            "direction": "higher",
        },
        "clean_latency_samples": {
            "value": clean["median_latency_samples"],
            "unit": "samples",
            "direction": "lower",
        },
        "drop_10_hold_detected": {
            "value": by_key[("drop", 0.1, "hold", None)]["detected_events"],
            "unit": "events",
            "direction": "higher",
        },
        "drop_10_hold_latency_samples": {
            "value": by_key[("drop", 0.1, "hold", None)][
                "median_latency_samples"
            ],
            "unit": "samples",
            "direction": "lower",
        },
        "drop_10_hold_rmse": {
            "value": by_key[("drop", 0.1, "hold", None)]["rmse_vs_clean"],
            "unit": "sensor units",
            "direction": "lower",
        },
        "drop_10_zero_detected": {
            "value": by_key[("drop", 0.1, "zero", None)]["detected_events"],
            "unit": "events",
            "direction": "higher",
        },
        "drop_20_hold_detected": {
            "value": by_key[("drop", 0.2, "hold", None)]["detected_events"],
            "unit": "events",
            "direction": "higher",
        },
        "drop_20_zero_detected": {
            "value": by_key[("drop", 0.2, "zero", None)]["detected_events"],
            "unit": "events",
            "direction": "higher",
        },
        "duplicate_10_detected": {
            "value": by_key[("duplicate", 0.1, "none", None)]["detected_events"],
            "unit": "events",
            "direction": "higher",
        },
        "duplicate_10_false_positives": {
            "value": by_key[("duplicate", 0.1, "none", None)][
                "false_positive_windows"
            ],
            "unit": "windows",
            "direction": "lower",
        },
        "delay_50_detected": {
            "value": by_key[("delay", 0.0, "zero", 50)]["detected_events"],
            "unit": "events",
            "direction": "higher",
        },
        "delay_50_false_positives": {
            "value": by_key[("delay", 0.0, "zero", 50)][
                "false_positive_windows"
            ],
            "unit": "windows",
            "direction": "lower",
        },
        "delay_100_detected": {
            "value": by_key[("delay", 0.0, "zero", 100)]["detected_events"],
            "unit": "events",
            "direction": "higher",
        },
    }

    notes = [
        "Missing samples are marked NaN and then filled by holding the previous value or by zero; a real driver might also interpolate or request retransmission.",
        "Duplicate corruption replaces a sample with the previous value, modelling a repeated read rather than inserted extra samples.",
        "Delay corruption shifts the whole stream and zero-fills the start, modelling timestamp misalignment without changing sample count.",
        "The detector and threshold are identical across settings; a production system might adapt the threshold to the error rate.",
        "The truth mask is from the uncorrupted stream, so latency is measured against the real event positions, not the corrupted signal.",
        "False positives are detecting windows that do not overlap any true event sample, including the startup zero-fill for delayed streams.",
        "This is a host simulation of stream corruption, not a bus, DMA, FIFO overrun or real-time scheduler experiment.",
    ]

    return RunOutput(
        metrics=metrics,
        measurements=rows,
        artifacts=[figure, error_figure],
        notes=notes,
        config={
            "n_samples": n_samples,
            "sample_rate_hz": sample_rate,
            "event_starts": event_starts,
            "event_length": event_length,
            "event_amplitude": event_amplitude,
            "noise_std": noise_std,
            "window_length": window_length,
            "hop": hop,
            "threshold": threshold,
            "drop_rates": drop_rates,
            "duplicate_rates": duplicate_rates,
            "delays": delays,
            "fill_strategies": fill_strategies,
        },
    )


if __name__ == "__main__":
    main(SPEC, run, __file__)
