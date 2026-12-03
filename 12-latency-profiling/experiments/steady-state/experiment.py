"""Steady-state inference latency distributions for three small models.

Every model is measured on a fixed input with a warm-up period, then many
single-call samples. The experiment publishes P50/P90/P99, spread, cold start
and throughput, plus raw samples for re-analysis. These are host CPU numbers and
must not be read as microcontroller latency.
"""

from __future__ import annotations

import csv

import numpy as np

from mica.benchmarking import measure_cold_start_ns, measure_latency_ns, summarize_latency_ms
from mica.experiment import ExperimentSpec, RunOutput, main
from mica.nn import TinyCNN, TinyDepthwiseCNN, TinyMLP
from mica.plotting import plot_bars, plot_histogram, plot_series

SPEC = ExperimentSpec(
    domain="12-latency-profiling",
    slug="steady-state",
    title="Steady-state latency distributions on a desktop host",
    description=(
        "Measure P50/P90/P99, spread, cold start and throughput for three "
        "small models; publish raw samples and label the environment desktop."
    ),
    kind="desktop",
    default_seed=2026,
)

BUILDERS = {
    "mlp": TinyMLP,
    "cnn": TinyCNN,
    "depthwise-cnn": TinyDepthwiseCNN,
}


def run(context):
    config = context.config
    seed = context.seed
    iterations = int(config.get("iterations", 400))
    warmup = int(config.get("warmup", 50))
    inner_loops = int(config.get("inner_loops", 5))
    x = context.rng.standard_normal((1, 1, 8, 8)).astype(np.float32)

    overhead = summarize_latency_ms(
        measure_latency_ns(lambda: None, iterations=iterations, warmup=10, inner_loops=1)
    )

    measurements: list[dict] = []
    metrics: dict[str, dict] = {}
    percentile_curves: dict[str, list[float]] = {}
    raw_rows: list[dict] = []
    samples_by_model: dict[str, "np.ndarray"] = {}

    for name in config.get("models", list(BUILDERS)):
        model = BUILDERS[name](seed=seed)
        forward = lambda: model.forward(x, cache=False)  # noqa: E731
        cold_ns = measure_cold_start_ns(forward)
        samples = measure_latency_ns(
            forward,
            iterations=iterations,
            warmup=warmup,
            inner_loops=inner_loops,
        )
        summary = summarize_latency_ms(samples)
        cold_ms = cold_ns / 1_000_000.0
        samples_by_model[name] = samples

        record = {
            "model": name,
            "parameters": model.parameter_count(),
            "macs": model.macs()["total_macs"],
            "iterations": summary["count"],
            "warmup": warmup,
            "inner_loops": inner_loops,
            "cold_start_ms": cold_ms,
            "mean_ms": summary["mean_ms"],
            "std_ms": summary["std_ms"],
            "cv": summary["cv"],
            "min_ms": summary["min_ms"],
            "p50_ms": summary["p50_ms"],
            "p90_ms": summary["p90_ms"],
            "p99_ms": summary["p99_ms"],
            "max_ms": summary["max_ms"],
            "throughput_per_s": summary["throughput_per_s"],
            "timer_overhead_p50_ms": overhead["p50_ms"],
        }
        measurements.append(record)

        for metric in ("cold_start", "mean", "p50", "p90", "p99", "std"):
            metrics[f"{name}_{metric}_ms"] = {
                "value": record[f"{metric}_ms"],
                "unit": "ms (desktop)",
                "direction": "lower",
            }
        metrics[f"{name}_cv"] = {
            "value": record["cv"],
            "unit": "ratio",
            "direction": "lower",
        }
        metrics[f"{name}_p99_over_p50"] = {
            "value": record["p99_ms"] / max(1e-12, record["p50_ms"]),
            "unit": "ratio",
            "direction": "lower",
        }
        metrics[f"{name}_throughput"] = {
            "value": record["throughput_per_s"],
            "unit": "inferences/s (desktop)",
            "direction": "higher",
        }
        percentile_curves[name] = [
            record["p50_ms"],
            record["p90_ms"],
            record["p99_ms"],
        ]
        for index, value in enumerate(samples):
            raw_rows.append(
                {
                    "model": name,
                    "iteration": index,
                    "latency_ms": float(value) / 1_000_000.0,
                }
            )

    raw_path = context.artifact_path("latency-samples.csv")
    with raw_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["model", "iteration", "latency_ms"])
        writer.writeheader()
        writer.writerows(raw_rows)

    percentile_figure = plot_series(
        [50, 90, 99],
        percentile_curves,
        context.figure_path("latency-percentiles.png"),
        title="Latency percentiles by model (desktop host)",
        xlabel="percentile",
        ylabel="latency (ms)",
    )
    p50_figure = plot_bars(
        [row["model"] for row in measurements],
        [row["p50_ms"] for row in measurements],
        context.figure_path("p50-by-model.png"),
        title="Median single-inference latency (desktop)",
        ylabel="P50 latency (ms)",
    )
    cnn_samples = samples_by_model.get("cnn")
    artifacts = [percentile_figure, p50_figure]
    if cnn_samples is not None:
        histogram = plot_histogram(
            cnn_samples / 1_000_000.0,
            context.figure_path("cnn-latency-histogram.png"),
            title="CNN latency distribution (desktop)",
            xlabel="latency (ms)",
        )
        artifacts.append(histogram)

    metrics["timer_overhead_p50"] = {
        "value": overhead["p50_ms"],
        "unit": "ms",
        "direction": "lower",
    }

    notes = [
        "Desktop host measurement using time.perf_counter_ns; not microcontroller latency, cycles or WCET.",
        "Samples are single-sample forwards after warm-up, with inner_loops per timing sample divided out.",
        "Cold start is one call before the measured warm-up sequence and includes first-use allocation effects.",
        "Raw per-iteration samples are committed as artifacts/latency-samples.csv.",
        "P99 from a few hundred host samples is a noisy tail estimate; it is not a worst-case bound.",
        f"Timer-only P50 overhead: {overhead['p50_ms']:.6f} ms per timed sample.",
    ]

    return RunOutput(
        metrics=metrics,
        measurements=measurements,
        artifacts=artifacts,
        notes=notes,
        config={
            "iterations": iterations,
            "warmup": warmup,
            "inner_loops": inner_loops,
            "input_shape": list(x.shape),
            "timer_overhead_p50_ms": overhead["p50_ms"],
        },
    )


if __name__ == "__main__":
    main(SPEC, run, __file__)
