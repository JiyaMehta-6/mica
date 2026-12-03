"""First-call versus steady-state latency for the reference CNN.

A fresh model is loaded for each trial, the first forward pass is timed, then a
warm-up sequence and a batch of steady-state samples follow. Repeating over
trials shows whether the cold-start penalty is consistent or a one-off artifact
of process start-up.
"""

from __future__ import annotations

import numpy as np

from mica.benchmarking import measure_cold_start_ns, measure_latency_ns, summarize_latency_ms
from mica.experiment import ExperimentSpec, RunOutput, main
from mica.plotting import plot_series
from mica.reference_models import load_reference_model

SPEC = ExperimentSpec(
    domain="12-latency-profiling",
    slug="cold-vs-warm",
    title="Cold-start versus warm inference latency",
    description=(
        "Load a fresh reference CNN per trial, time the first forward pass, "
        "then compare it with steady-state samples over repeated trials."
    ),
    kind="desktop",
    default_seed=2026,
)


def run(context):
    config = context.config
    trials = int(config.get("trials", 20))
    iterations = int(config.get("iterations", 100))
    warmup = int(config.get("warmup", 20))
    x = context.rng.standard_normal((1, 1, 8, 8)).astype(np.float32)

    rows: list[dict] = []
    for trial in range(trials):
        model, metadata = load_reference_model("image-tiny-cnn")
        forward = lambda model=model: model.forward(x, cache=False)  # noqa: E731
        cold_ms = measure_cold_start_ns(forward) / 1_000_000.0
        warm = summarize_latency_ms(
            measure_latency_ns(forward, iterations=iterations, warmup=warmup)
        )
        rows.append(
            {
                "trial": trial,
                "cold_start_ms": cold_ms,
                "warm_p50_ms": warm["p50_ms"],
                "warm_mean_ms": warm["mean_ms"],
                "warm_p99_ms": warm["p99_ms"],
                "warm_cv": warm["cv"],
                "cold_over_warm_p50": cold_ms / max(1e-12, warm["p50_ms"]),
                "model_sha256": metadata["sha256"],
            }
        )

    cold_values = np.asarray([row["cold_start_ms"] for row in rows])
    warm_values = np.asarray([row["warm_p50_ms"] for row in rows])
    ratio_values = np.asarray([row["cold_over_warm_p50"] for row in rows])

    figure = plot_series(
        list(range(1, trials + 1)),
        {
            "cold start": cold_values.tolist(),
            "warm P50": warm_values.tolist(),
        },
        context.figure_path("cold-vs-warm-trials.png"),
        title="Cold-start and warm P50 latency per trial (desktop)",
        xlabel="trial",
        ylabel="latency (ms)",
    )

    metrics = {
        "trials": {"value": trials, "unit": "count", "direction": "neutral"},
        "cold_start_median_ms": {
            "value": float(np.median(cold_values)),
            "unit": "ms (desktop)",
            "direction": "lower",
        },
        "cold_start_max_ms": {
            "value": float(np.max(cold_values)),
            "unit": "ms (desktop)",
            "direction": "lower",
        },
        "warm_p50_median_ms": {
            "value": float(np.median(warm_values)),
            "unit": "ms (desktop)",
            "direction": "lower",
        },
        "cold_over_warm_median": {
            "value": float(np.median(ratio_values)),
            "unit": "ratio",
            "direction": "lower",
        },
        "cold_over_warm_max": {
            "value": float(np.max(ratio_values)),
            "unit": "ratio",
            "direction": "lower",
        },
        "warm_p50_trial_spread": {
            "value": float(np.max(warm_values) - np.min(warm_values)),
            "unit": "ms",
            "direction": "lower",
        },
    }
    for index, row in enumerate(rows):
        metrics[f"trial{index}_cold_over_warm"] = {
            "value": row["cold_over_warm_p50"],
            "unit": "ratio",
            "direction": "lower",
        }

    notes = [
        "Desktop host measurement; the reference CNN is reloaded from disk for each trial, but model load time is excluded from the timed call.",
        "The cold call is the first forward pass after construction; the warm measurement follows a separate warm-up period.",
        "Cold-start effects include Python object allocation and first-touch NumPy buffers, not flash-cache or instruction-cache behaviour on a microcontroller.",
        "A high cold/warm ratio is not a WCET result; it describes host start-up, which a firmware deployment may handle during initialisation.",
        "Trial-to-trial spread is reported because a single cold measurement is dominated by OS scheduling noise.",
        f"Reference model SHA-256: {rows[0]['model_sha256'][:16]}...",
    ]

    return RunOutput(
        metrics=metrics,
        measurements=rows,
        artifacts=[figure],
        notes=notes,
        config={
            "trials": trials,
            "iterations": iterations,
            "warmup": warmup,
            "input_shape": list(x.shape),
        },
    )


if __name__ == "__main__":
    main(SPEC, run, __file__)
