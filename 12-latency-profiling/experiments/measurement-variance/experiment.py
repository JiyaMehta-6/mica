"""How much can a benchmark result move before it means anything?

A benchmark publishes point estimates: P99 latency, mean accuracy, a difference
between two configurations. Those numbers have uncertainty, and a benchmark that
does not report it invites over-reading small differences.

This experiment quantifies three sources of uncertainty on the desktop host:

1. **Sample count** — the percentile-bootstrap interval for P99 as the number of
   latency samples grows. Tail statistics need far more samples than means.
2. **Session drift** — repeated independent latency sessions on the same model
   and input. Between-session variation is often larger than the within-session
   interval suggests.
3. **Seed noise** — the accuracy spread when training the same architecture on
   the same data with different seeds, compared with binomial sampling error.

It also reports the normal-approximation minimum detectable difference (MDE) for
near-identical latency workloads, and shows how optimistic that estimate is when
session drift is ignored. Everything is desktop wall-clock; none of these
numbers describe microcontroller timing.
"""

from __future__ import annotations

import time

import numpy as np

from mica.benchmarking import (
    coefficient_of_variation,
    measure_latency_ns,
    summarize_latency_ms,
)
from mica.datasets import make_synthetic_images, train_test_split_arrays
from mica.experiment import ExperimentSpec, RunOutput, main
from mica.metrics import accuracy
from mica.nn import TinyCNN, train
from mica.plotting import plot_bars, plot_series
from mica.statistics import (
    bootstrap_percentile_ci,
    minimum_detectable_difference,
    paired_bootstrap_difference,
    proportion_standard_error,
    required_samples_for_difference,
)

SPEC = ExperimentSpec(
    domain="12-latency-profiling",
    slug="measurement-variance",
    title="Measurement variance, sample size and detectable differences",
    description=(
        "Bootstrap P99 intervals versus sample count, session-to-session "
        "latency drift, minimum detectable difference and seed-to-seed "
        "accuracy spread on a desktop host."
    ),
    kind="desktop",
    default_seed=2026,
)


def _paired_latency_ns(first, second, *, iterations: int, warmup: int):
    """Time two callables in an interleaved loop, preserving pairing."""
    for _ in range(warmup):
        first()
        second()
    a = np.empty(iterations, dtype=np.float64)
    b = np.empty(iterations, dtype=np.float64)
    for index in range(iterations):
        start = time.perf_counter_ns()
        first()
        a[index] = time.perf_counter_ns() - start
        start = time.perf_counter_ns()
        second()
        b[index] = time.perf_counter_ns() - start
    return a, b


def run(context):
    config = context.config
    seed = context.seed
    artifacts: list[str] = []
    measurements: list[dict] = []

    # ---- 1. Bootstrap P99 interval versus sample count -----------------------
    model = TinyCNN(seed=seed)
    images, labels = make_synthetic_images(
        int(config.get("n_per_class", 80)),
        noise=float(config.get("noise", 0.6)),
        seed=seed,
    )
    images = images[:, None, :, :]
    x_train, y_train, x_test, y_test = train_test_split_arrays(
        [images, labels],
        test_fraction=float(config.get("test_fraction", 0.25)),
        seed=seed,
    )
    x_latency = x_test[:1]
    forward = lambda: model.forward(x_latency, cache=False)  # noqa: E731

    longest = int(config.get("max_samples", 2000))
    sample_counts = [
        int(value) for value in config.get("sample_counts", [25, 50, 100, 200, 400, 800, 1600, 2000])
    ]
    if not sample_counts or max(sample_counts) > longest:
        raise ValueError("sample_counts must be non-empty and <= max_samples")
    resamples = int(config.get("bootstrap_resamples", 1000))
    reference_samples = measure_latency_ns(
        forward,
        iterations=longest,
        warmup=int(config.get("warmup", 50)),
        inner_loops=1,
    )

    sample_rows: list[dict] = []
    width_series: dict[str, list[float]] = {"relative P99 CI width": []}
    for count in sample_counts:
        interval = bootstrap_percentile_ci(
            reference_samples[:count],
            99.0,
            resamples=resamples,
            seed=seed,
        )
        relative_width = (interval["upper"] - interval["lower"]) / max(
            1e-12, interval["value"]
        )
        relative_se = interval["standard_error"] / max(1e-12, interval["value"])
        width_series["relative P99 CI width"].append(relative_width)
        sample_rows.append(
            {
                "analysis": "bootstrap-vs-samples",
                "samples": count,
                "p99_ms": interval["value"] / 1_000_000.0,
                "ci_lower_ms": interval["lower"] / 1_000_000.0,
                "ci_upper_ms": interval["upper"] / 1_000_000.0,
                "relative_ci_width": relative_width,
                "relative_standard_error": relative_se,
                "resamples": resamples,
            }
        )
        measurements.append(sample_rows[-1] | {"seed": seed})

    artifacts.append(
        plot_series(
            sample_counts,
            width_series,
            context.figure_path("p99-ci-width-vs-samples.png"),
            title="Bootstrap P99 interval width versus latency samples",
            xlabel="latency samples",
            ylabel="interval width / P99",
        )
    )

    # ---- 2. Session-to-session drift ----------------------------------------
    session_count = int(config.get("sessions", 8))
    samples_per_session = int(config.get("samples_per_session", 500))
    if session_count < 2 or samples_per_session < 2:
        raise ValueError("need at least two sessions of two samples")
    session_rows: list[dict] = []
    session_p50: list[float] = []
    session_p99: list[float] = []
    for session in range(session_count):
        summary = summarize_latency_ms(
            measure_latency_ns(
                forward,
                iterations=samples_per_session,
                warmup=int(config.get("session_warmup", 30)),
                inner_loops=1,
            )
        )
        session_p50.append(summary["p50_ms"])
        session_p99.append(summary["p99_ms"])
        session_rows.append(
            {
                "analysis": "session-drift",
                "session": session,
                "samples": samples_per_session,
                "p50_ms": summary["p50_ms"],
                "p90_ms": summary["p90_ms"],
                "p99_ms": summary["p99_ms"],
                "max_ms": summary["max_ms"],
                "cv": summary["cv"],
            }
        )
        measurements.append(session_rows[-1] | {"seed": seed})

    p50_cv = coefficient_of_variation(session_p50)
    p99_cv = coefficient_of_variation(session_p99)
    p50_range = max(session_p50) - min(session_p50)
    p99_range = max(session_p99) - min(session_p99)

    # The bootstrap interval from one session compared with the spread observed
    # across independent sessions: the former usually looks far too tight.
    within_session = bootstrap_percentile_ci(
        reference_samples[:samples_per_session],
        50.0,
        resamples=resamples,
        seed=seed,
    )
    within_session_width = within_session["upper"] - within_session["lower"]
    artifacts.append(
        plot_bars(
            ["P50", "P99"],
            [p50_cv, p99_cv],
            context.figure_path("session-variation.png"),
            title="Between-session coefficient of variation (8 sessions)",
            ylabel="coefficient of variation",
        )
    )

    # ---- 3. Paired comparison of two similar workloads -----------------------
    x_other = x_test[1:2]
    other_forward = lambda: model.forward(x_other, cache=False)  # noqa: E731
    paired_iterations = int(config.get("paired_iterations", 1000))
    first_ns, second_ns = _paired_latency_ns(
        forward,
        other_forward,
        iterations=paired_iterations,
        warmup=int(config.get("paired_warmup", 50)),
    )
    paired_p50 = paired_bootstrap_difference(
        first_ns,
        second_ns,
        lambda sample: float(np.percentile(sample, 50.0)),
        resamples=resamples,
        seed=seed,
    )
    paired_p99 = paired_bootstrap_difference(
        first_ns,
        second_ns,
        lambda sample: float(np.percentile(sample, 99.0)),
        resamples=resamples,
        seed=seed,
    )
    first_summary = summarize_latency_ms(first_ns)
    second_summary = summarize_latency_ms(second_ns)
    pooled_std_ms = float(
        np.sqrt(
            (
                np.var(first_ns / 1e6, ddof=1)
                + np.var(second_ns / 1e6, ddof=1)
            )
            / 2.0
        )
    )
    mde_p50 = minimum_detectable_difference(pooled_std_ms, paired_iterations)
    # P99 has no per-iteration standard deviation in the usual sense; plan with
    # the between-session P99 spread instead, which is the honest scale.
    session_p99_std = float(np.std(session_p99, ddof=1))
    mde_p99_sessions = minimum_detectable_difference(
        session_p99_std, session_count
    )
    target_effect_ms = float(config.get("target_effect_ms", 0.05))
    required_for_target = required_samples_for_difference(
        target_effect_ms, pooled_std_ms
    )

    for label, result in (("p50", paired_p50), ("p99", paired_p99)):
        measurements.append(
            {
                "analysis": "paired-difference",
                "statistic": label,
                "difference_ms": result["value"] / 1_000_000.0,
                "ci_lower_ms": result["lower"] / 1_000_000.0,
                "ci_upper_ms": result["upper"] / 1_000_000.0,
                "relative_standard_error": result["standard_error"]
                / max(1e-12, abs(result["value"]))
                if result["value"]
                else None,
                "excludes_zero": int(result["excludes_zero"]),
                "samples": paired_iterations,
                "seed": seed,
            }
        )

    # ---- 4. Seed-to-seed accuracy spread ------------------------------------
    seeds = [int(value) for value in config.get("training_seeds", [seed + offset for offset in range(6)])]
    if len(seeds) < 2 or any(value < 0 for value in seeds):
        raise ValueError("training_seeds must contain at least two non-negative seeds")
    accuracy_rows: list[dict] = []
    accuracies: list[float] = []
    training_seconds: list[float] = []
    for training_seed in seeds:
        candidate = TinyCNN(seed=training_seed)
        start = time.perf_counter()
        train(
            candidate,
            x_train,
            y_train,
            epochs=int(config.get("epochs", 60)),
            batch_size=int(config.get("batch_size", 16)),
            learning_rate=float(config.get("learning_rate", 1e-2)),
            seed=training_seed,
        )
        training_seconds.append(time.perf_counter() - start)
        value = accuracy(
            np.argmax(candidate.forward(x_test, cache=False), axis=1), y_test
        )
        accuracies.append(value)
        accuracy_rows.append(
            {
                "analysis": "seed-spread",
                "training_seed": training_seed,
                "accuracy": value,
                "test_samples": len(x_test),
                "training_seconds": training_seconds[-1],
            }
        )
        measurements.append(accuracy_rows[-1])

    accuracy_mean = float(np.mean(accuracies))
    accuracy_std = float(np.std(accuracies, ddof=1))
    accuracy_range = float(max(accuracies) - min(accuracies))
    binomial_se = proportion_standard_error(accuracy_mean, len(x_test))
    artifact_seeds = seeds
    artifacts.append(
        plot_bars(
            [str(value) for value in artifact_seeds],
            accuracies,
            context.figure_path("accuracy-by-seed.png"),
            title="Test accuracy by training seed (same data and architecture)",
            ylabel="accuracy",
            ylim=(0.0, 1.05),
        )
    )

    metrics = {
        "max_samples": {
            "value": longest,
            "unit": "samples",
            "direction": "neutral",
        },
        "relative_p99_ci_width_smallest_n": {
            "value": sample_rows[0]["relative_ci_width"],
            "unit": "ratio",
            "direction": "lower",
        },
        "relative_p99_ci_width_largest_n": {
            "value": sample_rows[-1]["relative_ci_width"],
            "unit": "ratio",
            "direction": "lower",
        },
        "p99_ci_width_ratio_largest_to_smallest": {
            "value": sample_rows[-1]["relative_ci_width"]
            / max(1e-12, sample_rows[0]["relative_ci_width"]),
            "unit": "ratio",
            "direction": "lower",
        },
        "sessions": {
            "value": session_count,
            "unit": "sessions",
            "direction": "neutral",
        },
        "session_p50_cv": {
            "value": p50_cv,
            "unit": "ratio",
            "direction": "lower",
        },
        "session_p99_cv": {
            "value": p99_cv,
            "unit": "ratio",
            "direction": "lower",
        },
        "session_p50_range_ms": {
            "value": p50_range,
            "unit": "ms (desktop)",
            "direction": "lower",
        },
        "session_p99_range_ms": {
            "value": p99_range,
            "unit": "ms (desktop)",
            "direction": "lower",
        },
        "within_session_p50_ci_width_ms": {
            "value": within_session_width / 1_000_000.0,
            "unit": "ms (desktop)",
            "direction": "lower",
        },
        "paired_p50_difference_ms": {
            "value": paired_p50["value"] / 1_000_000.0,
            "unit": "ms (desktop)",
            "direction": "neutral",
        },
        "paired_p50_excludes_zero": {
            "value": int(paired_p50["excludes_zero"]),
            "unit": "bool",
            "direction": "neutral",
        },
        "paired_p99_difference_ms": {
            "value": paired_p99["value"] / 1_000_000.0,
            "unit": "ms (desktop)",
            "direction": "neutral",
        },
        "paired_p99_excludes_zero": {
            "value": int(paired_p99["excludes_zero"]),
            "unit": "bool",
            "direction": "neutral",
        },
        "pooled_iteration_std_ms": {
            "value": pooled_std_ms,
            "unit": "ms (desktop)",
            "direction": "lower",
        },
        "mde_p50_ms": {
            "value": mde_p50,
            "unit": "ms (desktop)",
            "direction": "lower",
        },
        "mde_p99_from_session_spread_ms": {
            "value": mde_p99_sessions,
            "unit": "ms (desktop)",
            "direction": "lower",
        },
        "required_samples_for_target_effect": {
            "value": required_for_target,
            "unit": "samples per group",
            "direction": "lower",
        },
        "target_effect_ms": {
            "value": target_effect_ms,
            "unit": "ms (desktop)",
            "direction": "neutral",
        },
        "seed_accuracy_mean": {
            "value": accuracy_mean,
            "unit": "ratio",
            "direction": "higher",
        },
        "seed_accuracy_std": {
            "value": accuracy_std,
            "unit": "ratio",
            "direction": "lower",
        },
        "seed_accuracy_range": {
            "value": accuracy_range,
            "unit": "ratio",
            "direction": "lower",
        },
        "binomial_standard_error": {
            "value": binomial_se,
            "unit": "ratio",
            "direction": "lower",
        },
        "test_samples": {
            "value": len(x_test),
            "unit": "samples",
            "direction": "neutral",
        },
        "training_seeds": {
            "value": len(seeds),
            "unit": "runs",
            "direction": "neutral",
        },
    }
    # `mde_p99` computed above is only used to expose the naive scale, which is
    # identically zero for a one-value sample. Keep it out of metrics.

    notes = [
        "All latency figures are desktop wall-clock from time.perf_counter_ns, not MCU timing or WCET.",
        "Bootstrap uses the percentile method with a fixed seed; intervals are conditional on the collected session.",
        "Prefixes of one long session are nested, so the width-versus-n curve is illustrative rather than independent.",
        "Between-session variation includes CPU frequency, scheduling and thermal state that one session cannot see.",
        "The paired comparison times two inputs of the same model in an interleaved loop; pairing removes slow drift, not order effects.",
        "MDE is a normal-approximation planning estimate and assumes independent samples; heavy-tailed P99 violates that assumption.",
        "Seed spread is measured on 60 held-out samples, so binomial sampling error is a large part of the observed difference.",
        f"Reference workload: {model.parameter_count()} parameters, {model.macs()['total_macs']} MACs.",
    ]

    return RunOutput(
        metrics=metrics,
        measurements=measurements,
        artifacts=artifacts,
        notes=notes,
        config={
            "sample_counts": sample_counts,
            "bootstrap_resamples": resamples,
            "sessions": session_count,
            "samples_per_session": samples_per_session,
            "paired_iterations": paired_iterations,
            "training_seeds": seeds,
            "test_samples": int(len(x_test)),
            "session_p50_ms": session_p50,
            "session_p99_ms": session_p99,
            "reference_workload": {
                "parameters": model.parameter_count(),
                "macs": model.macs()["total_macs"],
            },
        },
    )


if __name__ == "__main__":
    main(SPEC, run, __file__)
