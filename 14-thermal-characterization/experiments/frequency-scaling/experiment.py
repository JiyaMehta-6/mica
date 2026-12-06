"""Latency versus clock frequency with a non-scaling workload fraction.

Raising the clock does not speed up memory waits, bus transactions or fixed
overhead. This experiment separates a workload into a frequency-scaled part and
a fixed part and sweeps both the clock ratio and the fixed fraction.

The model is deliberately simple:

```
latency(f) = base · (m + (1 − m) · f_ref / f)
```

where `m` is the non-scaling fraction. At `m = 0` the workload is pure compute
and speed-up is linear; at `m = 1` it is pure memory and the clock does
nothing. Real workloads sit in between.

This is a `simulated-hardware` model. The host clock was not changed, so no
physical frequency scaling was measured.
"""

from __future__ import annotations

from mica.experiment import ExperimentSpec, RunOutput, main
from mica.plotting import plot_series
from mica.thermal import scale_latency, speedup

SPEC = ExperimentSpec(
    domain="14-thermal-characterization",
    slug="frequency-scaling",
    title="Latency versus clock frequency with non-scaling work",
    description=(
        "Sweep clock ratio and the non-scaling fraction of a workload; show "
        "the bounded speed-up from raising frequency."
    ),
    kind="simulated-hardware",
    default_seed=2026,
)


def run(context):
    config = context.config
    reference = float(config.get("reference_frequency_hz", 64_000_000.0))
    ratios = [float(value) for value in config.get("frequency_ratios", [1.0])]
    memory_fractions = [
        float(value) for value in config.get("memory_fractions", [0.0])
    ]
    base_latency_ms = float(config.get("base_latency_ms", 10.0))
    if any(ratio <= 0.0 for ratio in ratios):
        raise ValueError("frequency ratios must be positive")
    if any(not 0.0 <= value <= 1.0 for value in memory_fractions):
        raise ValueError("memory fractions must lie in [0, 1]")

    rows = []
    for memory_fraction in memory_fractions:
        for ratio in ratios:
            frequency = reference * ratio
            latency_s = scale_latency(
                base_latency_ms / 1000.0,
                reference_frequency_hz=reference,
                frequency_hz=frequency,
                memory_fraction=memory_fraction,
            )
            rows.append(
                {
                    "kind": "frequency_scaling",
                    "memory_fraction": memory_fraction,
                    "frequency_ratio": ratio,
                    "frequency_hz": frequency,
                    "latency_ms": latency_s * 1000.0,
                    "throughput_per_s": 1.0 / latency_s,
                    "speedup": speedup(
                        reference_frequency_hz=reference,
                        frequency_hz=frequency,
                        memory_fraction=memory_fraction,
                    ),
                    # Infinite speed-up is not representable in strict JSON.
                    "asymptotic_speedup": (
                        None if memory_fraction == 0.0 else 1.0 / memory_fraction
                    ),
                }
            )

    def row_at(memory_fraction: float, ratio: float) -> dict:
        return next(
            row
            for row in rows
            if row["memory_fraction"] == memory_fraction
            and row["frequency_ratio"] == ratio
        )

    figure = plot_series(
        [reference * ratio / 1e6 for ratio in ratios],
        {
            f"fixed {int(m * 100)}%": [
                row_at(m, ratio)["latency_ms"] for ratio in ratios
            ]
            for m in memory_fractions
        },
        context.figure_path("latency-vs-frequency.png"),
        title="Latency versus clock for different non-scaling fractions",
        xlabel="clock frequency (MHz)",
        ylabel="latency (ms)",
    )
    speedup_figure = plot_series(
        ratios,
        {
            f"fixed {int(m * 100)}%": [
                row_at(m, ratio)["speedup"] for ratio in ratios
            ]
            for m in memory_fractions
        },
        context.figure_path("speedup-vs-clock-ratio.png"),
        title="Speed-up versus clock ratio",
        xlabel="clock ratio (f / f_ref)",
        ylabel="speed-up",
    )

    pure_compute = row_at(0.0, 2.0)
    partly_fixed = row_at(0.4, 2.0)
    mostly_fixed = row_at(0.8, 2.0)
    half_speed_compute = row_at(0.0, 0.5)
    half_speed_fixed = row_at(0.8, 0.5)

    metrics = {
        "reference_frequency_hz": {
            "value": reference,
            "unit": "Hz",
            "direction": "neutral",
        },
        "base_latency_ms": {
            "value": base_latency_ms,
            "unit": "ms",
            "direction": "neutral",
        },
        "settings": {
            "value": len(rows),
            "unit": "settings",
            "direction": "neutral",
        },
        "speedup_2x_pure_compute": {
            "value": pure_compute["speedup"],
            "unit": "factor",
            "direction": "higher",
        },
        "speedup_2x_40pct_fixed": {
            "value": partly_fixed["speedup"],
            "unit": "factor",
            "direction": "higher",
        },
        "speedup_2x_80pct_fixed": {
            "value": mostly_fixed["speedup"],
            "unit": "factor",
            "direction": "higher",
        },
        "latency_half_clock_pure_compute_ms": {
            "value": half_speed_compute["latency_ms"],
            "unit": "ms",
            "direction": "lower",
        },
        "latency_half_clock_80pct_fixed_ms": {
            "value": half_speed_fixed["latency_ms"],
            "unit": "ms",
            "direction": "lower",
        },
        "max_speedup_80pct_fixed": {
            "value": mostly_fixed["asymptotic_speedup"],
            "unit": "factor",
            "direction": "higher",
        },
        "memory_fraction_settings": {
            "value": len(memory_fractions),
            "unit": "settings",
            "direction": "neutral",
        },
    }

    notes = [
        "The workload is modelled as base_latency * (m + (1-m) * f_ref / f); no kernel was measured.",
        "Base latency is 10 ms at the 64 MHz reference clock.",
        "A non-scaling fraction of 0 is pure compute; 1 is pure memory and gains nothing from a faster clock.",
        "The asymptotic speed-up at infinite frequency is 1/m; for 80% fixed work it is only 1.25x.",
        "Real memory-bound kernels often get worse than this model when the clock rise outpaces memory latency.",
        "No host or board clock was changed; this is a simulated-hardware exercise.",
        "The model ignores voltage scaling, cache effects, pipelining and instruction-level parallelism.",
    ]

    return RunOutput(
        metrics=metrics,
        measurements=rows,
        artifacts=[figure, speedup_figure],
        notes=notes,
        config={
            "reference_frequency_hz": reference,
            "frequency_ratios": ratios,
            "memory_fractions": memory_fractions,
            "base_latency_ms": base_latency_ms,
        },
    )


if __name__ == "__main__":
    main(SPEC, run, __file__)
