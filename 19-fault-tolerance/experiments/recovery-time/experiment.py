"""Recovery time after a fault for cold boot, task restart and warm standby.

A fault stops the inference loop. Recovery then follows one of three paths:

* **cold** — boot ROM, bootloader, firmware init, load the model from flash,
  verify its checksum, warm up;
* **cold without verification** — the same path but skip the integrity check;
* **cached** — restart the inference task while the model stays in RAM,
  reinitialise buffers and warm up;
* **standby** — switch to an already initialised instance.

Model size scales the flash-load and checksum stages of a cold boot; the cached
and standby paths are independent of size. The experiment sweeps 0.1 to 16 MB
and reports P50/P95/P99 recovery time and the number of 20 ms inference slots
missed.

This is a `simulated-hardware` model. The stage times are documented
assumptions, not measurements of a particular bootloader, flash part or RTOS.
"""

from __future__ import annotations

import numpy as np

from mica.experiment import ExperimentSpec, RunOutput, main
from mica.faults import recovery_sample, summarize_recovery_times
from mica.plotting import plot_series

SPEC = ExperimentSpec(
    domain="19-fault-tolerance",
    slug="recovery-time",
    title="Recovery time after a fault by strategy and model size",
    description=(
        "Model cold boot, cold boot without checksum verification, task "
        "restart and warm standby; report recovery percentiles and missed "
        "inference slots."
    ),
    kind="simulated-hardware",
    default_seed=2026,
)

STRATEGY_MAP = {
    "cold": ("cold", True),
    "cold_no_verify": ("cold", False),
    "cached": ("cached", True),
    "standby": ("standby", True),
}


def run(context):
    config = context.config
    trials = int(config.get("trials", 400))
    jitter_sigma = float(config.get("jitter_sigma", 0.12))
    inference_period_ms = float(config.get("inference_period_ms", 20.0))
    model_sizes = [float(value) for value in config.get("model_sizes_mb", [1.0])]
    strategies = [str(value) for value in config.get("strategies", ["cold"])]
    stages = config.get("stages_ms", {})
    if trials < 1:
        raise ValueError("trials must be >= 1")
    if not model_sizes or any(size <= 0.0 for size in model_sizes):
        raise ValueError("model sizes must be positive")
    if any(strategy not in STRATEGY_MAP for strategy in strategies):
        raise ValueError(f"unknown strategies: {strategies}")

    stage_values = {
        "boot_rom_ms": float(stages.get("boot_rom_ms", 4.0)),
        "bootloader_ms": float(stages.get("bootloader_ms", 12.0)),
        "firmware_init_ms": float(stages.get("firmware_init_ms", 22.0)),
        "flash_read_mbps": float(stages.get("flash_read_mbps", 20.0)),
        "checksum_mbps": float(stages.get("checksum_mbps", 80.0)),
        "warmup_ms": float(stages.get("warmup_ms", 8.0)),
        "task_restart_ms": float(stages.get("task_restart_ms", 2.0)),
        "buffer_init_ms": float(stages.get("buffer_init_ms", 3.0)),
        "cached_warmup_ms": float(stages.get("cached_warmup_ms", 7.0)),
        "standby_switch_ms": float(stages.get("standby_switch_ms", 1.5)),
    }

    rows = []
    for size_index, size in enumerate(model_sizes):
        for strategy_index, strategy in enumerate(strategies):
            inner_strategy, verify = STRATEGY_MAP[strategy]
            rng = np.random.default_rng(
                context.seed
                + size_index * 10_000
                + strategy_index * 1_000
            )
            times = np.asarray(
                [
                    recovery_sample(
                        inner_strategy,
                        model_size_mb=size,
                        verify_model=verify,
                        rng=rng,
                        jitter_sigma=jitter_sigma,
                        **stage_values,
                    )
                    for _ in range(trials)
                ]
            )
            summary = summarize_recovery_times(
                times, inference_period_s=inference_period_ms / 1000.0
            )
            rows.append(
                {
                    "kind": "recovery",
                    "strategy": strategy,
                    "model_size_mb": size,
                    "samples": summary["samples"],
                    "mean_ms": summary["mean_s"] * 1000.0,
                    "p50_ms": summary["p50_s"] * 1000.0,
                    "p95_ms": summary["p95_s"] * 1000.0,
                    "p99_ms": summary["p99_s"] * 1000.0,
                    "max_ms": summary["max_s"] * 1000.0,
                    "lost_slots_mean": summary["lost_slots_mean"],
                    "lost_slots_p99": summary["lost_slots_p99"],
                }
            )

    by_key = {
        (row["strategy"], row["model_size_mb"]): row for row in rows
    }

    def value(strategy: str, size: float, key: str) -> float:
        row = by_key.get((strategy, size))
        return float(row[key]) if row is not None else -1.0

    cold_sizes = [size for size in model_sizes]
    figure_cold = plot_series(
        cold_sizes,
        {
            "cold with verification": [
                value("cold", size, "p50_ms") for size in cold_sizes
            ],
            **(
                {
                    "cold without verification": [
                        value("cold_no_verify", size, "p50_ms")
                        for size in cold_sizes
                    ]
                }
                if "cold_no_verify" in strategies
                else {}
            ),
        },
        context.figure_path("cold-recovery-vs-model-size.png"),
        title="Cold-boot recovery versus model size",
        xlabel="model size (MB)",
        ylabel="P50 recovery time (ms)",
    )
    figure_cached = plot_series(
        cold_sizes,
        {
            "cached": [value("cached", size, "p50_ms") for size in cold_sizes],
            "standby": [value("standby", size, "p50_ms") for size in cold_sizes],
        },
        context.figure_path("cached-recovery-vs-model-size.png"),
        title="Task-restart and standby recovery",
        xlabel="model size (MB)",
        ylabel="P50 recovery time (ms)",
    )

    largest = max(model_sizes)
    metrics = {
        "trials": {"value": trials, "unit": "trials", "direction": "neutral"},
        "jitter_sigma": {
            "value": jitter_sigma,
            "unit": "lognormal sigma",
            "direction": "neutral",
        },
        "inference_period_ms": {
            "value": inference_period_ms,
            "unit": "ms",
            "direction": "neutral",
        },
        "model_sizes": {
            "value": len(model_sizes),
            "unit": "settings",
            "direction": "neutral",
        },
        "strategies": {
            "value": len(strategies),
            "unit": "settings",
            "direction": "neutral",
        },
        "cold_0p1mb_p50_ms": {
            "value": value("cold", 0.1, "p50_ms"),
            "unit": "ms",
            "direction": "lower",
        },
        "cold_16mb_p50_ms": {
            "value": value("cold", 16.0, "p50_ms"),
            "unit": "ms",
            "direction": "lower",
        },
        "cold_16mb_p99_ms": {
            "value": value("cold", 16.0, "p99_ms"),
            "unit": "ms",
            "direction": "lower",
        },
        "cached_p50_ms": {
            "value": value("cached", largest, "p50_ms"),
            "unit": "ms",
            "direction": "lower",
        },
        "standby_p50_ms": {
            "value": value("standby", largest, "p50_ms"),
            "unit": "ms",
            "direction": "lower",
        },
        "cold_speedup_over_cached_16mb": {
            "value": value("cold", 16.0, "p50_ms")
            / max(value("cached", 16.0, "p50_ms"), 1e-9),
            "unit": "factor",
            "direction": "higher",
        },
        "cold_verify_overhead_16mb_ms": {
            "value": value("cold", 16.0, "mean_ms")
            - value("cold_no_verify", 16.0, "mean_ms"),
            "unit": "ms",
            "direction": "lower",
        },
        "lost_slots_cold_16mb_mean": {
            "value": value("cold", 16.0, "lost_slots_mean"),
            "unit": "inferences",
            "direction": "lower",
        },
        "lost_slots_cached_mean": {
            "value": value("cached", largest, "lost_slots_mean"),
            "unit": "inferences",
            "direction": "lower",
        },
    }

    notes = [
        "Cold stages: 4 ms boot ROM, 12 ms bootloader, 22 ms firmware init, model load at 20 MB/s, CRC-32 verification at 80 MB/s, 8 ms warm-up.",
        "Cached stages: 2 ms task restart, 3 ms buffer init, 7 ms warm-up; the model is assumed to remain in RAM across the fault, which is not true for a full power-on reset.",
        "Standby stages: 1.5 ms switch and 7 ms warm-up; a second instance is assumed to be already initialised and model-resident.",
        "Each stage gets an independent lognormal multiplier with sigma 0.12; 400 trials are used per strategy and model size.",
        "Model load time is model_size / 20 MB/s and verification is model_size / 80 MB/s, so a 16 MB model spends 800 ms loading and 200 ms verifying.",
        "Lost inference slots are floor(recovery_time / 20 ms); no queue carry-over or deadline phase is modelled.",
        "Cached and standby times are independent of model size because no flash read or full reinitialisation occurs.",
        "The cached path assumes a reset that preserves RAM. A brown-out or watchdog reset usually clears RAM, so cached recovery is only plausible for a task-level restart, not a chip reset.",
        "No cache warming, flash read cache, wear levelling, compressed model, DMA overlap or parallel verification is modelled.",
        "These are documented assumptions, not measurements of a real boot chain; this is a simulated-hardware study.",
    ]

    return RunOutput(
        metrics=metrics,
        measurements=rows,
        artifacts=[figure_cold, figure_cached],
        notes=notes,
        config={
            "trials": trials,
            "jitter_sigma": jitter_sigma,
            "inference_period_ms": inference_period_ms,
            "model_sizes_mb": model_sizes,
            "strategies": strategies,
            "stages_ms": stage_values,
        },
    )


if __name__ == "__main__":
    main(SPEC, run, __file__)
