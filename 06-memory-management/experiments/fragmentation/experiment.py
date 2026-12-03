"""First-fit versus best-fit arena allocation under fragmentation.

Two traces are used:

1. A deterministic random trace of allocation and free operations, replayed at
   capacities from 1.0x to 3.0x the observed peak live bytes. It shows how much
   headroom fragmentation consumes in aggregate.
2. A hand-built adversarial trace where first-fit fails and best-fit succeeds
   with the same total free memory. It isolates the placement policy.

The allocator is a simulation. It is not a target memory measurement.
"""

from __future__ import annotations

import math

from mica.experiment import ExperimentSpec, RunOutput, main
from mica.memory import ArenaAllocator
from mica.plotting import plot_series

SPEC = ExperimentSpec(
    domain="06-memory-management",
    slug="fragmentation",
    title="Arena fragmentation: first-fit vs best-fit",
    description=(
        "Replay a deterministic allocation trace at several capacities and "
        "compare first-fit and best-fit placement, failures and fragmentation."
    ),
    kind="desktop",
    default_seed=2026,
)


def build_random_trace(config: dict, seed: int) -> list[tuple[str, str, int]]:
    import numpy as np

    rng = np.random.default_rng(seed)
    trace_config = config["random_trace"]
    sizes = [int(value) for value in trace_config["sizes"]]
    weights = [float(value) for value in trace_config["size_weights"]]
    operations = int(trace_config["operations"])
    free_probability = float(trace_config["free_probability"])

    trace: list[tuple[str, str, int]] = []
    live: list[str] = []
    for index in range(operations):
        if live and rng.random() < free_probability:
            name = live.pop(int(rng.integers(len(live))))
            trace.append(("free", name, 0))
        else:
            size = int(rng.choice(sizes, p=weights))
            name = f"block{index}"
            trace.append(("alloc", name, size))
            live.append(name)
    return trace


def unbounded_peak_live(trace: list[tuple[str, str, int]], alignment: int) -> int:
    arena = ArenaAllocator(alignment=alignment)
    peak = 0
    for action, name, size in trace:
        if action == "alloc":
            arena.allocate(name, size)
        else:
            arena.free(name)
        peak = max(peak, arena.live_bytes())
    return peak


def replay(
    trace: list[tuple[str, str, int]],
    *,
    capacity: int,
    alignment: int,
    strategy: str,
) -> dict:
    arena = ArenaAllocator(capacity=capacity, alignment=alignment, strategy=strategy)
    failures = 0
    completed_allocations = 0
    live: set[str] = set()
    for action, name, size in trace:
        if action == "alloc":
            try:
                arena.allocate(name, size)
            except MemoryError:
                failures += 1
            else:
                live.add(name)
                completed_allocations += 1
        elif name in live:
            arena.free(name)
            live.remove(name)
    return {
        "capacity_bytes": int(capacity),
        "strategy": strategy,
        "failures": int(failures),
        "completed_allocations": int(completed_allocations),
        "high_water_bytes": int(arena.high_water),
        "peak_live_bytes": int(arena.peak_live_bytes),
        "final_live_bytes": int(arena.live_bytes()),
        "external_fragmentation": float(arena.external_fragmentation()),
        "largest_free_block_bytes": int(arena.largest_free_block()),
    }


def run_adversarial(config: dict, alignment: int) -> list[dict]:
    setup = config["adversarial_trace"]
    capacity = int(setup["capacity"])
    rows = []
    for strategy in ("first-fit", "best-fit"):
        arena = ArenaAllocator(capacity=capacity, alignment=alignment, strategy=strategy)
        for name, size in setup["allocations"]:
            arena.allocate(str(name), int(size))
        for name in setup["frees"]:
            arena.free(str(name))
        failures = 0
        for name, size in setup["final_requests"]:
            try:
                arena.allocate(str(name), int(size))
            except MemoryError:
                failures += 1
        rows.append(
            {
                "trace": "adversarial",
                "capacity_multiplier": None,
                "capacity_bytes": capacity,
                "strategy": strategy,
                "failures": failures,
                "completed_allocations": len(setup["allocations"])
                + len(setup["final_requests"])
                - failures,
                "high_water_bytes": arena.high_water,
                "peak_live_bytes": arena.peak_live_bytes,
                "final_live_bytes": arena.live_bytes(),
                "external_fragmentation": arena.external_fragmentation(),
                "largest_free_block_bytes": arena.largest_free_block(),
            }
        )
    return rows


def run(context):
    config = context.config
    alignment = int(config.get("alignment", 8))
    trace = build_random_trace(config, context.seed)
    peak_live = unbounded_peak_live(trace, alignment)
    multipliers = [float(value) for value in config["capacity_multipliers"]]

    measurements: list[dict] = []
    failure_curves: dict[str, list[int]] = {"first-fit": [], "best-fit": []}
    fragmentation_curves: dict[str, list[float]] = {"first-fit": [], "best-fit": []}
    capacities: list[int] = []

    for multiplier in multipliers:
        capacity = int(math.ceil(peak_live * multiplier / 64.0) * 64)
        capacities.append(capacity)
        for strategy in ("first-fit", "best-fit"):
            row = replay(
                trace,
                capacity=capacity,
                alignment=alignment,
                strategy=strategy,
            )
            row.update({"trace": "random", "capacity_multiplier": multiplier})
            measurements.append(row)
            failure_curves[strategy].append(row["failures"])
            fragmentation_curves[strategy].append(row["external_fragmentation"])

    adversarial = run_adversarial(config, alignment)
    measurements.extend(adversarial)

    failure_figure = plot_series(
        [100.0 * value for value in multipliers],
        failure_curves,
        context.figure_path("failures-vs-capacity.png"),
        title="Allocation failures on a fixed random trace",
        xlabel="capacity as % of peak live bytes",
        ylabel="failed allocations",
    )
    fragmentation_figure = plot_series(
        [100.0 * value for value in multipliers],
        fragmentation_curves,
        context.figure_path("fragmentation-vs-capacity.png"),
        title="External fragmentation after the trace",
        xlabel="capacity as % of peak live bytes",
        ylabel="largest-free-block deficit",
    )

    def minimum_zero_failure(strategy: str) -> int:
        best = None
        for row in measurements:
            if (
                row["trace"] == "random"
                and row["strategy"] == strategy
                and row["failures"] == 0
            ):
                best = row["capacity_bytes"] if best is None else min(best, row["capacity_bytes"])
        return int(best or 0)

    adversarial_first = next(
        row for row in adversarial if row["strategy"] == "first-fit"
    )
    adversarial_best = next(
        row for row in adversarial if row["strategy"] == "best-fit"
    )
    at_125 = [
        row
        for row in measurements
        if row["trace"] == "random" and row["capacity_multiplier"] == 1.25
    ]

    metrics = {
        "trace_peak_live_bytes": {
            "value": int(peak_live),
            "unit": "bytes",
            "direction": "lower",
        },
        "first_fit_min_capacity_zero_failures": {
            "value": minimum_zero_failure("first-fit"),
            "unit": "bytes",
            "direction": "lower",
        },
        "best_fit_min_capacity_zero_failures": {
            "value": minimum_zero_failure("best-fit"),
            "unit": "bytes",
            "direction": "lower",
        },
        "adversarial_first_fit_failures": {
            "value": adversarial_first["failures"],
            "unit": "count",
            "direction": "lower",
        },
        "adversarial_best_fit_failures": {
            "value": adversarial_best["failures"],
            "unit": "count",
            "direction": "lower",
        },
        "fragmentation_at_125pct_first_fit": {
            "value": next(
                row["external_fragmentation"]
                for row in at_125
                if row["strategy"] == "first-fit"
            ),
            "unit": "ratio",
            "direction": "lower",
        },
        "fragmentation_at_125pct_best_fit": {
            "value": next(
                row["external_fragmentation"]
                for row in at_125
                if row["strategy"] == "best-fit"
            ),
            "unit": "ratio",
            "direction": "lower",
        },
    }
    for row in measurements:
        if row["trace"] != "random":
            continue
        key = f"{row['strategy'].replace('-', '_')}_at_{int(round(row['capacity_multiplier'] * 100))}pct"
        metrics[f"{key}_high_water_bytes"] = {
            "value": row["high_water_bytes"],
            "unit": "bytes",
            "direction": "lower",
        }

    notes = [
        "Simulation only: the allocator models offsets, alignment and coalescing; it does not measure a heap or SRAM watermark.",
        "The random trace is generated deterministically from the configured seed and size distribution.",
        "At exactly the observed peak live demand, a real allocator can still fail because the peak may require a contiguous block that is no longer available.",
        "The adversarial trace is constructed so first-fit splits a large early block while best-fit consumes an exact-fit block; it demonstrates policy sensitivity, not a general ranking.",
        "Metadata, stack, static buffers and operator workspaces are excluded from every capacity figure.",
    ]

    return RunOutput(
        metrics=metrics,
        measurements=measurements,
        artifacts=[failure_figure, fragmentation_figure],
        notes=notes,
        config={
            "alignment": alignment,
            "random_trace": config["random_trace"],
            "capacity_multipliers": multipliers,
            "adversarial_trace": config["adversarial_trace"],
            "peak_live_bytes": int(peak_live),
        },
    )


if __name__ == "__main__":
    main(SPEC, run, __file__)
