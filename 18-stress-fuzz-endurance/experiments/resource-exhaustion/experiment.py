"""Exhaust the tensor arena and a bounded queue, and check failure behaviour.

The arena scenario allocates fixed-size tensors until the allocator raises
``MemoryError``, then frees everything and verifies that coalescing restores a
single free block. The queue scenario compares three overflow policies under a
producer that is faster than the consumer.

Both are deterministic simulations. They define and check failure behaviour;
they do not measure a target heap or an RTOS queue.
"""

from __future__ import annotations

from mica.experiment import ExperimentSpec, RunOutput, main
from mica.memory import ArenaAllocator
from mica.plotting import plot_grouped_bars, plot_series

SPEC = ExperimentSpec(
    domain="18-stress-fuzz-endurance",
    slug="resource-exhaustion",
    title="Arena and queue exhaustion behaviour",
    description=(
        "Allocate until the arena fails, verify recovery after free, and "
        "compare drop-oldest, drop-newest and blocking queue policies."
    ),
    kind="desktop",
    default_seed=2026,
)


def run(context):
    config = context.config
    arena_config = config.get("arena", {})
    queue_config = config.get("queue", {})
    capacities = [int(value) for value in arena_config.get("capacities", [64, 128])]
    block_size = int(arena_config.get("block_size", 16))
    strategies = list(arena_config.get("strategies", ["first-fit", "best-fit"]))
    alignment = int(arena_config.get("alignment", 8))

    rows: list[dict] = []
    allocation_curves: dict[str, list[int]] = {strategy: [] for strategy in strategies}

    for capacity in capacities:
        for strategy in strategies:
            arena = ArenaAllocator(
                capacity=capacity, alignment=alignment, strategy=strategy
            )
            allocations = 0
            while True:
                try:
                    arena.allocate(f"block{allocations}", block_size)
                except MemoryError:
                    break
                allocations += 1
            failed_at = arena.failure_count
            live_before_free = arena.live_bytes()
            for index in range(allocations):
                arena.free(f"block{index}")
            recovered = (
                arena.live_bytes() == 0
                and arena.largest_free_block() == capacity
                and not arena.allocations
            )
            rows.append(
                {
                    "component": "arena",
                    "capacity_bytes": capacity,
                    "strategy": strategy,
                    "block_size_bytes": block_size,
                    "allocations_before_failure": allocations,
                    "live_bytes_before_free": live_before_free,
                    "high_water_bytes": arena.high_water,
                    "failure_count": failed_at,
                    "recovered_after_free": bool(recovered),
                    "largest_free_block_bytes": arena.largest_free_block(),
                }
            )
            allocation_curves[strategy].append(allocations)

    queue_config_capacity = int(queue_config.get("capacity", 8))
    ticks = int(queue_config.get("ticks", 200))
    producer_per_tick = int(queue_config.get("producer_per_tick", 4))
    consumer_per_tick = int(queue_config.get("consumer_per_tick", 3))
    policies = list(queue_config.get("policies", ["drop-oldest", "drop-newest", "block"]))

    queue_rows: list[dict] = []
    for policy in policies:
        queue: list[int] = []
        produced = 0
        delivered = 0
        dropped = 0
        blocked = 0
        max_depth = 0
        next_item = 0
        for _ in range(ticks):
            for _ in range(producer_per_tick):
                if len(queue) >= queue_config_capacity:
                    if policy == "drop-newest":
                        dropped += 1
                        produced += 1
                        next_item += 1
                    elif policy == "drop-oldest":
                        queue.pop(0)
                        dropped += 1
                        queue.append(next_item)
                        produced += 1
                        next_item += 1
                    else:  # block: apply backpressure, do not create the item
                        blocked += 1
                    continue
                queue.append(next_item)
                produced += 1
                next_item += 1
                max_depth = max(max_depth, len(queue))
            for _ in range(consumer_per_tick):
                if queue:
                    queue.pop(0)
                    delivered += 1
            max_depth = max(max_depth, len(queue))
        rows.append(
            {
                "component": "queue",
                "capacity_items": queue_config_capacity,
                "policy": policy,
                "ticks": ticks,
                "produced": produced,
                "delivered": delivered,
                "dropped": dropped,
                "blocked_productions": blocked,
                "max_depth": max_depth,
                "final_depth": len(queue),
            }
        )
        queue_rows.append(rows[-1])

    arena_figure = plot_series(
        capacities,
        allocation_curves,
        context.figure_path("allocations-before-failure.png"),
        title="Fixed-size allocations before arena exhaustion",
        xlabel="arena capacity (bytes)",
        ylabel="allocations before MemoryError",
    )
    queue_figure = plot_grouped_bars(
        policies,
        {
            "delivered": [row["delivered"] for row in queue_rows],
            "dropped": [row["dropped"] for row in queue_rows],
            "blocked": [row["blocked_productions"] for row in queue_rows],
        },
        context.figure_path("queue-policy-outcomes.png"),
        title="Queue outcomes by overflow policy",
        ylabel="items",
    )

    arena_rows = [row for row in rows if row["component"] == "arena"]
    total_failures = sum(row["failure_count"] for row in arena_rows)
    recovered = sum(1 for row in arena_rows if row["recovered_after_free"])

    metrics = {
        "arena_scenarios": {
            "value": len(arena_rows),
            "unit": "scenarios",
            "direction": "neutral",
        },
        "arena_memory_errors": {
            "value": total_failures,
            "unit": "count",
            "direction": "lower",
        },
        "arena_recovered_after_free": {
            "value": recovered,
            "unit": "scenarios",
            "direction": "higher",
        },
        "queue_policies": {
            "value": len(queue_rows),
            "unit": "policies",
            "direction": "neutral",
        },
    }
    for row in arena_rows:
        key = f"arena_{row['capacity_bytes']}B_{row['strategy'].replace('-', '_')}"
        metrics[f"{key}_allocations"] = {
            "value": row["allocations_before_failure"],
            "unit": "count",
            "direction": "higher",
        }
    for row in queue_rows:
        key = row["policy"].replace("-", "_")
        metrics[f"queue_{key}_delivered"] = {
            "value": row["delivered"],
            "unit": "items",
            "direction": "higher",
        }
        metrics[f"queue_{key}_dropped"] = {
            "value": row["dropped"],
            "unit": "items",
            "direction": "lower",
        }
        metrics[f"queue_{key}_blocked"] = {
            "value": row["blocked_productions"],
            "unit": "items",
            "direction": "lower",
        }
        metrics[f"queue_{key}_max_depth"] = {
            "value": row["max_depth"],
            "unit": "items",
            "direction": "lower",
        }

    notes = [
        "Simulation only: the arena models offsets, alignment and coalescing; no target heap or SRAM watermark was measured.",
        "Every arena scenario is expected to fail eventually; the useful result is that failure is explicit, counted, and does not corrupt the free list.",
        "Recovery is checked by freeing all successful allocations and requiring one free block equal to the full capacity.",
        "The queue is an in-memory list with a fixed capacity. 'block' models producer backpressure by not creating excess items; it does not model a real blocking call or scheduler.",
        "Drop policies discard work silently except for the counter; a real system must decide whether dropping is acceptable for the application.",
        "Fixed-size allocation makes the arena bound trivial. Mixed-size traces and fragmentation are studied in domain 06.",
    ]

    return RunOutput(
        metrics=metrics,
        measurements=rows,
        artifacts=[arena_figure, queue_figure],
        notes=notes,
        config={
            "arena": {
                "capacities": capacities,
                "block_size": block_size,
                "strategies": strategies,
                "alignment": alignment,
            },
            "queue": {
                "capacity": queue_config_capacity,
                "ticks": ticks,
                "producer_per_tick": producer_per_tick,
                "consumer_per_tick": consumer_per_tick,
                "policies": policies,
            },
        },
    )


if __name__ == "__main__":
    main(SPEC, run, __file__)
