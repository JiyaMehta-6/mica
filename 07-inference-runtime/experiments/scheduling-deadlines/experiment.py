"""Simulate fixed-priority periodic scheduling with implicit deadlines.

Three tasks — a sensor sampler, an inference job and a telemetry job — are
released at fixed periods and run non-preemptively. Execution times are scaled
from 0.5× to 2.5× to move utilisation from light to overloaded. The simulation
counts deadline misses and response times for every scale.

This is a deterministic scheduling model, not an RTOS measurement. It shows how
non-preemptive blocking can cause misses below 100% utilisation and how quickly
an overloaded system accumulates backlog.
"""

from __future__ import annotations

import numpy as np

from mica.experiment import ExperimentSpec, RunOutput, main
from mica.plotting import plot_series
from mica.runtime import PeriodicTask, simulate_periodic

SPEC = ExperimentSpec(
    domain="07-inference-runtime",
    slug="scheduling-deadlines",
    title="Periodic scheduling and deadline misses",
    description=(
        "Simulate non-preemptive fixed-priority tasks across a utilisation "
        "sweep; count deadline misses and response times."
    ),
    kind="simulated-hardware",
    default_seed=2026,
)


def run(context):
    config = context.config
    duration_ms = float(config.get("duration_ms", 1000))
    jitter = float(config.get("jitter", 0.1))
    scales = [float(value) for value in config.get("scales", [1.0])]
    task_config = config.get("tasks", [])
    tasks = [
        PeriodicTask(
            name=str(item["name"]),
            period_ms=float(item["period_ms"]),
            execution_ms=float(item["execution_ms"]),
            priority=int(item.get("priority", 0)),
        )
        for item in task_config
    ]

    rng = np.random.default_rng(context.seed)
    rows = []
    for scale in scales:
        result = simulate_periodic(
            tasks,
            duration_ms=duration_ms,
            scale=scale,
            jitter=jitter,
            rng=rng,
        )
        rows.append(
            {
                "scale": scale,
                "utilisation": result["utilisation"],
                "released": result["released"],
                "completed": result["completed"],
                "unfinished": result["unfinished"],
                "deadline_misses": result["deadline_misses"],
                "miss_rate": result["miss_rate"],
                "max_response_ms": result["max_response_ms"],
                "mean_response_ms": result["mean_response_ms"],
                "sensor_misses": result["per_task_misses"]["sensor"],
                "inference_misses": result["per_task_misses"]["inference"],
                "telemetry_misses": result["per_task_misses"]["telemetry"],
            }
        )

    utilisation = [row["utilisation"] for row in rows]
    miss_figure = plot_series(
        utilisation,
        {"deadline miss rate": [row["miss_rate"] for row in rows]},
        context.figure_path("miss-rate-vs-utilisation.png"),
        title="Deadline miss rate versus utilisation (simulation)",
        xlabel="utilisation (execution demand / period)",
        ylabel="miss rate",
    )
    response_figure = plot_series(
        utilisation,
        {"max response": [row["max_response_ms"] for row in rows]},
        context.figure_path("response-time-vs-utilisation.png"),
        title="Maximum response time versus utilisation (simulation)",
        xlabel="utilisation",
        ylabel="response time (ms)",
    )

    zero_miss = [row for row in rows if row["deadline_misses"] == 0]
    first_miss = next((row for row in rows if row["deadline_misses"] > 0), None)
    metrics = {
        "tasks": {"value": len(tasks), "unit": "tasks", "direction": "neutral"},
        "scales": {"value": len(rows), "unit": "points", "direction": "neutral"},
        "max_zero_miss_utilisation": {
            "value": max((row["utilisation"] for row in zero_miss), default=0.0),
            "unit": "ratio",
            "direction": "higher",
        },
        "first_miss_utilisation": {
            "value": first_miss["utilisation"] if first_miss else None,
            "unit": "ratio",
            "direction": "neutral",
        },
        "total_deadline_misses": {
            "value": sum(row["deadline_misses"] for row in rows),
            "unit": "jobs",
            "direction": "lower",
        },
        "total_unfinished": {
            "value": sum(row["unfinished"] for row in rows),
            "unit": "jobs",
            "direction": "lower",
        },
        "max_response_ms": {
            "value": max(row["max_response_ms"] for row in rows),
            "unit": "ms (simulated)",
            "direction": "lower",
        },
        "base_utilisation": {
            "value": sum(task.execution_ms / task.period_ms for task in tasks),
            "unit": "ratio",
            "direction": "neutral",
        },
    }
    for row in rows:
        prefix = f"scale_{row['scale']:.2f}".replace(".", "_")
        metrics[f"{prefix}_utilisation"] = {
            "value": row["utilisation"],
            "unit": "ratio",
            "direction": "neutral",
        }
        metrics[f"{prefix}_misses"] = {
            "value": row["deadline_misses"],
            "unit": "jobs",
            "direction": "lower",
        }
        metrics[f"{prefix}_max_response_ms"] = {
            "value": row["max_response_ms"],
            "unit": "ms (simulated)",
            "direction": "lower",
        }

    notes = [
        "Deterministic simulation of non-preemptive fixed-priority execution with implicit deadlines equal to periods.",
        "A job runs to completion once started; a long lower-priority job can delay a higher-priority release.",
        "Execution times are scaled uniformly; jitter is a seeded uniform ±10% perturbation per job.",
        "Utilisation is the sum of execution demand divided by period, before blocking and jitter.",
        "The simulation uses no RTOS, interrupt controller, cache model or board. It is a scheduling model, not a measurement.",
        "Backlog is allowed to grow in overload; the simulation stops at duration_ms without draining the ready queue, so unfinished counts jobs released but not completed in the window.",
    ]

    return RunOutput(
        metrics=metrics,
        measurements=rows,
        artifacts=[miss_figure, response_figure],
        notes=notes,
        config={
            "duration_ms": duration_ms,
            "jitter": jitter,
            "scales": scales,
            "tasks": task_config,
        },
    )


if __name__ == "__main__":
    main(SPEC, run, __file__)
