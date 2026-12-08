"""Wake-up energy versus compute energy for short inferences.

Deep sleep saves current, but every wake has a cost: the regulator, clock and
peripherals take time to settle before the compute burst can start. For a very
short inference that wake transient can dominate the energy budget, so
"sleep more" is not automatically better.

Three strategies are compared at one inference per second:

* **always idle** — the MCU stays awake at the idle current;
* **deep sleep + wake** — sleep current plus a modelled wake ramp;
* **ideal deep sleep** — sleep current with no wake cost (a lower bound).

The compute duration and the wake duration are swept independently.
"""

from __future__ import annotations

from mica.experiment import ExperimentSpec, RunOutput, main
from mica.plotting import plot_series
from mica.power import PowerState, battery_life_hours, energy_mj

SPEC = ExperimentSpec(
    domain="13-power-profiling",
    slug="sleep-wake",
    title="Wake-up energy versus compute energy",
    description=(
        "Compare always-idle, deep-sleep-with-wake and ideal-sleep strategies; "
        "find where wake overhead dominates a short inference."
    ),
    kind="simulated-hardware",
    default_seed=2026,
)


def run(context):
    config = context.config
    voltage = float(config.get("voltage_v", 3.3))
    period_ms = float(config.get("period_ms", 1000.0))
    sleep_current = float(config.get("sleep_current_ma", 0.005))
    idle_current = float(config.get("idle_current_ma", 1.2))
    wake_extra_current = float(config.get("wake_extra_current_ma", 3.0))
    default_wake_ms = float(config.get("wake_ms", 5.0))
    sensor_current = float(config.get("sensor_current_ma", 0.9))
    sensor_ms = float(config.get("sensor_ms", 5.0))
    compute_current = float(config.get("compute_current_ma", 8.5))
    compute_sweep = [float(v) for v in config.get("compute_ms_sweep", [1.0])]
    wake_sweep = [float(v) for v in config.get("wake_ms_sweep", [1.0])]
    wake_sweep_compute_ms = float(config.get("wake_sweep_compute_ms", 2.0))

    if any(value <= 0.0 for value in compute_sweep + wake_sweep):
        raise ValueError("compute and wake durations must be positive")

    def cycle_energy(
        compute_ms: float,
        wake_ms: float,
        *,
        strategy: str,
    ) -> dict[str, float]:
        sensor_energy = energy_mj(voltage, sensor_current, sensor_ms)
        compute_energy = energy_mj(voltage, compute_current, compute_ms)
        if strategy == "always_idle":
            # The MCU idles for all non-compute time; wake cost is not modelled.
            idle_ms = period_ms - sensor_ms - compute_ms
            if idle_ms < 0.0:
                raise ValueError("period is shorter than the active window")
            base_energy = energy_mj(voltage, idle_current, idle_ms)
            wake_energy = 0.0
        elif strategy == "deep_sleep":
            wake_energy = energy_mj(voltage, wake_extra_current, wake_ms)
            sleep_ms = period_ms - sensor_ms - compute_ms - wake_ms
            if sleep_ms < 0.0:
                raise ValueError("period is shorter than the active window")
            base_energy = energy_mj(voltage, sleep_current, sleep_ms)
        elif strategy == "ideal_sleep":
            wake_energy = 0.0
            sleep_ms = period_ms - sensor_ms - compute_ms
            if sleep_ms < 0.0:
                raise ValueError("period is shorter than the active window")
            base_energy = energy_mj(voltage, sleep_current, sleep_ms)
        else:
            raise ValueError(f"unknown strategy {strategy!r}")

        total = base_energy + sensor_energy + compute_energy + wake_energy
        return {
            "total_mj": float(total),
            "base_mj": float(base_energy),
            "sensor_mj": float(sensor_energy),
            "compute_mj": float(compute_energy),
            "wake_mj": float(wake_energy),
        }

    rows = []
    for compute_ms in compute_sweep:
        deep = cycle_energy(compute_ms, default_wake_ms, strategy="deep_sleep")
        ideal = cycle_energy(compute_ms, default_wake_ms, strategy="ideal_sleep")
        always = cycle_energy(compute_ms, default_wake_ms, strategy="always_idle")
        active_energy = deep["wake_mj"] + deep["sensor_mj"] + deep["compute_mj"]
        rows.append(
            {
                "kind": "compute_sweep",
                "compute_ms": compute_ms,
                "wake_ms": default_wake_ms,
                "deep_sleep_mj": deep["total_mj"],
                "ideal_sleep_mj": ideal["total_mj"],
                "always_idle_mj": always["total_mj"],
                "wake_energy_mj": deep["wake_mj"],
                "compute_energy_mj": deep["compute_mj"],
                "wake_share_of_active": float(
                    deep["wake_mj"] / active_energy
                ),
                "deep_vs_always_fraction": float(
                    deep["total_mj"] / always["total_mj"] - 1.0
                ),
                "wake_overhead_fraction": float(
                    deep["total_mj"] / ideal["total_mj"] - 1.0
                ),
            }
        )

    wake_rows = []
    for wake_ms in wake_sweep:
        deep = cycle_energy(wake_sweep_compute_ms, wake_ms, strategy="deep_sleep")
        ideal = cycle_energy(
            wake_sweep_compute_ms, wake_ms, strategy="ideal_sleep"
        )
        wake_rows.append(
            {
                "kind": "wake_sweep",
                "compute_ms": wake_sweep_compute_ms,
                "wake_ms": wake_ms,
                "deep_sleep_mj": deep["total_mj"],
                "ideal_sleep_mj": ideal["total_mj"],
                "wake_energy_mj": deep["wake_mj"],
                "wake_overhead_fraction": float(
                    deep["total_mj"] / ideal["total_mj"] - 1.0
                ),
            }
        )

    break_even_ms = default_wake_ms * wake_extra_current / compute_current
    by_compute = {row["compute_ms"]: row for row in rows}
    one_ms = by_compute[1.0]
    twenty_ms = by_compute[20.0]

    figure_compute = plot_series(
        [row["compute_ms"] for row in rows],
        {
            "deep sleep + wake": [row["deep_sleep_mj"] for row in rows],
            "ideal sleep": [row["ideal_sleep_mj"] for row in rows],
            "always idle": [row["always_idle_mj"] for row in rows],
        },
        context.figure_path("strategy-energy-vs-compute.png"),
        title="Cycle energy versus compute duration",
        xlabel="compute duration (ms)",
        ylabel="energy per cycle (mJ)",
    )
    figure_wake = plot_series(
        [row["wake_ms"] for row in wake_rows],
        {"wake overhead": [100.0 * row["wake_overhead_fraction"] for row in wake_rows]},
        context.figure_path("wake-overhead-vs-wake-time.png"),
        title="Wake overhead versus wake duration at 2 ms compute",
        xlabel="wake duration (ms)",
        ylabel="energy above ideal sleep (percent)",
    )

    metrics = {
        "period_ms": {"value": period_ms, "unit": "ms", "direction": "neutral"},
        "compute_settings": {
            "value": len(rows),
            "unit": "settings",
            "direction": "neutral",
        },
        "wake_settings": {
            "value": len(wake_rows),
            "unit": "settings",
            "direction": "neutral",
        },
        "break_even_compute_ms": {
            "value": float(break_even_ms),
            "unit": "ms",
            "direction": "lower",
        },
        "wake_share_at_1ms": {
            "value": one_ms["wake_share_of_active"],
            "unit": "fraction",
            "direction": "lower",
        },
        "wake_share_at_20ms": {
            "value": twenty_ms["wake_share_of_active"],
            "unit": "fraction",
            "direction": "lower",
        },
        "wake_overhead_at_1ms": {
            "value": one_ms["wake_overhead_fraction"],
            "unit": "fraction",
            "direction": "lower",
        },
        "wake_overhead_at_20ms": {
            "value": twenty_ms["wake_overhead_fraction"],
            "unit": "fraction",
            "direction": "lower",
        },
        "deep_vs_always_at_1ms": {
            "value": one_ms["deep_vs_always_fraction"],
            "unit": "fraction",
            "direction": "lower",
        },
        "deep_vs_always_at_20ms": {
            "value": twenty_ms["deep_vs_always_fraction"],
            "unit": "fraction",
            "direction": "lower",
        },
    }

    notes = [
        "Wake is modelled as 5 ms of an extra 3.0 mA above the 5 uA sleep current; this is an assumption, not a vendor measurement.",
        "Deep sleep saves energy only when the sleep interval is long enough to pay for the wake transient.",
        "The break-even compute duration is where wake energy equals compute energy: wake_ms * wake_extra_current / compute_current.",
        "The always-idle strategy keeps a 1.2 mA idle current for all non-compute time and has no wake cost.",
        "The ideal-sleep strategy is a lower bound with zero wake cost; it is not implementable on real hardware.",
        "One inference per second is held fixed; the sensor acquisition is a fixed 5 ms at 0.9 mA.",
        "Current is assumed constant within each state; regulator efficiency, decoupling and clock ramp are not modelled.",
        "This is a simulated-hardware budget, not a measurement.",
    ]

    return RunOutput(
        metrics=metrics,
        measurements=rows + wake_rows,
        artifacts=[figure_compute, figure_wake],
        notes=notes,
        config={
            "default_wake_ms": default_wake_ms,
            "wake_extra_current_ma": wake_extra_current,
            "compute_ms_sweep": compute_sweep,
            "wake_ms_sweep": wake_sweep,
        },
    )


if __name__ == "__main__":
    main(SPEC, run, __file__)
