"""Battery life versus inference period for a fixed per-inference energy.

One inference costs the same energy regardless of how often it runs: the
sensor acquisition, compute burst and radio transmission are fixed. What
changes with period is the sleep current accumulated between inferences.

The sweep answers a practical question: how often can a 200 mAh cell afford to
wake, sense, infer and transmit? Detection latency is the period itself, so the
battery life / responsiveness trade-off is explicit. This is a state model, not
a measurement.
"""

from __future__ import annotations

from mica.experiment import ExperimentSpec, RunOutput, main
from mica.plotting import plot_series
from mica.power import PowerState, battery_life_hours

SPEC = ExperimentSpec(
    domain="13-power-profiling",
    slug="duty-cycle",
    title="Battery life versus inference period",
    description=(
        "Sweep the interval between fixed-cost inferences and report average "
        "current, duty fraction, battery life and the latency trade-off."
    ),
    kind="simulated-hardware",
    default_seed=2026,
)


def run(context):
    config = context.config
    voltage = float(config.get("voltage_v", 3.3))
    capacity_mah = float(config.get("battery_capacity_mah", 200.0))
    derating = float(config.get("battery_derating", 0.85))
    always_on_current = float(config.get("always_on_current_ma", 1.2))
    periods = [float(value) for value in config.get("periods_ms", [1000.0])]
    if any(period <= 0.0 for period in periods):
        raise ValueError("periods must be positive")

    sleep = PowerState("sleep", float(config["sleep_current_ma"]), voltage)
    sensor = PowerState("sensor", float(config["sensor_current_ma"]), voltage)
    compute = PowerState("compute", float(config["compute_current_ma"]), voltage)
    radio = PowerState("radio", float(config["radio_current_ma"]), voltage)

    sensor_ms = float(config["sensor_ms"])
    compute_ms = float(config["compute_ms"])
    radio_ms = float(config["radio_ms"])
    active_ms = sensor_ms + compute_ms + radio_ms
    active_energy = (
        sensor.energy_mj(sensor_ms)
        + compute.energy_mj(compute_ms)
        + radio.energy_mj(radio_ms)
    )

    rows = []
    for period in periods:
        if period < active_ms:
            raise ValueError(
                f"period {period} ms is shorter than the {active_ms} ms active window"
            )
        sleep_ms = period - active_ms
        cycle_energy = active_energy + sleep.energy_mj(sleep_ms)
        mean_current = cycle_energy * 1000.0 / (voltage * period)
        life = battery_life_hours(
            capacity_mah, mean_current, derating=derating
        )
        duty_fraction = active_ms / period
        rows.append(
            {
                "kind": "duty_cycle",
                "period_ms": period,
                "active_ms": active_ms,
                "sleep_ms": sleep_ms,
                "duty_fraction": float(duty_fraction),
                "energy_per_inference_mj": float(cycle_energy),
                "average_current_ma": float(mean_current),
                "battery_life_hours": float(life),
                "inferences_per_hour": float(3_600_000.0 / period),
                "max_detection_latency_ms": float(period),
            }
        )

    always_on_life = battery_life_hours(
        capacity_mah, always_on_current + compute.current_ma, derating=derating
    )

    by_period = {row["period_ms"]: row for row in rows}
    one_second = by_period[1000.0]
    one_minute = by_period[60000.0]

    figure_life = plot_series(
        [row["period_ms"] for row in rows],
        {"battery life": [row["battery_life_hours"] for row in rows]},
        context.figure_path("battery-life-vs-period.png"),
        title="Battery life versus inference period (200 mAh, 0.85 derating)",
        xlabel="inference period (ms)",
        ylabel="battery life (h)",
    )
    figure_current = plot_series(
        [row["period_ms"] for row in rows],
        {
            "average current": [row["average_current_ma"] for row in rows],
            "duty fraction (percent)": [
                100.0 * row["duty_fraction"] for row in rows
            ],
        },
        context.figure_path("current-and-duty.png"),
        title="Average current and duty fraction versus period",
        xlabel="inference period (ms)",
        ylabel="mA or percent",
    )

    metrics = {
        "battery_capacity_mah": {
            "value": capacity_mah,
            "unit": "mAh",
            "direction": "neutral",
        },
        "active_ms_per_inference": {
            "value": active_ms,
            "unit": "ms",
            "direction": "lower",
        },
        "energy_per_inference_mj": {
            "value": active_energy,
            "unit": "mJ",
            "direction": "lower",
        },
        "periods": {
            "value": len(rows),
            "unit": "settings",
            "direction": "neutral",
        },
        "battery_life_1s_hours": {
            "value": one_second["battery_life_hours"],
            "unit": "h",
            "direction": "higher",
        },
        "battery_life_60s_hours": {
            "value": one_minute["battery_life_hours"],
            "unit": "h",
            "direction": "higher",
        },
        "average_current_1s_ma": {
            "value": one_second["average_current_ma"],
            "unit": "mA",
            "direction": "lower",
        },
        "average_current_60s_ma": {
            "value": one_minute["average_current_ma"],
            "unit": "mA",
            "direction": "lower",
        },
        "duty_fraction_1s": {
            "value": one_second["duty_fraction"],
            "unit": "fraction",
            "direction": "lower",
        },
        "life_gain_1s_to_60s": {
            "value": float(
                one_minute["battery_life_hours"]
                / one_second["battery_life_hours"]
            ),
            "unit": "factor",
            "direction": "higher",
        },
        "always_on_idle_life_hours": {
            "value": always_on_life,
            "unit": "h",
            "direction": "higher",
        },
        "latency_1s_ms": {
            "value": one_second["max_detection_latency_ms"],
            "unit": "ms",
            "direction": "lower",
        },
        "latency_60s_ms": {
            "value": one_minute["max_detection_latency_ms"],
            "unit": "ms",
            "direction": "lower",
        },
    }

    notes = [
        "Each inference has a fixed 18.2 ms active window: 5 ms sensor, 1.2 ms compute and 12 ms radio.",
        "Between inferences the device draws 5 uA; the 200 mAh cell is derated to 0.85 for temperature, age and converter losses.",
        "Battery life is computed from the average current over each period; no self-discharge, cutoff voltage or temperature dependence is modelled.",
        "Detection latency is defined as the full period because an event just after an inference waits one period.",
        "The always-on comparison assumes the MCU idles at 1.2 mA continuously and still performs the same compute; it has no sleep current.",
        "Currents are assumed constant within each state; real wake transients and radio ramps are not modelled.",
        "The model shows that the radio dominates per-inference energy, so sleeping longer helps but has diminishing returns.",
        "This is a simulated-hardware budget, not a measurement of any board or cell.",
    ]

    return RunOutput(
        metrics=metrics,
        measurements=rows,
        artifacts=[figure_life, figure_current],
        notes=notes,
        config={
            "sensor_ms": sensor_ms,
            "compute_ms": compute_ms,
            "radio_ms": radio_ms,
            "periods_ms": periods,
        },
    )


if __name__ == "__main__":
    main(SPEC, run, __file__)
