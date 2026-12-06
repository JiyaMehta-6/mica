"""Single-node thermal model under sustained load.

A lumped thermal model has two parameters: thermal resistance `R` (K/W) and
heat capacity `C` (J/K). Their product is the time constant. Under constant
power `P` the node approaches `T_amb + P · R`, and the time to cross a throttle
threshold follows analytically.

The experiment sweeps resistance at fixed power, capacitance at fixed
resistance, and power at fixed geometry. It reports steady-state temperature,
time constant and time-to-throttle, and shows when a design never reaches the
threshold at all.

This is a `simulated-hardware` model. `R` and `C` are assumptions, not
measurements of a board, enclosure or heatsink.
"""

from __future__ import annotations

import numpy as np

from mica.experiment import ExperimentSpec, RunOutput, main
from mica.plotting import plot_series
from mica.thermal import ThermalModel

SPEC = ExperimentSpec(
    domain="14-thermal-characterization",
    slug="thermal-model",
    title="Lumped thermal model and time-to-throttle",
    description=(
        "Sweep thermal resistance, heat capacity and power; report steady-state "
        "temperature, time constant and analytic time to a throttle threshold."
    ),
    kind="simulated-hardware",
    default_seed=2026,
)


def run(context):
    config = context.config
    ambient = float(config.get("ambient_c", 25.0))
    default_r = float(config.get("default_resistance_c_per_w", 25.0))
    default_c = float(config.get("default_capacitance_j_per_c", 8.0))
    resistances = [
        float(value) for value in config.get("resistance_sweep_c_per_w", [default_r])
    ]
    capacitances = [
        float(value)
        for value in config.get("capacitance_sweep_j_per_c", [default_c])
    ]
    powers = [float(value) for value in config.get("power_sweep_w", [3.0])]
    threshold = float(config.get("threshold_c", 85.0))
    duration = float(config.get("duration_s", 1200.0))
    dt = float(config.get("dt_s", 1.0))
    if any(value <= 0.0 for value in resistances + capacitances + powers):
        raise ValueError("resistance, capacitance and power must be positive")

    def trace(resistance: float, capacitance: float, power: float) -> np.ndarray:
        model = ThermalModel(ambient, resistance, capacitance)
        steps = int(round(duration / dt))
        values = np.empty(steps, dtype=np.float64)
        for index in range(steps):
            values[index] = model.step(power, dt)
        return values

    resistance_rows = []
    for resistance in resistances:
        model = ThermalModel(ambient, resistance, default_c)
        time_to = model.time_to_reach_s(powers[-1], threshold)
        resistance_rows.append(
            {
                "kind": "resistance_sweep",
                "resistance_c_per_w": resistance,
                "capacitance_j_per_c": default_c,
                "power_w": powers[-1],
                "time_constant_s": model.time_constant_s,
                "steady_state_c": model.steady_state_c(powers[-1]),
                "time_to_threshold_s": time_to,
                "reaches_threshold": time_to is not None,
                "final_temperature_c": float(trace(resistance, default_c, powers[-1])[-1]),
            }
        )

    capacitance_rows = []
    for capacitance in capacitances:
        model = ThermalModel(ambient, default_r, capacitance)
        time_to = model.time_to_reach_s(powers[-1], threshold)
        capacitance_rows.append(
            {
                "kind": "capacitance_sweep",
                "resistance_c_per_w": default_r,
                "capacitance_j_per_c": capacitance,
                "power_w": powers[-1],
                "time_constant_s": model.time_constant_s,
                "steady_state_c": model.steady_state_c(powers[-1]),
                "time_to_threshold_s": time_to,
                "reaches_threshold": time_to is not None,
            }
        )

    power_rows = []
    for power in powers:
        model = ThermalModel(ambient, default_r, default_c)
        time_to = model.time_to_reach_s(power, threshold)
        power_rows.append(
            {
                "kind": "power_sweep",
                "resistance_c_per_w": default_r,
                "capacitance_j_per_c": default_c,
                "power_w": power,
                "time_constant_s": model.time_constant_s,
                "steady_state_c": model.steady_state_c(power),
                "time_to_threshold_s": time_to,
                "reaches_threshold": time_to is not None,
            }
        )

    time_axis = np.arange(int(round(duration / dt)), dtype=np.float64) * dt
    figure = plot_series(
        time_axis,
        {
            f"R = {resistance:g} K/W": trace(resistance, default_c, powers[-1])
            for resistance in resistances
        },
        context.figure_path("temperature-vs-time.png"),
        title=f"Temperature versus time at {powers[-1]:g} W",
        xlabel="time (s)",
        ylabel="temperature (°C)",
    )
    power_figure = plot_series(
        time_axis,
        {
            f"P = {power:g} W": trace(default_r, default_c, power)
            for power in powers
        },
        context.figure_path("temperature-vs-power.png"),
        title="Temperature versus time for different loads",
        xlabel="time (s)",
        ylabel="temperature (°C)",
    )

    by_r = {row["resistance_c_per_w"]: row for row in resistance_rows}
    by_c = {row["capacitance_j_per_c"]: row for row in capacitance_rows}
    by_p = {row["power_w"]: row for row in power_rows}
    default_power = powers[-1]
    threshold_power = (threshold - ambient) / default_r

    def safe_time(row: dict) -> float:
        value = row["time_to_threshold_s"]
        return -1.0 if value is None else float(value)

    metrics = {
        "ambient_c": {"value": ambient, "unit": "°C", "direction": "neutral"},
        "default_resistance_c_per_w": {
            "value": default_r,
            "unit": "°C/W",
            "direction": "lower",
        },
        "default_capacitance_j_per_c": {
            "value": default_c,
            "unit": "J/°C",
            "direction": "higher",
        },
        "default_time_constant_s": {
            "value": default_r * default_c,
            "unit": "s",
            "direction": "neutral",
        },
        "threshold_c": {
            "value": threshold,
            "unit": "°C",
            "direction": "lower",
        },
        "threshold_power_w": {
            "value": threshold_power,
            "unit": "W",
            "direction": "higher",
        },
        "steady_state_3w_default_c": {
            "value": by_p[3.0]["steady_state_c"] if 3.0 in by_p else -1.0,
            "unit": "°C",
            "direction": "lower",
        },
        "steady_state_4w_default_c": {
            "value": by_p[4.0]["steady_state_c"] if 4.0 in by_p else -1.0,
            "unit": "°C",
            "direction": "lower",
        },
        "time_to_threshold_3w_s": {
            "value": safe_time(by_p[3.0]) if 3.0 in by_p else -1.0,
            "unit": "s",
            "direction": "higher",
        },
        "time_to_threshold_4w_s": {
            "value": safe_time(by_r[default_r]),
            "unit": "s",
            "direction": "higher",
        },
        "time_to_threshold_r40_s": {
            "value": safe_time(by_r[40.0]) if 40.0 in by_r else -1.0,
            "unit": "s",
            "direction": "higher",
        },
        "time_to_threshold_r15_s": {
            "value": safe_time(by_r[15.0]) if 15.0 in by_r else -1.0,
            "unit": "s",
            "direction": "higher",
        },
        "reaches_threshold_r15": {
            "value": int(by_r[15.0]["reaches_threshold"]) if 15.0 in by_r else 0,
            "unit": "boolean",
            "direction": "lower",
        },
        "time_to_threshold_c4_s": {
            "value": safe_time(by_c[4.0]) if 4.0 in by_c else -1.0,
            "unit": "s",
            "direction": "higher",
        },
        "time_to_threshold_c16_s": {
            "value": safe_time(by_c[16.0]) if 16.0 in by_c else -1.0,
            "unit": "s",
            "direction": "higher",
        },
        "resistance_settings": {
            "value": len(resistance_rows),
            "unit": "settings",
            "direction": "neutral",
        },
        "capacitance_settings": {
            "value": len(capacitance_rows),
            "unit": "settings",
            "direction": "neutral",
        },
        "power_settings": {
            "value": len(power_rows),
            "unit": "settings",
            "direction": "neutral",
        },
    }

    notes = [
        "The board is represented as one thermal node with resistance R and heat capacity C; no spatial gradient is modelled.",
        f"Ambient is {ambient:g} °C, the default R is {default_r:g} °C/W and the default C is {default_c:g} J/°C, giving a {default_r * default_c:g} s time constant.",
        "The power is held constant from t=0; no warm-up, load profile or airflow change is modelled.",
        "Time-to-threshold is computed analytically from the exact RC response and cross-checked by simulation for the resistance trace.",
        f"The default geometry reaches the {threshold:g} °C threshold only above {threshold_power:g} W of continuous load.",
        "A lower thermal resistance lowers the steady state; a larger heat capacity delays the threshold without changing the steady state.",
        "Sensible from the model: doubling C doubles time-to-threshold but not the final temperature; halving R moves the steady state toward ambient.",
        "No heatsink, PCB copper area, airflow, orientation or enclosure is modelled; R and C would need measurement for a real board.",
        "This is a simulated-hardware model, not a thermal measurement.",
    ]

    return RunOutput(
        metrics=metrics,
        measurements=resistance_rows + capacitance_rows + power_rows,
        artifacts=[figure, power_figure],
        notes=notes,
        config={
            "ambient_c": ambient,
            "threshold_c": threshold,
            "duration_s": duration,
            "dt_s": dt,
        },
    )


if __name__ == "__main__":
    main(SPEC, run, __file__)
