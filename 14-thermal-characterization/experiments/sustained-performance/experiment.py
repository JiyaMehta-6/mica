"""Sustained inference with thermal throttling and hysteresis.

A 30-minute simulated run keeps a fixed inference loop busy. A single-node
thermal model heats the board; at 85 °C the controller drops the clock from
100 to 60 MHz and lowers the voltage, and it returns to full speed only after
cooling to 80 °C. The run reports time to first throttle, throttled fraction,
sustained latency, throughput and temperature.

Two cooling designs are compared: a reference 25 °C/W board and an improved
15 °C/W board. Neither is a measurement; the thermal parameters are assumptions.
"""

from __future__ import annotations

import numpy as np

from mica.experiment import ExperimentSpec, RunOutput, main
from mica.plotting import plot_series
from mica.thermal import ThermalModel, simulate_sustained

SPEC = ExperimentSpec(
    domain="14-thermal-characterization",
    slug="sustained-performance",
    title="Sustained inference under thermal throttling",
    description=(
        "Simulate a 30-minute inference loop with 85/80 °C throttle hysteresis; "
        "compare reference and improved cooling."
    ),
    kind="simulated-hardware",
    default_seed=2026,
)


def run(context):
    config = context.config
    duration = float(config.get("duration_s", 1800.0))
    dt = float(config.get("dt_s", 1.0))
    ambient = float(config.get("ambient_c", 25.0))
    reference_frequency = float(config.get("reference_frequency_hz", 1e8))
    base_latency_ms = float(config.get("base_latency_ms", 10.0))
    memory_fraction = float(config.get("memory_fraction", 0.3))
    static_power = float(config.get("static_power_w", 0.1))
    dynamic_power = float(config.get("dynamic_power_w", 2.9))
    throttle_temperature = float(config.get("throttle_temperature_c", 85.0))
    recover_temperature = float(config.get("recover_temperature_c", 80.0))
    throttled_frequency = float(
        config.get("throttled_frequency_hz", 0.6 * reference_frequency)
    )
    voltage_ratio = float(config.get("voltage_ratio", 0.9))
    capacitance = float(config.get("capacitance_j_per_c", 8.0))
    scenarios = config.get("scenarios", [])

    if not scenarios:
        raise ValueError("at least one scenario is required")

    traces = {}
    summary_rows = []
    for scenario in scenarios:
        name = str(scenario["name"])
        resistance = float(scenario["resistance_c_per_w"])
        model = ThermalModel(ambient, resistance, capacitance)
        result = simulate_sustained(
            model=model,
            duration_s=duration,
            dt_s=dt,
            reference_frequency_hz=reference_frequency,
            base_latency_s=base_latency_ms / 1000.0,
            memory_fraction=memory_fraction,
            static_power_w=static_power,
            dynamic_power_reference_w=dynamic_power,
            throttle_temperature_c=throttle_temperature,
            recover_temperature_c=recover_temperature,
            throttled_frequency_hz=throttled_frequency,
            throttled_voltage_ratio=voltage_ratio,
        )
        traces[name] = result
        initial_throughput = 1.0 / result["initial_latency_s"]
        sustained_throughput = 1.0 / result["mean_latency_s"]
        summary_rows.append(
            {
                "kind": "scenario",
                "scenario": name,
                "resistance_c_per_w": resistance,
                "time_constant_s": result["time_constant_s"],
                "first_throttle_s": result["first_throttle_s"],
                "throttled_fraction": result["throttled_fraction"],
                "max_temperature_c": result["max_temperature_c"],
                "final_temperature_c": result["final_temperature_c"],
                "mean_frequency_hz": result["mean_frequency_hz"],
                "initial_throughput_per_s": float(initial_throughput),
                "sustained_throughput_per_s": float(sustained_throughput),
                "throughput_ratio": float(sustained_throughput / initial_throughput),
                "latency_penalty": result["latency_penalty"],
                "mean_latency_ms": result["mean_latency_s"] * 1000.0,
            }
        )

    time_axis = np.arange(len(next(iter(traces.values()))["temperatures_c"])) * dt
    figure_temperature = plot_series(
        time_axis,
        {
            f"{name}": result["temperatures_c"]
            for name, result in traces.items()
        },
        context.figure_path("temperature-sustained.png"),
        title="Temperature during a 30-minute inference run",
        xlabel="time (s)",
        ylabel="temperature (°C)",
    )
    figure_latency = plot_series(
        time_axis,
        {
            f"{name}": result["latencies_s"] * 1000.0
            for name, result in traces.items()
        },
        context.figure_path("latency-sustained.png"),
        title="Inference latency during the run",
        xlabel="time (s)",
        ylabel="latency (ms)",
    )
    figure_frequency = plot_series(
        time_axis,
        {
            f"{name}": result["frequencies_hz"] / 1e6
            for name, result in traces.items()
        },
        context.figure_path("frequency-sustained.png"),
        title="Clock frequency during the run",
        xlabel="time (s)",
        ylabel="frequency (MHz)",
    )

    by_name = {row["scenario"]: row for row in summary_rows}
    reference_row = summary_rows[0]
    improved_row = summary_rows[-1]
    reference_initial = reference_row["initial_throughput_per_s"]
    improved_initial = improved_row["initial_throughput_per_s"]

    metrics = {
        "duration_s": {"value": duration, "unit": "s", "direction": "neutral"},
        "reference_frequency_hz": {
            "value": reference_frequency,
            "unit": "Hz",
            "direction": "higher",
        },
        "throttled_frequency_hz": {
            "value": throttled_frequency,
            "unit": "Hz",
            "direction": "higher",
        },
        "throttle_temperature_c": {
            "value": throttle_temperature,
            "unit": "°C",
            "direction": "lower",
        },
        "recover_temperature_c": {
            "value": recover_temperature,
            "unit": "°C",
            "direction": "lower",
        },
        "reference_first_throttle_s": {
            "value": (
                -1.0
                if reference_row["first_throttle_s"] is None
                else float(reference_row["first_throttle_s"])
            ),
            "unit": "s",
            "direction": "higher",
        },
        "reference_throttled_fraction": {
            "value": reference_row["throttled_fraction"],
            "unit": "fraction",
            "direction": "lower",
        },
        "reference_max_temperature_c": {
            "value": reference_row["max_temperature_c"],
            "unit": "°C",
            "direction": "lower",
        },
        "reference_sustained_throughput": {
            "value": reference_row["sustained_throughput_per_s"],
            "unit": "inference/s",
            "direction": "higher",
        },
        "reference_throughput_ratio": {
            "value": reference_row["throughput_ratio"],
            "unit": "fraction",
            "direction": "higher",
        },
        "reference_latency_penalty": {
            "value": reference_row["latency_penalty"],
            "unit": "fraction",
            "direction": "lower",
        },
        "improved_first_throttle_s": {
            "value": (
                -1.0
                if improved_row["first_throttle_s"] is None
                else float(improved_row["first_throttle_s"])
            ),
            "unit": "s",
            "direction": "higher",
        },
        "improved_throttled_fraction": {
            "value": improved_row["throttled_fraction"],
            "unit": "fraction",
            "direction": "lower",
        },
        "improved_max_temperature_c": {
            "value": improved_row["max_temperature_c"],
            "unit": "°C",
            "direction": "lower",
        },
        "improved_sustained_throughput": {
            "value": improved_row["sustained_throughput_per_s"],
            "unit": "inference/s",
            "direction": "higher",
        },
        "improved_throughput_ratio": {
            "value": improved_row["throughput_ratio"],
            "unit": "fraction",
            "direction": "higher",
        },
        "throughput_gain_improved_vs_reference": {
            "value": float(
                (improved_row["sustained_throughput_per_s"] / improved_initial)
                / (reference_row["sustained_throughput_per_s"] / reference_initial)
            ),
            "unit": "factor",
            "direction": "higher",
        },
        "scenarios": {
            "value": len(summary_rows),
            "unit": "settings",
            "direction": "neutral",
        },
    }

    notes = [
        "The run is 1800 simulated seconds at 1 s resolution; no wall-clock or board time is involved.",
        "At 100 MHz the loop draws 0.1 W static plus 2.9 W dynamic at nominal voltage; throttling to 60 MHz with a 0.9 voltage ratio reduces dynamic power to about 1.41 W.",
        "The controller throttles at 85 °C and recovers only below 80 °C, creating hysteresis rather than continuous modulation.",
        "Latency uses a 30% non-scaling workload fraction; at 60 MHz the compute part costs 1.67x longer, so throttled latency is 1.47x the full-speed latency.",
        "The reference board is 25 °C/W with 8 J/°C; the improved board is 15 °C/W with the same heat capacity.",
        "The model has one thermal node, constant ambient and no airflow, heatsink or enclosure geometry.",
        "The model does not include leakage-power growth with temperature, which would make throttling worse on real silicon.",
        "This is a simulated-hardware study, not a measured sustained-performance run.",
    ]

    return RunOutput(
        metrics=metrics,
        measurements=summary_rows,
        artifacts=[figure_temperature, figure_latency, figure_frequency],
        notes=notes,
        config={
            "duration_s": duration,
            "dt_s": dt,
            "scenarios": scenarios,
        },
    )


if __name__ == "__main__":
    main(SPEC, run, __file__)
