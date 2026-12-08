"""Energy per inference from a transparent state model.

The cycle is a single inference per second: deep sleep, a sensor acquisition,
the inference itself and a radio transmission. Every current, voltage and
duration is a listed constant from ``config.json``; nothing is measured here.

The experiment reports the energy share of each state, the average current, the
battery life implied by a 200 mAh cell, and the sensitivity of those numbers to
a uniform scaling of the compute current and duration. It is a model, not a
board measurement.
"""

from __future__ import annotations

from mica.experiment import ExperimentSpec, RunOutput, main
from mica.plotting import plot_bars, plot_series
from mica.power import PowerState, battery_life_hours, energy_mj

SPEC = ExperimentSpec(
    domain="13-power-profiling",
    slug="energy-model",
    title="Energy per inference from a documented state model",
    description=(
        "Sum sleep, sensor, compute and radio energy over one inference cycle; "
        "report state shares, battery life and current/duration sensitivity."
    ),
    kind="simulated-hardware",
    default_seed=2026,
)


def _mean_current_ma(total_energy_mj: float, voltage_v: float, cycle_ms: float) -> float:
    """Mean current over a cycle from total energy and cycle time.

    ``I_mA = E_mJ * 1000 / (V * t_ms)`` because 1 mJ = 1 V * 1 mA * 1 s.
    """
    return float(total_energy_mj * 1000.0 / (voltage_v * cycle_ms))


def run(context):
    config = context.config
    voltage = float(config.get("voltage_v", 3.3))
    cycle_ms = float(config.get("cycle_ms", 1000.0))
    capacity_mah = float(config.get("battery_capacity_mah", 200.0))
    derating = float(config.get("battery_derating", 0.85))
    current_scales = [float(v) for v in config.get("current_scale_sweep", [1.0])]
    duration_scales = [float(v) for v in config.get("duration_scale_sweep", [1.0])]

    states = {
        name: PowerState(
            name=name,
            current_ma=float(values["current_ma"]),
            voltage_v=voltage,
        )
        for name, values in config["states"].items()
    }
    durations_ms = {
        name: float(values["duration_ms"])
        for name, values in config["states"].items()
    }
    if abs(sum(durations_ms.values()) - cycle_ms) > 1e-9:
        raise ValueError(
            "state durations must sum to cycle_ms; "
            f"got {sum(durations_ms.values())} vs {cycle_ms}"
        )

    def cycle_budget(
        compute_current_scale: float = 1.0,
        compute_duration_scale: float = 1.0,
        *,
        include_radio: bool = True,
    ) -> dict:
        energies: dict[str, float] = {}
        for name, state in states.items():
            current = state.current_ma
            duration = durations_ms[name]
            if name == "compute":
                current *= compute_current_scale
                duration *= compute_duration_scale
            if name == "radio" and not include_radio:
                continue
            energies[name] = energy_mj(voltage, current, duration)
        total = float(sum(energies.values()))
        mean_current = _mean_current_ma(total, voltage, cycle_ms)
        life = battery_life_hours(capacity_mah, mean_current, derating=derating)
        return {
            "energies_mj": energies,
            "total_mj": total,
            "mean_current_ma": mean_current,
            "battery_life_hours": life,
        }

    base = cycle_budget()
    shares = {
        name: float(value / base["total_mj"])
        for name, value in base["energies_mj"].items()
    }

    sensitivity_rows = []
    for scale in current_scales:
        result = cycle_budget(compute_current_scale=scale)
        sensitivity_rows.append(
            {
                "kind": "current_scale",
                "scale": scale,
                "energy_per_inference_mj": result["total_mj"],
                "average_current_ma": result["mean_current_ma"],
                "battery_life_hours": result["battery_life_hours"],
                "delta_energy_fraction": float(
                    result["total_mj"] / base["total_mj"] - 1.0
                ),
            }
        )
    for scale in duration_scales:
        result = cycle_budget(compute_duration_scale=scale)
        sensitivity_rows.append(
            {
                "kind": "duration_scale",
                "scale": scale,
                "energy_per_inference_mj": result["total_mj"],
                "average_current_ma": result["mean_current_ma"],
                "battery_life_hours": result["battery_life_hours"],
                "delta_energy_fraction": float(
                    result["total_mj"] / base["total_mj"] - 1.0
                ),
            }
        )

    without_radio = cycle_budget(include_radio=False)
    # Removing the radio leaves the supply on; add its 12 ms to deep sleep.
    sleep_state = states["deep_sleep"]
    no_radio_total = (
        without_radio["total_mj"]
        + sleep_state.energy_mj(durations_ms["radio"])
    )
    no_radio_current = _mean_current_ma(no_radio_total, voltage, cycle_ms)
    no_radio_life = battery_life_hours(
        capacity_mah, no_radio_current, derating=derating
    )

    figure_states = plot_bars(
        list(shares),
        [100.0 * shares[name] for name in shares],
        context.figure_path("state-energy-share.png"),
        title="Share of energy per inference cycle",
        ylabel="percent of cycle energy",
    )
    figure_sensitivity = plot_series(
        [row["scale"] for row in sensitivity_rows if row["kind"] == "current_scale"],
        {
            "energy per inference": [
                row["energy_per_inference_mj"]
                for row in sensitivity_rows
                if row["kind"] == "current_scale"
            ],
        },
        context.figure_path("compute-current-sensitivity.png"),
        title="Energy per inference versus compute current scale",
        xlabel="multiplier on compute current",
        ylabel="energy per inference (mJ)",
    )
    figure_life = plot_series(
        [row["scale"] for row in sensitivity_rows if row["kind"] == "duration_scale"],
        {
            "battery life": [
                row["battery_life_hours"]
                for row in sensitivity_rows
                if row["kind"] == "duration_scale"
            ],
        },
        context.figure_path("duration-sensitivity.png"),
        title="Battery life versus compute duration scale",
        xlabel="multiplier on compute duration",
        ylabel="battery life (h)",
    )

    metrics = {
        "cycle_ms": {"value": cycle_ms, "unit": "ms", "direction": "neutral"},
        "voltage_v": {"value": voltage, "unit": "V", "direction": "neutral"},
        "energy_per_inference_mj": {
            "value": base["total_mj"],
            "unit": "mJ",
            "direction": "lower",
        },
        "average_current_ma": {
            "value": base["mean_current_ma"],
            "unit": "mA",
            "direction": "lower",
        },
        "compute_share": {
            "value": shares["compute"],
            "unit": "fraction",
            "direction": "lower",
        },
        "sensor_share": {
            "value": shares["sensor"],
            "unit": "fraction",
            "direction": "lower",
        },
        "radio_share": {
            "value": shares["radio"],
            "unit": "fraction",
            "direction": "lower",
        },
        "sleep_share": {
            "value": shares["deep_sleep"],
            "unit": "fraction",
            "direction": "lower",
        },
        "battery_capacity_mah": {
            "value": capacity_mah,
            "unit": "mAh",
            "direction": "neutral",
        },
        "battery_life_hours": {
            "value": base["battery_life_hours"],
            "unit": "h",
            "direction": "higher",
        },
        "battery_life_without_radio_hours": {
            "value": no_radio_life,
            "unit": "h",
            "direction": "higher",
        },
        "compute_current_plus_50pct_delta": {
            "value": float(
                cycle_budget(compute_current_scale=1.5)["total_mj"]
                / base["total_mj"]
                - 1.0
            ),
            "unit": "fraction",
            "direction": "lower",
        },
        "compute_duration_plus_50pct_delta": {
            "value": float(
                cycle_budget(compute_duration_scale=1.5)["total_mj"]
                / base["total_mj"]
                - 1.0
            ),
            "unit": "fraction",
            "direction": "lower",
        },
        "settings": {
            "value": len(sensitivity_rows),
            "unit": "settings",
            "direction": "neutral",
        },
    }

    notes = [
        "All currents, durations and the 3.3 V rail are assumed constants from config.json; no board was measured.",
        "The cycle is 1 s long and contains exactly one 5 ms sensor acquisition, one 1.2 ms compute burst and one 12 ms radio transmission.",
        "Deep sleep is the residual 981.8 ms; durations must sum to the 1000 ms cycle.",
        "Battery life uses a 200 mAh cell with a 0.85 derating for temperature, age and converter losses; no cutoff or self-discharge is modelled.",
        "The radio dominates this cycle; removing it raises battery life by the reported factor, but a real deployment may not be able to.",
        "Sensitivity scales the compute current or duration alone while holding everything else fixed; the response is exactly proportional.",
        "Power is assumed constant within each state. Real MCU current varies with instruction mix and radio power ramps.",
        "This is a model for reasoning about budgets, not a measurement of energy or battery life.",
    ]

    return RunOutput(
        metrics=metrics,
        measurements=sensitivity_rows,
        artifacts=[figure_states, figure_sensitivity, figure_life],
        notes=notes,
        config={
            "state_durations_ms": durations_ms,
            "state_currents_ma": {
                name: state.current_ma for name, state in states.items()
            },
            "battery_derating": derating,
        },
    )


if __name__ == "__main__":
    main(SPEC, run, __file__)
