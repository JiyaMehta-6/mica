from __future__ import annotations

import json

import numpy as np
import pytest

from mica.paths import REPO_ROOT
from mica.power import (
    PowerState,
    adc_current_resolution,
    apply_derating,
    average_current_ma,
    battery_life_hours,
    current_from_shunt_voltage,
    current_measurement_uncertainty,
    duty_cycle_current,
    energy_mj,
    power_mw,
    total_energy_mj,
)

DOMAIN = REPO_ROOT / "13-power-profiling"


def load_result(slug: str) -> dict:
    path = DOMAIN / "experiments" / slug / "results" / "latest.json"
    assert path.exists(), f"missing committed result: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


def test_power_and_energy_units() -> None:
    assert power_mw(3.3, 10.0) == pytest.approx(33.0)
    assert energy_mj(3.3, 10.0, 1000.0) == pytest.approx(33.0)
    state = PowerState("compute", 8.5, 3.3)
    assert state.power_mw == pytest.approx(28.05)
    assert state.energy_mj(1.2) == pytest.approx(3.3 * 8.5 * 1.2 / 1000.0)
    assert total_energy_mj([(state, 1.2), (state, 0.8)]) == pytest.approx(
        state.energy_mj(2.0)
    )

    with pytest.raises(ValueError):
        power_mw(0.0, 1.0)
    with pytest.raises(ValueError):
        energy_mj(3.3, 1.0, -1.0)
    with pytest.raises(ValueError):
        PowerState("", 1.0, 3.3)
    with pytest.raises(ValueError):
        PowerState("x", 1.0, 0.0)


def test_average_current_and_battery_life() -> None:
    active = PowerState("active", 10.0, 3.3)
    sleep = PowerState("sleep", 0.0, 3.3)
    assert average_current_ma([(active, 500.0), (sleep, 500.0)]) == pytest.approx(
        5.0
    )
    assert average_current_ma(
        [(active, 250.0)], cycle_duration_ms=1000.0
    ) == pytest.approx(2.5)
    assert battery_life_hours(200.0, 10.0, derating=0.5) == pytest.approx(10.0)
    assert battery_life_hours(
        200.0, 10.0, derating=1.0, cutoff_fraction=0.5
    ) == pytest.approx(10.0)

    with pytest.raises(ValueError):
        average_current_ma([])
    with pytest.raises(ValueError):
        average_current_ma([(active, 500.0)], cycle_duration_ms=100.0)
    with pytest.raises(ValueError):
        battery_life_hours(200.0, 0.0)
    with pytest.raises(ValueError):
        battery_life_hours(200.0, 1.0, derating=1.5)


def test_duty_cycle_and_derating() -> None:
    assert duty_cycle_current(
        10.0, 0.1, active_ms=10.0, period_ms=100.0
    ) == pytest.approx(1.09)
    assert duty_cycle_current(
        10.0, 0.1, active_ms=0.0, period_ms=100.0
    ) == pytest.approx(0.1)
    assert duty_cycle_current(
        10.0, 0.1, active_ms=100.0, period_ms=100.0
    ) == pytest.approx(10.0)
    assert apply_derating(200.0, temperature_factor=0.9, age_factor=0.8) == pytest.approx(
        144.0
    )

    with pytest.raises(ValueError):
        duty_cycle_current(10.0, 0.1, active_ms=101.0, period_ms=100.0)
    with pytest.raises(ValueError):
        apply_derating(200.0, temperature_factor=0.0)


def test_shunt_and_adc_current_conversion() -> None:
    current = current_from_shunt_voltage(0.1, resistance_ohm=0.1, gain=1.0)
    assert current == pytest.approx(1.0)
    current = current_from_shunt_voltage(0.1, resistance_ohm=0.1, gain=10.0)
    assert current == pytest.approx(0.1)

    step = adc_current_resolution(
        resistance_ohm=0.1, gain=100.0, adc_bits=12, reference_v=3.3
    )
    assert step == pytest.approx((3.3 / 4096.0) / 100.0 / 0.1)

    with pytest.raises(ValueError):
        current_from_shunt_voltage(0.1, resistance_ohm=0.0)
    with pytest.raises(ValueError):
        adc_current_resolution(
            resistance_ohm=0.1, gain=100.0, adc_bits=0, reference_v=3.3
        )


def test_measurement_uncertainty_budget() -> None:
    result = current_measurement_uncertainty(
        resistance_ohm=0.1,
        gain=100.0,
        gain_error_fraction=0.01,
        offset_v=0.0005,
        adc_bits=12,
        reference_v=3.3,
        noise_v_rms=0.0002,
        samples=1,
        true_current_a=0.01,
    )
    assert result["combined_a"] > 0.0
    assert 0.0 < result["relative"] < 1.0
    assert result["quantization_a"] == pytest.approx(
        result["adc_step_a"] / np.sqrt(12.0)
    )
    quad = np.sqrt(
        result["quantization_a"] ** 2
        + result["offset_a"] ** 2
        + result["gain_a"] ** 2
        + result["noise_a"] ** 2
    )
    assert result["combined_a"] == pytest.approx(quad)

    averaged = current_measurement_uncertainty(
        resistance_ohm=0.1,
        gain=100.0,
        gain_error_fraction=0.01,
        offset_v=0.0005,
        adc_bits=12,
        reference_v=3.3,
        noise_v_rms=0.0002,
        samples=64,
        true_current_a=0.01,
    )
    assert averaged["combined_a"] < result["combined_a"]
    assert averaged["gain_a"] == pytest.approx(result["gain_a"])
    assert averaged["offset_a"] == pytest.approx(result["offset_a"])


def test_energy_model_result() -> None:
    result = load_result("energy-model")
    metrics = result["metrics"]
    assert result["environment"]["kind"] == "simulated-hardware"
    assert metrics["energy_per_inference_mj"]["value"] == pytest.approx(0.7775097)
    assert metrics["radio_share"]["value"] > 0.9
    assert metrics["compute_share"]["value"] < 0.05
    assert metrics["sleep_share"]["value"] < 0.03
    assert metrics["battery_life_hours"]["value"] > 700.0
    assert (
        metrics["battery_life_without_radio_hours"]["value"]
        > metrics["battery_life_hours"]["value"]
    )
    assert metrics["compute_current_plus_50pct_delta"]["value"] == pytest.approx(
        metrics["compute_duration_plus_50pct_delta"]["value"]
    )
    shares = (
        metrics["sleep_share"]["value"]
        + metrics["sensor_share"]["value"]
        + metrics["compute_share"]["value"]
        + metrics["radio_share"]["value"]
    )
    assert shares == pytest.approx(1.0)


def test_duty_cycle_result_tradeoff() -> None:
    result = load_result("duty-cycle")
    metrics = result["metrics"]
    assert metrics["periods"]["value"] == 9
    assert metrics["battery_life_1s_hours"]["value"] == pytest.approx(721.5344, rel=1e-4)
    assert metrics["battery_life_60s_hours"]["value"] > 19000.0
    assert metrics["life_gain_1s_to_60s"]["value"] > 25.0
    assert metrics["latency_60s_ms"]["value"] == 60000.0
    assert (
        metrics["always_on_idle_life_hours"]["value"]
        < metrics["battery_life_1s_hours"]["value"]
    )
    rows = [row for row in result["measurements"] if row["kind"] == "duty_cycle"]
    assert len(rows) == 9
    assert rows[0]["period_ms"] == 200.0
    assert rows[-1]["period_ms"] == 300000.0
    assert all(
        rows[i]["battery_life_hours"] < rows[i + 1]["battery_life_hours"]
        for i in range(len(rows) - 1)
    )


def test_sleep_wake_result() -> None:
    result = load_result("sleep-wake")
    metrics = result["metrics"]
    assert metrics["break_even_compute_ms"]["value"] == pytest.approx(
        5.0 * 3.0 / 8.5
    )
    assert metrics["wake_share_at_1ms"]["value"] > 0.5
    assert metrics["wake_share_at_20ms"]["value"] < 0.1
    assert metrics["wake_overhead_at_1ms"]["value"] > 0.8
    assert metrics["wake_overhead_at_20ms"]["value"] < 0.1
    compute_rows = [
        row for row in result["measurements"] if row["kind"] == "compute_sweep"
    ]
    assert len(compute_rows) == 8
    assert all(row["deep_sleep_mj"] > row["ideal_sleep_mj"] for row in compute_rows)
    assert all(row["deep_sleep_mj"] < row["always_idle_mj"] for row in compute_rows)
    wake_rows = [row for row in result["measurements"] if row["kind"] == "wake_sweep"]
    assert [row["wake_ms"] for row in wake_rows] == [1.0, 2.0, 5.0, 10.0]
    assert wake_rows[-1]["wake_overhead_fraction"] > 1.0


def test_measurement_budget_result() -> None:
    result = load_result("measurement-budget")
    metrics = result["metrics"]
    assert metrics["adc_settings"]["value"] == 20
    assert metrics["resistance_settings"]["value"] == 3
    assert metrics["relative_uncertainty_12bit_1sample"]["value"] < 0.01
    assert metrics["relative_uncertainty_12bit_64samples"]["value"] < (
        metrics["relative_uncertainty_12bit_1sample"]["value"]
    )
    assert metrics["averaging_gain_1_to_64"]["value"] < 1.1
    assert metrics["best_adc_bits"]["value"] == 16
    assert metrics["best_samples"]["value"] == 256
    assert metrics["burden_1ohm_mv"]["value"] == pytest.approx(10.0)
    assert metrics["burden_0p01ohm_mv"]["value"] == pytest.approx(0.1)

    rows = [row for row in result["measurements"] if row["kind"] == "resistance_sweep"]
    by_shunt = {row["resistance_ohm"]: row for row in rows}
    assert by_shunt[1.0]["relative"] < by_shunt[0.1]["relative"]
    assert by_shunt[0.01]["relative"] > 0.03
    assert by_shunt[1.0]["burden_v"] == pytest.approx(0.01)
