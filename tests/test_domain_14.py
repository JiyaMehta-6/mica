from __future__ import annotations

import json

import numpy as np
import pytest

from mica.paths import REPO_ROOT
from mica.thermal import (
    ThermalModel,
    dynamic_power_w,
    scale_latency,
    simulate_sustained,
    speedup,
)

DOMAIN = REPO_ROOT / "14-thermal-characterization"


def load_result(slug: str) -> dict:
    path = DOMAIN / "experiments" / slug / "results" / "latest.json"
    assert path.exists(), f"missing committed result: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


def test_thermal_model_parameters_and_exact_step() -> None:
    model = ThermalModel(25.0, 25.0, 8.0)
    assert model.temperature_c == 25.0
    assert model.time_constant_s == pytest.approx(200.0)
    assert model.steady_state_c(4.0) == pytest.approx(125.0)

    model.step(4.0, 100.0)
    expected = 125.0 + (25.0 - 125.0) * np.exp(-100.0 / 200.0)
    assert model.temperature_c == pytest.approx(expected)

    fresh = ThermalModel(25.0, 25.0, 8.0)
    time_to = fresh.time_to_reach_s(4.0, 85.0)
    assert time_to == pytest.approx(183.25814637483103)
    fresh.step(4.0, time_to)
    assert fresh.temperature_c == pytest.approx(85.0, abs=1e-6)

    assert ThermalModel(25.0, 25.0, 8.0).time_to_reach_s(1.0, 85.0) is None
    with pytest.raises(ValueError):
        ThermalModel(25.0, 0.0, 8.0)
    with pytest.raises(ValueError):
        ThermalModel(25.0, 25.0, 0.0)
    with pytest.raises(ValueError):
        fresh.step(1.0, 0.0)


def test_latency_scaling_and_speedup() -> None:
    assert scale_latency(
        1.0, reference_frequency_hz=64.0, frequency_hz=128.0, memory_fraction=0.0
    ) == pytest.approx(0.5)
    assert scale_latency(
        1.0, reference_frequency_hz=64.0, frequency_hz=128.0, memory_fraction=1.0
    ) == pytest.approx(1.0)
    assert scale_latency(
        1.0, reference_frequency_hz=64.0, frequency_hz=128.0, memory_fraction=0.5
    ) == pytest.approx(0.75)
    assert scale_latency(
        1.0, reference_frequency_hz=64.0, frequency_hz=64.0, memory_fraction=0.4
    ) == pytest.approx(1.0)
    assert speedup(
        reference_frequency_hz=64.0, frequency_hz=128.0, memory_fraction=0.5
    ) == pytest.approx(4.0 / 3.0)
    assert speedup(
        reference_frequency_hz=64.0, frequency_hz=128.0, memory_fraction=0.8
    ) == pytest.approx(1.0 / 0.9)

    with pytest.raises(ValueError):
        scale_latency(
            1.0, reference_frequency_hz=64.0, frequency_hz=128.0, memory_fraction=1.1
        )
    with pytest.raises(ValueError):
        scale_latency(
            0.0, reference_frequency_hz=64.0, frequency_hz=128.0, memory_fraction=0.5
        )


def test_dynamic_power() -> None:
    assert dynamic_power_w(
        static_power_w=0.1,
        dynamic_power_w=2.9,
        reference_frequency_hz=100.0,
        frequency_hz=50.0,
    ) == pytest.approx(0.1 + 2.9 * 0.5)
    assert dynamic_power_w(
        static_power_w=0.1,
        dynamic_power_w=2.9,
        reference_frequency_hz=100.0,
        frequency_hz=60.0,
        voltage_ratio=0.9,
    ) == pytest.approx(0.1 + 2.9 * 0.6 * 0.81)

    with pytest.raises(ValueError):
        dynamic_power_w(
            static_power_w=0.1,
            dynamic_power_w=2.9,
            reference_frequency_hz=100.0,
            frequency_hz=60.0,
            voltage_ratio=0.0,
        )


def test_sustained_simulation_hysteresis() -> None:
    model = ThermalModel(25.0, 25.0, 8.0)
    result = simulate_sustained(
        model=model,
        duration_s=600.0,
        dt_s=1.0,
        reference_frequency_hz=100e6,
        base_latency_s=0.010,
        memory_fraction=0.3,
        static_power_w=0.1,
        dynamic_power_reference_w=2.9,
        throttle_temperature_c=85.0,
        recover_temperature_c=80.0,
        throttled_frequency_hz=60e6,
        throttled_voltage_ratio=0.9,
    )
    assert result["temperatures_c"].shape == (600,)
    assert result["first_throttle_s"] == pytest.approx(322.0)
    assert result["throttled_fraction"] > 0.0
    assert result["max_temperature_c"] < 86.0
    assert result["latency_penalty"] == pytest.approx(0.3 + 0.7 / 0.6 - 1.0)

    cool = ThermalModel(25.0, 15.0, 8.0)
    no_throttle = simulate_sustained(
        model=cool,
        duration_s=600.0,
        dt_s=1.0,
        reference_frequency_hz=100e6,
        base_latency_s=0.010,
        memory_fraction=0.3,
        static_power_w=0.1,
        dynamic_power_reference_w=2.9,
        throttle_temperature_c=85.0,
        recover_temperature_c=80.0,
        throttled_frequency_hz=60e6,
        throttled_voltage_ratio=0.9,
    )
    assert no_throttle["first_throttle_s"] is None
    assert no_throttle["throttled_fraction"] == 0.0
    assert no_throttle["mean_latency_s"] == pytest.approx(0.010)
    assert no_throttle["max_temperature_c"] < 71.0


def test_frequency_scaling_result() -> None:
    result = load_result("frequency-scaling")
    metrics = result["metrics"]
    assert result["environment"]["kind"] == "simulated-hardware"
    assert metrics["settings"]["value"] == 35
    assert metrics["speedup_2x_pure_compute"]["value"] == pytest.approx(2.0)
    assert metrics["speedup_2x_40pct_fixed"]["value"] == pytest.approx(
        1.4285714285714286
    )
    assert metrics["speedup_2x_80pct_fixed"]["value"] == pytest.approx(
        1.1111111111111112
    )
    assert metrics["max_speedup_80pct_fixed"]["value"] == pytest.approx(1.25)
    assert metrics["latency_half_clock_pure_compute_ms"]["value"] == pytest.approx(20.0)
    assert metrics["latency_half_clock_80pct_fixed_ms"]["value"] == pytest.approx(12.0)

    rows = result["measurements"]
    assert all(row["speedup"] == pytest.approx(row["frequency_ratio"]) for row in rows if row["memory_fraction"] == 0.0)
    pure = [row for row in rows if row["memory_fraction"] == 0.0]
    assert all(row["asymptotic_speedup"] is None for row in pure)


def test_thermal_model_result() -> None:
    result = load_result("thermal-model")
    metrics = result["metrics"]
    assert metrics["default_time_constant_s"]["value"] == pytest.approx(200.0)
    assert metrics["threshold_power_w"]["value"] == pytest.approx(2.4)
    assert metrics["steady_state_3w_default_c"]["value"] == pytest.approx(100.0)
    assert metrics["steady_state_4w_default_c"]["value"] == pytest.approx(125.0)
    assert metrics["time_to_threshold_3w_s"]["value"] == pytest.approx(321.88758248682007)
    assert metrics["time_to_threshold_4w_s"]["value"] == pytest.approx(183.25814637483103)
    assert metrics["time_to_threshold_r40_s"]["value"] < metrics["time_to_threshold_4w_s"]["value"]
    assert metrics["reaches_threshold_r15"]["value"] == 0
    assert metrics["time_to_threshold_r15_s"]["value"] == -1.0
    assert metrics["time_to_threshold_c4_s"]["value"] == pytest.approx(91.62907318741551)
    assert metrics["time_to_threshold_c16_s"]["value"] == pytest.approx(366.51629274966206)

    rows = result["measurements"]
    resistance = [row for row in rows if row["kind"] == "resistance_sweep"]
    assert [row["resistance_c_per_w"] for row in resistance] == [15.0, 25.0, 40.0]
    assert resistance[0]["time_to_threshold_s"] is None
    assert resistance[0]["steady_state_c"] == pytest.approx(85.0)
    capacitance = [row for row in rows if row["kind"] == "capacitance_sweep"]
    times = [row["time_to_threshold_s"] for row in capacitance]
    assert times[1] == pytest.approx(2.0 * times[0])
    assert times[2] == pytest.approx(4.0 * times[0])


def test_sustained_performance_result() -> None:
    result = load_result("sustained-performance")
    metrics = result["metrics"]
    assert metrics["reference_first_throttle_s"]["value"] == pytest.approx(322.0)
    assert metrics["reference_throttled_fraction"]["value"] == pytest.approx(
        0.3988888888888889
    )
    assert metrics["reference_max_temperature_c"]["value"] < 86.0
    assert metrics["reference_sustained_throughput"]["value"] < 90.0
    assert metrics["reference_throughput_ratio"]["value"] < 0.9
    assert metrics["reference_latency_penalty"]["value"] == pytest.approx(
        0.3 + 0.7 / 0.6 - 1.0
    )
    assert metrics["improved_first_throttle_s"]["value"] == -1.0
    assert metrics["improved_throttled_fraction"]["value"] == 0.0
    assert metrics["improved_max_temperature_c"]["value"] < 71.0
    assert metrics["improved_sustained_throughput"]["value"] == pytest.approx(100.0)
    assert metrics["throughput_gain_improved_vs_reference"]["value"] > 1.1

    rows = {row["scenario"]: row for row in result["measurements"]}
    assert rows["reference cooling"]["first_throttle_s"] == pytest.approx(322.0)
    assert rows["improved cooling"]["first_throttle_s"] is None
    assert rows["improved cooling"]["throttled_fraction"] == 0.0
