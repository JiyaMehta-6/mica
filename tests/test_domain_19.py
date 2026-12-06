from __future__ import annotations

import json

import numpy as np
import pytest

from mica.faults import (
    checksum_arrays,
    detection_latency_s,
    flip_float32_bit,
    flip_random_bit_per_sample,
    flip_random_parameter,
    forward_with_activation_fault,
    lognormal_gaps_s,
    model_checksum,
    recovery_sample,
    set_random_pixel_per_sample,
    summarize_recovery_times,
    watchdog_summary,
)
from mica.paths import REPO_ROOT
from mica.reference_models import load_reference_model

DOMAIN = REPO_ROOT / "19-fault-tolerance"


def load_result(slug: str) -> dict:
    path = DOMAIN / "experiments" / slug / "results" / "latest.json"
    assert path.exists(), f"missing committed result: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


def test_lognormal_gaps_and_watchdog() -> None:
    rng_a = np.random.default_rng(4)
    rng_b = np.random.default_rng(4)
    gaps = lognormal_gaps_s(10.0, 0.35, 1000, rng_a)
    assert gaps.shape == (1000,)
    assert np.all(gaps > 0.0)
    assert np.array_equal(gaps, lognormal_gaps_s(10.0, 0.35, 1000, rng_b))

    summary = watchdog_summary(np.array([0.005, 0.02]), 0.01)
    assert summary["gaps"] == 2
    assert summary["misses"] == 1
    assert summary["false_reset_rate"] == pytest.approx(0.5)
    assert summary["false_resets_per_1000"] == pytest.approx(500.0)
    assert summary["longest_gap_s"] == pytest.approx(0.02)

    assert detection_latency_s(0.02, 0.005) == pytest.approx(0.015)
    assert detection_latency_s(0.02, 0.02) == pytest.approx(0.0)

    with pytest.raises(ValueError):
        lognormal_gaps_s(0.0, 0.1, 10, rng_a)
    with pytest.raises(ValueError):
        watchdog_summary(np.array([0.0]), 0.1)
    with pytest.raises(ValueError):
        detection_latency_s(0.1, 0.2)


def test_float_bit_flips() -> None:
    original = np.array([1.0, 2.0], dtype=np.float32)
    flipped = flip_float32_bit(original, 0, 31)
    assert original[0] == np.float32(1.0)
    assert flipped[0] == np.float32(-1.0)
    assert flipped[1] == np.float32(2.0)

    mantissa = flip_float32_bit(original, 0, 0)
    assert mantissa[0] != original[0]

    batch = np.ones((5, 1, 2, 2), dtype=np.float32)
    rng_a = np.random.default_rng(9)
    rng_b = np.random.default_rng(9)
    faulty, flips = flip_random_bit_per_sample(batch, rng_a)
    again, again_flips = flip_random_bit_per_sample(batch, rng_b)
    assert faulty.shape == batch.shape
    assert np.array_equal(faulty, again)
    assert flips == again_flips
    assert len(flips) == 5
    # Exactly one element differs per sample.
    assert np.all(np.sum(faulty != batch, axis=(1, 2, 3)) == 1)

    stuck, assignments = set_random_pixel_per_sample(batch, rng_a, 0.0)
    assert len(assignments) == 5
    assert np.all(np.sum(stuck == 0.0, axis=(1, 2, 3)) == 1)  # three ones remain

    with pytest.raises(ValueError):
        flip_float32_bit(original, 9, 0)
    with pytest.raises(ValueError):
        flip_float32_bit(original, 0, 32)


def test_checksum_and_parameter_fault() -> None:
    model, _ = load_reference_model()
    baseline = model_checksum(model)
    assert baseline == model_checksum(model)
    assert checksum_arrays([np.array([1.0], dtype=np.float32)]) != checksum_arrays(
        [np.array([1.0], dtype=np.float32), np.array([0.0], dtype=np.float32)]
    )

    faulty, info = flip_random_parameter(model, np.random.default_rng(3))
    assert model_checksum(model) == baseline
    assert model_checksum(faulty) != baseline
    assert info["parameter"] in ("weight", "bias")

    with pytest.raises(ValueError):
        flip_float32_bit(np.array([1.0], dtype=np.float32), -1, 0)


def test_activation_fault_and_recovery_summary() -> None:
    model, _ = load_reference_model()
    images = np.ones((4, 1, 8, 8), dtype=np.float32)
    logits, info = forward_with_activation_fault(
        model, images, np.random.default_rng(2)
    )
    assert logits.shape == (4, 3)
    assert 0 <= info["layer_index"] < len(model.layers)
    assert info["flips"] == 4

    summary = summarize_recovery_times(
        np.array([0.01, 0.02, 0.055, 0.1]), inference_period_s=0.02
    )
    assert summary["samples"] == 4
    assert summary["p50_s"] == pytest.approx(0.0375)
    assert summary["max_s"] == pytest.approx(0.1)
    assert summary["lost_slots_mean"] == pytest.approx((0 + 1 + 2 + 5) / 4)

    with pytest.raises(ValueError):
        summarize_recovery_times(np.array([0.01]), inference_period_s=0.0)


def test_recovery_sample_strategies() -> None:
    stages = {
        "boot_rom_ms": 4.0,
        "bootloader_ms": 12.0,
        "firmware_init_ms": 22.0,
        "flash_read_mbps": 20.0,
        "checksum_mbps": 80.0,
        "warmup_ms": 8.0,
        "task_restart_ms": 2.0,
        "buffer_init_ms": 3.0,
        "cached_warmup_ms": 7.0,
        "standby_switch_ms": 1.5,
    }
    small = recovery_sample("cold", model_size_mb=0.1, **stages)
    large = recovery_sample("cold", model_size_mb=16.0, **stages)
    no_verify = recovery_sample(
        "cold", model_size_mb=16.0, verify_model=False, **stages
    )
    assert small == pytest.approx(52.25 / 1000.0, rel=1e-6)
    assert large == pytest.approx(1046.0 / 1000.0, rel=1e-6)
    assert large - no_verify == pytest.approx(200.0 / 1000.0, rel=1e-6)
    assert recovery_sample("cached", model_size_mb=16.0, **stages) == pytest.approx(
        12.0 / 1000.0, rel=1e-6
    )
    assert recovery_sample("standby", model_size_mb=16.0, **stages) == pytest.approx(
        8.5 / 1000.0, rel=1e-6
    )

    with pytest.raises(ValueError):
        recovery_sample("unknown", model_size_mb=1.0, **stages)


def test_watchdog_model_result() -> None:
    result = load_result("watchdog-model")
    metrics = result["metrics"]
    assert result["environment"]["kind"] == "simulated-hardware"
    assert metrics["gaps"]["value"] == 50000
    assert metrics["timeout_settings"]["value"] == 11
    assert metrics["timeout_for_1_per_1000"]["value"] == pytest.approx(30.0)
    assert metrics["timeout_for_1_per_10000"]["value"] == pytest.approx(40.0)
    assert metrics["false_resets_at_10ms"]["value"] == pytest.approx(500.1)
    assert metrics["false_resets_at_20ms"]["value"] < 25.0
    assert metrics["detection_latency_at_10ms_ms"]["value"] == pytest.approx(
        4.985420663112679
    )
    assert metrics["detection_latency_at_1_per_1000_ms"]["value"] == pytest.approx(
        14.757825389245603
    )

    rows = result["measurements"]
    assert [row["timeout_ms"] for row in rows] == [
        6.0,
        8.0,
        10.0,
        12.0,
        14.0,
        16.0,
        20.0,
        25.0,
        30.0,
        40.0,
        50.0,
    ]
    assert rows[-1]["misses"] == 0
    assert rows[0]["misses"] > rows[1]["misses"]


def test_fault_injection_result() -> None:
    result = load_result("fault-injection")
    metrics = result["metrics"]
    assert metrics["samples"]["value"] == 180
    assert metrics["trials"]["value"] == 80
    assert metrics["clean_accuracy"]["value"] == pytest.approx(1.0)
    assert metrics["input_nan_detected_rate"]["value"] == pytest.approx(1.0)
    assert metrics["input_nan_silent_rate"]["value"] == pytest.approx(0.0)
    assert metrics["input_stuck_detected_rate"]["value"] == pytest.approx(0.0)
    assert metrics["input_stuck_silent_rate"]["value"] < 1e-3
    assert metrics["activation_bit_flip_detected_rate"]["value"] < 0.5
    assert metrics["activation_bit_flip_silent_rate"]["value"] > 0.005
    assert metrics["parameter_bit_flip_unchecked_silent_rate"]["value"] > 0.01
    assert metrics["parameter_bit_flip_checked_silent_rate"]["value"] == pytest.approx(
        0.0
    )
    assert metrics["parameter_bit_flip_checked_detected_rate"]["value"] == pytest.approx(
        1.0
    )
    assert metrics["checksum_silent_reduction"]["value"] > 0.01

    rows = {row["fault_type"]: row for row in result["measurements"]}
    assert rows["parameter_bit_flip_unchecked"][
        "prediction_changed_rate"
    ] == pytest.approx(
        rows["parameter_bit_flip_checked"]["prediction_changed_rate"]
    )


def test_recovery_time_result() -> None:
    result = load_result("recovery-time")
    metrics = result["metrics"]
    assert result["environment"]["kind"] == "simulated-hardware"
    assert metrics["trials"]["value"] == 400
    assert metrics["cold_0p1mb_p50_ms"]["value"] == pytest.approx(52.264955236191895)
    assert metrics["cold_16mb_p50_ms"]["value"] == pytest.approx(1036.790252769456)
    assert metrics["cold_16mb_p99_ms"]["value"] > metrics["cold_16mb_p50_ms"]["value"]
    assert metrics["cached_p50_ms"]["value"] == pytest.approx(12.069022208761757)
    assert metrics["standby_p50_ms"]["value"] == pytest.approx(8.575096303326198)
    assert metrics["cold_speedup_over_cached_16mb"]["value"] > 50.0
    assert metrics["cold_verify_overhead_16mb_ms"]["value"] == pytest.approx(
        192.6, abs=3.0
    )
    assert metrics["lost_slots_cold_16mb_mean"]["value"] > 50.0
    assert metrics["lost_slots_cached_mean"]["value"] == pytest.approx(0.0)

    rows = [
        row for row in result["measurements"] if row["model_size_mb"] == 16.0
    ]
    by_strategy = {row["strategy"]: row for row in rows}
    assert by_strategy["cold"]["p99_ms"] > by_strategy["cold"]["p50_ms"]
    assert by_strategy["cached"]["p50_ms"] == pytest.approx(12.069, abs=0.01)
    assert by_strategy["standby"]["p50_ms"] == pytest.approx(8.575, abs=0.01)
    assert by_strategy["cold_no_verify"]["p50_ms"] < by_strategy["cold"]["p50_ms"]
