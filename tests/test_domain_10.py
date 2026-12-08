from __future__ import annotations

import json

import numpy as np
import pytest

from mica.paths import REPO_ROOT
from mica.streaming import (
    CircularBuffer,
    corrupt_stream,
    detection_latency_samples,
    hold_missing,
    sliding_windows,
    synthetic_event_stream,
    tumbling_windows,
    window_rms,
)

DOMAIN = REPO_ROOT / "10-streaming-inference"


def load_result(slug: str) -> dict:
    path = DOMAIN / "experiments" / slug / "results" / "latest.json"
    assert path.exists(), f"missing committed result: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


def test_circular_buffer_overwrite_and_underrun() -> None:
    buffer = CircularBuffer(4)
    assert not buffer.is_full
    for value in [1.0, 2.0]:
        assert buffer.push(value) is False
    assert buffer.latest(8).tolist() == [1.0, 2.0]
    assert buffer.count == 2
    assert not buffer.is_full

    buffer.push_many(np.array([3.0, 4.0, 5.0, 6.0]))
    assert buffer.count == 4
    assert buffer.is_full
    assert buffer.dropped == 2
    assert buffer.to_array().tolist() == [3.0, 4.0, 5.0, 6.0]
    assert buffer.latest(2).tolist() == [5.0, 6.0]
    assert buffer.latest(0).size == 0

    buffer.clear()
    assert buffer.count == 0
    assert buffer.dropped == 0

    with pytest.raises(ValueError):
        CircularBuffer(0)
    with pytest.raises(ValueError):
        buffer.latest(-1)


def test_window_slicing_and_rms() -> None:
    signal = np.arange(10, dtype=np.float64)
    windows, starts = sliding_windows(signal, 4, 2)
    assert starts.tolist() == [0, 2, 4, 6]
    assert windows.shape == (4, 4)
    assert windows[0].tolist() == [0.0, 1.0, 2.0, 3.0]
    assert windows[-1].tolist() == [6.0, 7.0, 8.0, 9.0]

    tumbling, tumbling_starts = tumbling_windows(signal, 4)
    assert tumbling_starts.tolist() == [0, 4]
    assert tumbling.shape == (2, 4)

    short, empty = sliding_windows(np.arange(3), 4, 1)
    assert short.shape == (0, 4)
    assert empty.size == 0

    rms = window_rms(np.array([[3.0, 4.0], [np.nan, np.nan], [np.nan, 2.0]]))
    assert rms[0] == pytest.approx(np.sqrt(12.5))
    assert np.isnan(rms[1])
    assert rms[2] == pytest.approx(2.0)

    with pytest.raises(ValueError):
        sliding_windows(signal, 0, 1)
    with pytest.raises(ValueError):
        sliding_windows(signal, 4, 0)


def test_hold_missing() -> None:
    values = np.array([np.nan, 1.0, np.nan, np.nan, 4.0, np.nan])
    held = hold_missing(values)
    assert held.tolist() == [0.0, 1.0, 1.0, 1.0, 4.0, 4.0]
    # The input is not modified.
    assert np.isnan(values[0])


def test_synthetic_event_stream_truth_and_validation() -> None:
    stream = synthetic_event_stream(
        500, [100, 300], event_length=40, event_amplitude=0.6, noise_std=0.0, seed=1
    )
    assert stream.signal.shape == (500,)
    assert stream.truth.shape == (500,)
    assert stream.truth[100:140].all()
    assert stream.truth[300:340].all()
    assert not stream.truth[140:300].any()
    assert np.max(np.abs(stream.signal)) <= 0.6 + 1e-12
    assert stream.event_starts.tolist() == [100, 300]

    with pytest.raises(ValueError):
        synthetic_event_stream(10, [-1])
    with pytest.raises(ValueError):
        synthetic_event_stream(10, [10])
    with pytest.raises(ValueError):
        synthetic_event_stream(0, [])


def test_corrupt_stream_modes() -> None:
    signal = np.arange(20, dtype=np.float64)
    dropped = corrupt_stream(signal, "drop", 0.25, seed=2)
    assert np.isnan(dropped).any()
    assert np.sum(np.isnan(dropped)) == int(np.sum(
        np.random.default_rng(2).random(20) < 0.25
    ))

    duplicated = corrupt_stream(signal, "duplicate", 0.25, seed=2)
    assert not np.isnan(duplicated).any()
    assert np.array_equal(duplicated, signal) is False

    delayed = corrupt_stream(signal, "delay", 0.0, delay_samples=3)
    assert delayed[:3].tolist() == [0.0, 0.0, 0.0]
    assert delayed[3:].tolist() == signal[:-3].tolist()
    assert np.array_equal(corrupt_stream(signal, "delay", 0.0), signal)

    with pytest.raises(ValueError):
        corrupt_stream(signal, "unknown", 0.1)
    with pytest.raises(ValueError):
        corrupt_stream(signal, "drop", 1.0)
    with pytest.raises(ValueError):
        corrupt_stream(signal, "delay", 0.0, delay_samples=-1)


def test_detection_latency_uses_overlap() -> None:
    signal = np.zeros(20)
    signal[6:10] = 1.0
    windows, starts = sliding_windows(signal, 4, 2)
    # Window [4, 8) overlaps the event and has RMS 0.5 * sqrt(2) > 0.5.
    assert detection_latency_samples(windows, starts, 0.5, 6, 4) == 2
    assert detection_latency_samples(windows, starts, 2.0, 6, 4) is None


def test_circular_buffer_result_matches_reference() -> None:
    result = load_result("circular-buffer")
    metrics = result["metrics"]
    assert metrics["total_mismatches"]["value"] == 0
    assert metrics["capacity"]["value"] == 256
    assert metrics["buffer_bytes"]["value"] == 1024
    assert metrics["underrun_returns_available"]["value"] == 5
    assert metrics["overwrite_head_value"]["value"] == 3.0
    assert metrics["overwrite_tail_value"]["value"] == 10.0
    assert metrics["p50_push_ns"]["value"] > 0
    for row in result["measurements"]:
        assert row["final_count"] == 256
        assert row["overwritten"] == 10000 - 256
        assert row["dropped_counter_matches"] is True


def test_window_strategy_result_shows_tumbling_miss() -> None:
    result = load_result("window-strategies")
    metrics = result["metrics"]
    assert metrics["events"]["value"] == 5
    assert metrics["hop_16_detected"]["value"] == 5
    assert metrics["hop_16_latency_samples"]["value"] < metrics["hop_64_latency_samples"]["value"]
    assert metrics["hop_16_evaluations_per_s"]["value"] == pytest.approx(
        4 * metrics["hop_64_evaluations_per_s"]["value"], rel=1e-2
    )
    assert metrics["tumbling_detected"]["value"] < 5
    assert metrics["false_positives_total"]["value"] == 0
    rows = {row["strategy"]: row for row in result["measurements"]}
    assert rows["sliding_hop_128"]["detected_events"] == rows["tumbling"]["detected_events"]


def test_window_size_result_has_dilution_cliff() -> None:
    result = load_result("window-size-tradeoff")
    rows = {row["window_length"]: row for row in result["measurements"]}
    assert rows[32]["detected_events"] == 5
    assert rows[128]["detected_events"] == 5
    assert rows[256]["detected_events"] == 0
    assert rows[512]["detected_events"] == 0
    assert rows[32]["median_latency_samples"] < rows[128]["median_latency_samples"]
    assert rows[32]["evaluations_per_second"] > rows[512]["evaluations_per_second"]
    assert rows[512]["rms_peak"] < 0.2
    assert result["metrics"]["window_512_latency_samples"]["value"] is None


def test_missing_sample_result_contrasts_fill_policies() -> None:
    result = load_result("missing-samples")
    rows = {
        (row["kind"], row["rate"], row["fill"], row.get("delay_samples")): row
        for row in result["measurements"]
    }
    assert rows[("clean", 0.0, "none", None)]["detected_events"] == 5
    assert rows[("drop", 0.1, "hold", None)]["detected_events"] == 5
    assert rows[("drop", 0.1, "zero", None)]["detected_events"] < 2
    assert rows[("drop", 0.2, "hold", None)]["detected_events"] < 5
    assert rows[("drop", 0.2, "zero", None)]["detected_events"] == 0
    assert rows[("duplicate", 0.1, "none", None)]["detected_events"] < 5
    assert rows[("delay", 0.0, "zero", 50)]["detected_events"] == 5
    assert rows[("delay", 0.0, "zero", 50)]["median_latency_samples"] > 100
    assert rows[("delay", 0.0, "zero", 100)]["false_positive_windows"] > 0
    assert rows[("drop", 0.1, "hold", None)]["rmse_vs_clean"] > 0.0


def test_end_to_end_budget_result() -> None:
    result = load_result("end-to-end-budget")
    metrics = result["metrics"]
    assert result["environment"]["kind"] == "desktop"
    assert metrics["desktop_clean_accuracy"]["value"] > 0.7
    assert metrics["desktop_full_pipeline_p99_ms"]["value"] < 10.0
    assert metrics["desktop_inference_share_of_p50"]["value"] > 0.6
    assert metrics["stream_frames"]["value"] == 1350
    assert metrics["fallback_fraction"]["value"] > 0.2
    assert metrics["estimated_cycles_full"]["value"] > (
        3.5 * metrics["estimated_cycles_single"]["value"]
    )
    assert metrics["estimated_cycles_adaptive"]["value"] < metrics["estimated_cycles_full"]["value"]
    assert metrics["estimated_cycles_rule"]["value"] < 0.01 * metrics["estimated_cycles_single"]["value"]
    assert metrics["estimated_min_period_full_ms"]["value"] > (
        metrics["estimated_min_period_single_ms"]["value"]
    )
    # On the explicit 16 MHz model the full ensemble and the adaptive path miss
    # a 100 ms deadline, while the single-frame path and the heuristic fit.
    assert metrics["simulated_miss_rate_full_100ms"]["value"] == 1.0
    assert metrics["simulated_miss_rate_adaptive_100ms"]["value"] == 1.0
    assert metrics["simulated_miss_rate_single_100ms"]["value"] == 0.0
    assert metrics["simulated_miss_rate_rule_100ms"]["value"] == 0.0
    assert (
        metrics["stream_accuracy_adaptive"]["value"]
        >= metrics["stream_accuracy_full"]["value"] - 0.01
    )
    # The task-specific rule is both cheaper and stronger on this synthetic
    # orientation task; that limitation is documented, not hidden.
    assert metrics["stream_accuracy_rule"]["value"] > metrics["stream_accuracy_full"]["value"]
    assert metrics["estimated_energy_full_mj"]["value"] > metrics["estimated_energy_single_mj"]["value"]
    assert metrics["estimated_energy_single_mj"]["value"] > metrics["estimated_energy_rule_mj"]["value"]
    assert (
        metrics["estimated_battery_life_single_hours"]["value"]
        > metrics["estimated_battery_life_full_hours"]["value"]
    )

    rows = result["measurements"]
    assert len(rows) == 5 + 4 + 4 * 5 + 4
    deadline = [row for row in rows if row["analysis"] == "simulated-deadline"]
    assert len(deadline) == 20
    assert {row["path"] for row in deadline} == {"full", "single", "adaptive", "rule"}
    summaries = [row for row in rows if row["analysis"] == "path-summary"]
    assert len(summaries) == 4
    assert all(row["frames"] == 1350 for row in summaries)
