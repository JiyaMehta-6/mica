from __future__ import annotations

import json

from mica.paths import REPO_ROOT

DOMAIN = REPO_ROOT / "12-latency-profiling"


def load_result(slug: str) -> dict:
    path = DOMAIN / "experiments" / slug / "results" / "latest.json"
    assert path.exists(), f"missing committed result: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


def test_steady_state_reports_distribution_and_raw_samples() -> None:
    result = load_result("steady-state")
    assert result["environment"]["kind"] == "desktop"
    metrics = result["metrics"]
    assert 0 < metrics["mlp_p50_ms"]["value"] < metrics["cnn_p50_ms"]["value"]
    assert metrics["cnn_p50_ms"]["value"] < metrics["depthwise-cnn_p50_ms"]["value"]
    assert metrics["cnn_p99_ms"]["value"] > metrics["cnn_p50_ms"]["value"]
    assert metrics["cnn_cv"]["value"] > 0
    assert metrics["cnn_throughput"]["value"] > 0
    assert metrics["depthwise-cnn_throughput"]["value"] < metrics["cnn_throughput"]["value"]
    assert metrics["timer_overhead_p50"]["value"] >= 0

    artifact = DOMAIN / "experiments" / "steady-state" / "results" / "artifacts" / "latency-samples.csv"
    assert artifact.exists()
    lines = artifact.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1 + 3 * 400
    assert lines[0] == "model,iteration,latency_ms"


def test_cold_start_penalty_is_consistent_across_trials() -> None:
    result = load_result("cold-vs-warm")
    metrics = result["metrics"]
    assert metrics["trials"]["value"] == 20
    assert metrics["cold_start_median_ms"]["value"] > metrics["warm_p50_median_ms"]["value"]
    assert metrics["cold_over_warm_median"]["value"] > 1.1
    assert metrics["cold_over_warm_max"]["value"] >= metrics["cold_over_warm_median"]["value"]
    assert metrics["warm_p50_trial_spread"]["value"] < metrics["warm_p50_median_ms"]["value"]
    assert len(result["measurements"]) == 20


def test_layer_profile_compares_latency_and_mac_shares() -> None:
    result = load_result("layer-profile")
    metrics = result["metrics"]
    assert metrics["conv2_mac_share"]["value"] > 0.8
    assert metrics["conv_latency_share"]["value"] > 0.8
    # conv2 has far more MACs but is not proportionally slower in this kernel.
    assert metrics["conv2_p50_ms"]["value"] < 3 * metrics["conv1_p50_ms"]["value"]
    assert metrics["sum_over_total_ratio"]["value"] < 1.5
    rows = {row["layer"]: row for row in result["measurements"]}
    assert rows["conv2"]["macs"] > rows["conv1"]["macs"]
    assert abs(sum(row["latency_share"] for row in result["measurements"]) - 1.0) < 1e-9
