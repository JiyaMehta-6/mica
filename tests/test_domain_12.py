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


def test_measurement_variance_result() -> None:
    result = load_result("measurement-variance")
    metrics = result["metrics"]
    assert result["environment"]["kind"] == "desktop"
    assert metrics["max_samples"]["value"] == 2000
    assert metrics["sessions"]["value"] == 8
    assert (
        metrics["relative_p99_ci_width_largest_n"]["value"]
        < metrics["relative_p99_ci_width_smallest_n"]["value"]
    )
    assert metrics["p99_ci_width_ratio_largest_to_smallest"]["value"] < 0.5
    # The tail moves more between sessions than the median.
    assert metrics["session_p99_cv"]["value"] > metrics["session_p50_cv"]["value"]
    assert metrics["session_p99_range_ms"]["value"] > metrics["session_p50_range_ms"]["value"]
    # Two near-identical inputs are not resolved as different.
    assert metrics["paired_p50_excludes_zero"]["value"] == 0
    assert metrics["paired_p99_excludes_zero"]["value"] == 0
    assert metrics["mde_p99_from_session_spread_ms"]["value"] > metrics["mde_p50_ms"]["value"]
    assert metrics["required_samples_for_target_effect"]["value"] > 100
    assert metrics["test_samples"]["value"] == 60
    assert metrics["training_seeds"]["value"] == 6
    # Seed spread is no larger than binomial sampling error at this test size.
    assert metrics["seed_accuracy_std"]["value"] <= metrics["binomial_standard_error"]["value"]

    rows = result["measurements"]
    assert len(rows) == 8 + 8 + 2 + 6
    sample_rows = [row for row in rows if row["analysis"] == "bootstrap-vs-samples"]
    assert len(sample_rows) == 8
    assert [row["samples"] for row in sample_rows] == [25, 50, 100, 200, 400, 800, 1600, 2000]
    paired = [row for row in rows if row["analysis"] == "paired-difference"]
    assert {row["statistic"] for row in paired} == {"p50", "p99"}
    assert all(row["excludes_zero"] == 0 for row in paired)
