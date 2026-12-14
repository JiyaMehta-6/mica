from __future__ import annotations

import json

from mica.paths import REPO_ROOT

DOMAIN = REPO_ROOT / "06-memory-management"


def load_result(slug: str) -> dict:
    path = DOMAIN / "experiments" / slug / "results" / "latest.json"
    assert path.exists(), f"missing committed result: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


def test_peak_activation_separates_weight_and_activation_budgets() -> None:
    result = load_result("peak-activation")
    assert result["environment"]["kind"] == "desktop"
    metrics = result["metrics"]
    assert metrics["cnn_fp32_peak_activation_bytes"]["value"] == 2304
    assert metrics["cnn_fp32_naive_activation_sum_bytes"]["value"] > metrics[
        "cnn_fp32_peak_activation_bytes"
    ]["value"]
    # The depthwise model trades weights for a larger activation peak.
    assert metrics["depthwise-cnn_fp32_peak_activation_bytes"]["value"] > metrics[
        "cnn_fp32_peak_activation_bytes"
    ]["value"]
    assert metrics["depthwise-cnn_int8_parameter_bytes"]["value"] < metrics[
        "cnn_int8_parameter_bytes"
    ]["value"]
    assert metrics["cnn_int8_total_bytes"]["value"] < 2048
    assert metrics["mlp_int8_total_bytes"]["value"] > 2048
    assert metrics["cnn_int8_fits_combined_2048B"]["value"] == 1
    assert metrics["mlp_int8_fits_combined_2048B"]["value"] == 0
    assert any("estimate" in note.lower() for note in result["notes"])


def test_fragmentation_can_fail_despite_peak_headroom() -> None:
    result = load_result("fragmentation")
    metrics = result["metrics"]
    assert result["environment"]["kind"] == "desktop"
    assert metrics["trace_peak_live_bytes"]["value"] == 1816
    assert metrics["first_fit_min_capacity_zero_failures"]["value"] > metrics[
        "trace_peak_live_bytes"
    ]["value"]
    assert metrics["best_fit_min_capacity_zero_failures"]["value"] > metrics[
        "trace_peak_live_bytes"
    ]["value"]
    assert metrics["adversarial_first_fit_failures"]["value"] == 1
    assert metrics["adversarial_best_fit_failures"]["value"] == 0
    assert metrics["fragmentation_at_125pct_best_fit"]["value"] <= metrics[
        "fragmentation_at_125pct_first_fit"
    ]["value"]
    rows = {row["capacity_multiplier"]: row for row in result["measurements"] if row["trace"] == "random"}
    assert rows[1.0]["failures"] == 1
    assert rows[1.25]["failures"] == 0


def test_memory_results_are_documented_as_simulations() -> None:
    result = load_result("fragmentation")
    joined = " ".join(result["notes"]).lower()
    assert "simulation" in joined
    assert "not a general ranking" in joined or "not a general" in joined


def test_oom_handling_separates_init_and_inference_thresholds() -> None:
    result = load_result("oom-handling")
    assert result["environment"]["kind"] == "desktop"
    metrics = result["metrics"]
    # Init fails at a smaller arena than inference: two distinct thresholds.
    assert metrics["init_failure_threshold_bytes"]["value"] < metrics[
        "inference_failure_threshold_bytes"
    ]["value"]
    # The smaller fallback needs less room at both stages.
    assert metrics["fallback_init_threshold_bytes"]["value"] < metrics[
        "init_failure_threshold_bytes"
    ]["value"]
    assert metrics["fallback_inference_threshold_bytes"]["value"] < metrics[
        "inference_failure_threshold_bytes"
    ]["value"]
    # The committed sweep brackets every primary threshold.
    rows = {
        row["capacity_bytes"]: row
        for row in result["measurements"]
        if row["kind"] == "capacity-sweep"
    }
    assert rows[5464]["primary_init_ok"] == 0
    assert rows[5480]["primary_init_ok"] == 1
    assert rows[5480]["primary_inference_ok"] == 0
    assert rows[7768]["primary_init_ok"] == 1
    assert rows[7768]["primary_inference_ok"] == 0
    assert rows[7784]["primary_inference_ok"] == 1
    # Where only the fallback fits, the runtime boots the fallback and says so.
    assert rows[4096]["init_stage"] == "fallback"
    assert rows[4096]["first_source"] == "fallback"
    assert rows[2048]["init_stage"] == "safe"


def test_oom_handling_safe_state_emits_no_invalid_outputs() -> None:
    result = load_result("oom-handling")
    metrics = result["metrics"]
    assert result["environment"]["kind"] == "desktop"
    # The invariant under a deliberate overrun: nothing invalid is emitted,
    # nothing leaks, and the fallback engages after the configured failures.
    assert metrics["invalid_outputs_emitted"]["value"] == 0
    assert metrics["safe_arena_leak_bytes"]["value"] == 0
    assert metrics["failed_inferences_before_fallback"]["value"] == 2
    assert metrics["fallback_switch_extra_bytes"]["value"] > 0
    # The naive baseline that skips rollback proves the counterfactual.
    assert metrics["naive_invalid_outputs_emitted"]["value"] > 0
    assert metrics["naive_arena_leak_bytes"]["value"] > 0
    # Recovery happened inside the restored phase (8 inferences).
    assert 0 <= metrics["time_to_recovery_inferences"]["value"] < 8
    assert metrics["recovery_probes_failed"]["value"] >= 1
    # The degraded stage is cheaper per inference but agrees only partly.
    assert metrics["fallback_inference_macs"]["value"] < metrics[
        "primary_inference_macs"
    ]["value"]
    assert 0.0 <= metrics["fallback_agreement_with_primary"]["value"] <= 1.0
    events = [
        row
        for row in result["measurements"]
        if row["kind"] == "workload" and row["runtime"] == "safe"
    ]
    assert len(events) == 20
    assert events[5]["status"] == "fallback-engaged"
    assert events[14]["status"] == "recovered"
    assert all(row["invalid"] == 0 for row in events)
    joined = " ".join(result["notes"]).lower()
    assert "simulation" in joined
    assert "phase 3" in joined
