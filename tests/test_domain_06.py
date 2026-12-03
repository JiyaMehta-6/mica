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
