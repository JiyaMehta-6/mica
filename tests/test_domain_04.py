from __future__ import annotations

import json

from mica.paths import REPO_ROOT

DOMAIN = REPO_ROOT / "04-model-compression"


def load_result(slug: str) -> dict:
    path = DOMAIN / "experiments" / slug / "results" / "latest.json"
    assert path.exists(), f"missing committed result: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


def test_magnitude_pruning_has_expected_sparsity_and_recovery() -> None:
    result = load_result("magnitude-pruning")
    metrics = result["metrics"]
    assert result["environment"]["kind"] == "desktop"
    assert metrics["baseline_accuracy"]["value"] >= 0.99
    assert metrics["global_90pct_zero_shot_accuracy"]["value"] < 0.99
    assert metrics["global_90pct_fine_tuned_accuracy"]["value"] > 0.95
    assert (
        metrics["global_90pct_fine_tuned_accuracy"]["value"]
        > metrics["global_90pct_zero_shot_accuracy"]["value"]
    )
    assert (
        metrics["global_95pct_fine_tuned_accuracy"]["value"]
        < metrics["global_90pct_fine_tuned_accuracy"]["value"]
    )
    rows = {row["scope"] + str(row["target_sparsity"]): row for row in result["measurements"]}
    assert rows["global0.0"]["sparse_compression_ratio"] < 1.0
    assert rows["global0.9"]["sparse_compression_ratio"] > 1.0


def test_structured_pruning_reduces_shapes_and_keeps_accuracy() -> None:
    result = load_result("structured-pruning")
    metrics = result["metrics"]
    assert metrics["baseline_parameters"]["value"] == 4355
    assert metrics["keep_50pct_parameters"]["value"] == 2179
    assert metrics["keep_100pct_accuracy"]["value"] >= 0.98
    assert metrics["keep_50pct_accuracy"]["value"] >= 0.98
    assert metrics["keep_3pct_accuracy"]["value"] < 0.8
    assert metrics["largest_reduction_within_2pct"]["value"] > 0.8
    rows = {round(row["keep_fraction"], 4): row for row in result["measurements"]}
    assert rows[0.5]["macs"] < rows[1.0]["macs"]
    assert rows[0.5]["parameters"] < rows[1.0]["parameters"]


def test_distillation_trains_smaller_students_from_a_trained_teacher() -> None:
    result = load_result("distillation")
    metrics = result["metrics"]
    assert result["environment"]["kind"] == "desktop"
    # The teacher is trained to convergence before any student is distilled.
    assert metrics["teacher_accuracy"]["value"] >= 0.99
    # Both students are genuinely smaller than the teacher in parameters and MACs.
    assert metrics["hidden8_parameters"]["value"] == 547
    assert metrics["hidden4_parameters"]["value"] == 275
    assert metrics["hidden8_parameters"]["value"] < metrics["teacher_parameters"]["value"]
    assert metrics["hidden4_parameters"]["value"] < metrics["hidden8_parameters"]["value"]
    assert metrics["hidden8_macs"]["value"] < metrics["teacher_macs"]["value"]
    assert metrics["hidden4_macs"]["value"] < metrics["hidden8_macs"]["value"]
    assert metrics["hidden8_parameter_reduction_vs_teacher"]["value"] > 0.55
    assert metrics["hidden4_parameter_reduction_vs_teacher"]["value"] > 0.75
    assert metrics["hidden8_mac_reduction_vs_teacher"]["value"] > 0.95
    assert metrics["hidden4_mac_reduction_vs_teacher"]["value"] > 0.98
    # No student beats the teacher on this task.
    rows = {(row["hidden_units"], row["variant"]): row for row in result["measurements"]}
    assert all(
        metrics["teacher_accuracy"]["value"] >= row["accuracy"]
        for row in result["measurements"]
    )
    # Measured capacity story: at 8 units every variant ties (distillation is
    # not free accuracy), while at the tighter 4-unit point T=2 beats hard
    # labels by 5 of the 60 test samples.
    assert metrics["hidden8_hard_label_accuracy"]["value"] >= 0.9
    assert metrics["hidden8_best_distilled_delta_vs_hard"]["value"] == 0.0
    assert rows[(8, "distilled-T2")]["accuracy"] == rows[(8, "hard-label")]["accuracy"]
    assert abs(metrics["hidden4_hard_label_accuracy"]["value"] - 0.8) < 1e-9
    assert (
        metrics["hidden4_distilled_t2_accuracy"]["value"]
        > metrics["hidden4_hard_label_accuracy"]["value"]
    )
    assert metrics["hidden4_best_distilled_delta_vs_hard"]["value"] > 0.08
    assert rows[(4, "distilled-T4")]["accuracy"] > rows[(4, "distilled-T1")]["accuracy"]
    # Higher temperature changes the training loss but not the reported ties.
    assert rows[(8, "distilled-T4")]["final_train_loss"] > rows[(8, "hard-label")]["final_train_loss"]
    assert any("gradient wrt z" in note for note in result["notes"])


def test_weight_sharing_reports_storage_and_low_rank_tradeoff() -> None:
    result = load_result("weight-sharing")
    metrics = result["metrics"]
    assert metrics["per_layer_16_clusters_accuracy"]["value"] >= 0.99
    assert metrics["per_layer_16_clusters_stored_bytes"]["value"] < 4 * 1272
    assert metrics["low_rank_max_break_even_rank"]["value"] == 12
    assert metrics["low_rank_rank16_relative_rmse"]["value"] < 1e-6
    # Two-cluster accuracy is a documented non-monotonic result, not a claim
    # that smaller codebooks are generally better.
    assert metrics["per_layer_2_clusters_accuracy"]["value"] >= 0.9
    assert metrics["per_layer_4_clusters_accuracy"]["value"] < 0.9
    assert any("not be monotonic" in note.lower() for note in result["notes"])
