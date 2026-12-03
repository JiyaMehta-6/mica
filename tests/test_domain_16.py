from __future__ import annotations

import json

import pytest

from mica.memory import ArenaAllocator
from mica.paths import REPO_ROOT
from mica.testing import load_golden

DOMAIN = REPO_ROOT / "16-functional-testing"


def load_result(slug: str) -> dict:
    path = DOMAIN / "experiments" / slug / "results" / "latest.json"
    assert path.exists(), f"missing committed result: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


def test_golden_file_is_complete_and_reproducible() -> None:
    result = load_result("golden-known-answer")
    assert result["environment"]["kind"] == "desktop"
    metrics = result["metrics"]
    assert metrics["golden_samples"]["value"] == 24
    assert metrics["exact_logit_matches"]["value"] == 1
    assert metrics["max_recompute_abs_diff"]["value"] == 0.0
    assert metrics["digest_match"]["value"] == 1
    assert metrics["tolerance_pass"]["value"] == 1
    assert metrics["tamper_detected"]["value"] == 1

    golden_path = (
        DOMAIN
        / "experiments"
        / "golden-known-answer"
        / "results"
        / "golden"
        / "golden-image-tiny-cnn.npz"
    )
    arrays, metadata = load_golden(golden_path)
    assert set(arrays) == {"inputs", "logits", "predictions", "labels"}
    assert arrays["inputs"].shape == (24, 1, 8, 8)
    assert arrays["logits"].shape == (24, 3)
    assert metadata["seed"] == 2026
    assert metadata["model"] == "image-tiny-cnn"
    assert len(metadata["model_sha256"]) == 64


def test_digest_and_tolerance_detect_different_drift() -> None:
    result = load_result("golden-known-answer")
    rows = {row["delta"]: row for row in result["measurements"]}
    assert rows[0.0]["tolerance_pass"] is True
    assert rows[0.0]["digest_pass"] is True
    # 1e-7 is below the numerical tolerance but changes the stored bytes.
    assert rows[1e-7]["tolerance_pass"] is True
    assert rows[1e-7]["digest_pass"] is False
    # At 1e-6 the tolerance also fails.
    assert rows[1e-6]["tolerance_pass"] is False
    assert result["metrics"]["smallest_detected_weight_delta"]["value"] == 1e-6
    # No perturbation changed a prediction; accuracy would have been blind.
    assert all(row["changed_predictions"] == 0 for row in result["measurements"])


def test_boundary_suite_covers_all_categories_and_finds_no_failures() -> None:
    result = load_result("boundary-tests")
    metrics = result["metrics"]
    assert metrics["total_cases"]["value"] == 34
    assert metrics["passed_cases"]["value"] == 34
    assert metrics["failed_cases"]["value"] == 0
    assert metrics["pass_rate"]["value"] == 1.0
    assert metrics["categories"]["value"] == 4
    for category in ("quantization", "arena", "datasets", "model-golden"):
        assert metrics[f"{category}_failed"]["value"] == 0

    rows = {row["case"]: row for row in result["measurements"]}
    assert rows["negative_size"]["passed"] is True
    assert rows["zero_size_allowed_live_bytes"]["observed"] == "0"
    assert rows["large_input_finite_probabilities"]["passed"] is True

    with pytest.raises(ValueError):
        ArenaAllocator().allocate("negative", -1)


def test_regression_runner_reports_each_gate() -> None:
    result = load_result("regression-runner")
    metrics = result["metrics"]
    assert metrics["candidates_evaluated"]["value"] == 7
    assert metrics["candidates_passed"]["value"] == 1
    assert metrics["candidates_failed"]["value"] == 6
    assert 0.9 < metrics["baseline_accuracy"]["value"] < 1.0

    rows = {row["candidate"]: row for row in result["measurements"]}
    assert rows["baseline"]["passed"] is True
    assert rows["weights-round-3dp"]["passed"] is False
    assert rows["weights-round-3dp"]["accuracy_drop"] == 0.0
    assert rows["weights-round-3dp"]["max_abs_logit_diff"] < 0.05
    assert "checksum" in rows["weights-round-3dp"]["failure_reasons"]
    assert rows["input-4bit"]["model_checksum_match"] is True
    assert rows["input-4bit"]["passed"] is False
    assert rows["zero-conv2"]["accuracy_drop"] > 0.6
    assert "accuracy" in rows["zero-conv2"]["failure_reasons"]

    artifacts = DOMAIN / "experiments" / "regression-runner" / "results" / "artifacts"
    report = (artifacts / "regression-report.md").read_text(encoding="utf-8")
    assert "1 passed, 6 failed" in report
    assert "zero-conv2" in report
    assert (artifacts / "regression-report.csv").exists()
