from __future__ import annotations

import json
from contextlib import contextmanager

import pytest

from mica.memory import ArenaAllocator
from mica.mutation import Mutation, TestCase, evaluate, run_suite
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


def test_mutation_harness_kills_a_deliberate_change() -> None:
    state = {"value": 1}

    def check_value() -> None:
        assert state["value"] == 1, state["value"]

    @contextmanager
    def corrupt_value():
        state["value"] = 2
        try:
            yield
        finally:
            state["value"] = 1

    tests = [TestCase("value", "state stays at one", check_value)]
    baseline = run_suite(tests)
    assert baseline[0]["passed"] == 1

    report = evaluate(
        tests,
        [Mutation("corrupt", "set state to two", corrupt_value)],
    )
    assert report["total_mutants"] == 1
    assert report["killed_mutants"] == 1
    assert report["mutation_score"] == 1.0
    assert report["rows"][0]["killed_by"] == "value"
    assert state["value"] == 1

    @contextmanager
    def broken_baseline():
        state["value"] = 2
        try:
            yield
        finally:
            state["value"] = 1

    def broken_check() -> None:
        raise AssertionError("always fails")

    with pytest.raises(RuntimeError, match="baseline test suite does not pass"):
        evaluate(
            [TestCase("broken", "always fails", broken_check)],
            [Mutation("broken", "baseline fails", broken_baseline)],
        )


def test_mutation_testing_result_and_suite_gap() -> None:
    result = load_result("mutation-testing")
    metrics = result["metrics"]
    assert result["environment"]["kind"] == "desktop"
    assert metrics["invariant_tests"]["value"] == 10
    assert metrics["numeric_tests"]["value"] == 12
    assert metrics["mutants"]["value"] == 13
    assert metrics["invariant_killed"]["value"] == 8
    assert metrics["numeric_killed"]["value"] == 13
    assert metrics["invariant_mutation_score"]["value"] == pytest.approx(
        8 / 13
    )
    assert metrics["numeric_mutation_score"]["value"] == pytest.approx(1.0)
    assert metrics["score_improvement"]["value"] == pytest.approx(5 / 13)
    assert metrics["extra_mutants_killed"]["value"] == 5
    assert metrics["invariant_survivors"]["value"] == 5
    assert metrics["numeric_survivors"]["value"] == 0
    assert metrics["strongest_test_kills"]["value"] == 7

    mutants = {
        (row["suite"], row["mutant"]): row
        for row in result["measurements"]
        if row["record_type"] == "mutant"
    }
    for survivor in (
        "relu_leaky",
        "softmax_hot",
        "conv_width_halved",
        "pool_max",
        "classifier_bias_flip",
    ):
        assert mutants[("invariant", survivor)]["killed"] == 0
        assert mutants[("numeric", survivor)]["killed"] == 1

    tests = {
        row["test"]: row
        for row in result["measurements"]
        if row["record_type"] == "test" and row["suite"] == "numeric"
    }
    assert tests["golden_probabilities"]["mutants_killed"] == 7
    assert tests["golden_logits"]["mutants_killed"] == 5
    assert tests["quantisation_roundtrip"]["mutants_killed"] == 2
    assert tests["output_shape"]["mutants_killed"] == 0
    assert tests["coalescing"]["mutants_killed"] == 0
