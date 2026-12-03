from __future__ import annotations

import json

from mica.paths import REPO_ROOT

DOMAIN = REPO_ROOT / "18-stress-fuzz-endurance"


def load_result(slug: str) -> dict:
    path = DOMAIN / "experiments" / slug / "results" / "latest.json"
    assert path.exists(), f"missing committed result: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


def test_input_fuzzing_finds_float32_overflow_and_rejects_bad_shapes() -> None:
    result = load_result("input-fuzzing")
    assert result["environment"]["kind"] == "desktop"
    metrics = result["metrics"]
    assert metrics["total_cases"]["value"] == 4000
    assert metrics["finite_cases"]["value"] == 3000
    assert metrics["finite_failures"]["value"] == 250
    assert metrics["nonfinite_cases"]["value"] == 500
    assert metrics["nonfinite_exceptions"]["value"] == 0
    assert metrics["malformed_cases"]["value"] == 500
    assert metrics["malformed_silently_accepted"]["value"] == 0
    assert metrics["near_float32_max_failure_rate"]["value"] == 1.0
    assert metrics["empty_batch_failure_rate"]["value"] == 0.0
    assert metrics["failure_rate_ci_lower"]["value"] < metrics["failure_rate"]["value"]
    assert metrics["failure_rate"]["value"] < metrics["failure_rate_ci_upper"]["value"]

    rows = {row["category"]: row for row in result["measurements"]}
    assert rows["nan"]["nonfinite_outputs"] == 250
    assert rows["wrong_rank"]["rejected_validation"] == 250
    assert "non-finite logits" in rows["near_float32_max"]["examples"]


def test_resource_exhaustion_fails_cleanly_and_recovers() -> None:
    result = load_result("resource-exhaustion")
    metrics = result["metrics"]
    assert metrics["arena_scenarios"]["value"] == 10
    assert metrics["arena_memory_errors"]["value"] == 10
    assert metrics["arena_recovered_after_free"]["value"] == 10
    assert metrics["arena_64B_first_fit_allocations"]["value"] == 4
    assert metrics["arena_1024B_best_fit_allocations"]["value"] == 64

    rows = {row["policy"]: row for row in result["measurements"] if row["component"] == "queue"}
    assert set(rows) == {"drop-oldest", "drop-newest", "block"}
    for policy in ("drop-oldest", "drop-newest"):
        assert rows[policy]["delivered"] == 600
        assert rows[policy]["dropped"] == 195
        assert rows[policy]["max_depth"] == 8
    assert rows["block"]["dropped"] == 0
    assert rows["block"]["blocked_productions"] == 195


def test_reinitialization_resets_state_and_is_deterministic() -> None:
    result = load_result("reinitialization")
    metrics = result["metrics"]
    assert metrics["cycles"]["value"] == 200
    assert metrics["max_abs_output_diff"]["value"] == 0.0
    assert metrics["reset_max_abs_diff"]["value"] == 0.0
    assert metrics["mutation_effect"]["value"] > 0.1
    assert metrics["heap_growth_bytes"]["value"] >= 0
    assert metrics["median_load_ms"]["value"] > 0.0
    assert len(result["measurements"]) == 21


def test_soak_detects_the_controlled_leak() -> None:
    result = load_result("soak-test")
    metrics = result["metrics"]
    assert metrics["iterations_per_mode"]["value"] == 800
    assert metrics["clean_digest_mismatches"]["value"] == 0
    assert metrics["clean_max_output_drift"]["value"] == 0.0
    assert metrics["clean_heap_growth_bytes"]["value"] < 200_000
    assert metrics["controlled_leak_growth_bytes"]["value"] > 3_000_000
    assert 0.9 < metrics["leak_recovery_ratio"]["value"] < 1.2
    assert metrics["detector_ratio"]["value"] > 10

    artifacts = DOMAIN / "experiments" / "soak-test" / "results" / "figures"
    assert (artifacts / "heap-growth.png").exists()
    assert (artifacts / "block-latency.png").exists()
