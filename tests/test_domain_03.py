from __future__ import annotations

import json

from mica.paths import REPO_ROOT

DOMAIN = REPO_ROOT / "03-quantization"


def load_result(slug: str) -> dict:
    path = DOMAIN / "experiments" / slug / "results" / "latest.json"
    assert path.exists(), f"missing committed result: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


def test_affine_quantization_bounds_and_per_channel_gain() -> None:
    result = load_result("affine-quantization")
    metrics = result["metrics"]
    assert metrics["all_half_scale_bounds_satisfied"]["value"] == 1
    assert metrics["weight_per_channel_improvement"]["value"] > 0
    assert (
        metrics["int4_symmetric_per_channel_mae"]["value"]
        > metrics["int8_symmetric_per_channel_mae"]["value"]
    )
    assert (
        metrics["int8_asymmetric_per_tensor_snr_db"]["value"]
        > metrics["int8_symmetric_per_tensor_snr_db"]["value"]
    )


def test_int8_ptq_preserves_task_accuracy_on_reference_task() -> None:
    result = load_result("int8-ptq")
    metrics = result["metrics"]
    assert metrics["fp32_reference_accuracy"]["value"] == 1.0
    for name in (
        "int8_weights_per_tensor_accuracy",
        "int8_weights_per_channel_accuracy",
        "int8_full_per_tensor_accuracy",
        "int8_full_per_channel_accuracy",
        "int4_full_per_channel_accuracy",
    ):
        assert metrics[name]["value"] >= 0.95
    assert metrics["int8_per_channel_weight_improvement"]["value"] > 0
    assert (
        metrics["int8_full_per_channel_logit_mae"]["value"]
        < metrics["int8_full_per_tensor_logit_mae"]["value"]
    )
    assert (
        metrics["int4_full_per_channel_logit_mae"]["value"]
        > metrics["int8_full_per_channel_logit_mae"]["value"]
    )


def test_quantization_results_are_desktop_and_document_limits() -> None:
    result = load_result("int8-ptq")
    assert result["environment"]["kind"] == "desktop"
    joined = " ".join(result["notes"]).lower()
    assert "fake quantisation" in joined
    assert "no latency" in joined or "not" in joined
