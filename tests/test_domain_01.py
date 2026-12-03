from __future__ import annotations

import json
from pathlib import Path

from mica.paths import REPO_ROOT

DOMAIN = REPO_ROOT / "01-model-architecture"


def load_result(slug: str) -> dict:
    path = DOMAIN / "experiments" / slug / "results" / "latest.json"
    assert path.exists(), f"missing committed result: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


def test_parameter_mac_accounting_has_no_mismatches() -> None:
    result = load_result("parameter-mac-accounting")
    assert result["experiment"]["kind"] == "desktop"
    assert result["metrics"]["mismatches"]["value"] == 0
    assert result["metrics"]["layers_checked"]["value"] > 0


def test_model_comparison_cost_ordering() -> None:
    result = load_result("mlp-vs-depthwise-cnn")
    metrics = result["metrics"]
    assert metrics["depthwise_cnn_parameters"]["value"] < metrics["cnn_parameters"]["value"]
    assert metrics["depthwise_cnn_macs"]["value"] < metrics["cnn_macs"]["value"]
    assert metrics["cnn_test_accuracy"]["value"] >= 0.9
    assert metrics["depthwise_cnn_test_accuracy"]["value"] >= 0.9
    measurements = result["measurements"]
    assert len(measurements) == 3
    assert all(row["test_accuracy"] >= 0.9 for row in measurements)


def test_comparison_is_labelled_desktop() -> None:
    result = load_result("mlp-vs-depthwise-cnn")
    assert result["environment"]["kind"] == "desktop"
    assert any("not microcontroller" in note.lower() for note in result["notes"])
