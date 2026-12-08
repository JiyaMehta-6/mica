from __future__ import annotations

import json

import numpy as np
import pytest

from mica.datasets import make_synthetic_images
from mica.paths import REPO_ROOT
from mica.quantization import activation_params, collect_layer_inputs
from mica.reference_models import load_reference_model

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


def test_activation_calibration_methods() -> None:
    samples = np.array([0.0, 0.5, 1.0, 2.0, 10.0], dtype=np.float32)

    params, info = activation_params(samples, method="minmax")
    assert info["threshold"] == pytest.approx(10.0)
    assert info["clipping_fraction"] == pytest.approx(0.0)
    assert params.scale == pytest.approx(10.0 / 127.0)

    params, info = activation_params(samples, method="percentile", percentile=80.0)
    assert info["threshold"] < 10.0
    assert info["threshold"] == pytest.approx(np.percentile(np.abs(samples), 80.0))
    assert info["clipping_fraction"] > 0.0

    params, info = activation_params(samples, method="mse", mse_fractions=21)
    assert 5.0 <= info["threshold"] <= 10.0
    assert info["mse"] >= 0.0
    assert info["scale"] == pytest.approx(info["threshold"] / 127.0)

    constant, info = activation_params(np.zeros(8, dtype=np.float32))
    assert info["threshold"] == 0.0
    assert info["clipping_fraction"] == 0.0
    assert constant.scale == pytest.approx(1.0)
    assert int(constant.zero_point) == 0

    with pytest.raises(ValueError):
        activation_params(np.array([]), method="minmax")
    with pytest.raises(ValueError):
        activation_params(samples, method="median")
    with pytest.raises(ValueError):
        activation_params(samples, method="percentile", percentile=0.0)
    with pytest.raises(ValueError):
        activation_params(samples, method="mse", mse_fractions=2)


def test_collect_layer_inputs() -> None:
    model, _ = load_reference_model()
    images, _labels = make_synthetic_images(4, noise=0.15, seed=3)
    collected = collect_layer_inputs(model, images[:, None, :, :], batch_size=3)
    assert len(collected) == len(model.layers)
    assert all(array.shape[0] == len(images) for array in collected)
    assert collected[0].shape == images[:, None, :, :].shape
    with pytest.raises(ValueError):
        collect_layer_inputs(model, images[:0, None, :, :])
    with pytest.raises(ValueError):
        collect_layer_inputs(model, images[:, None, :, :], batch_size=0)


def test_activation_calibration_result() -> None:
    result = load_result("activation-calibration")
    metrics = result["metrics"]
    assert result["environment"]["kind"] == "desktop"
    assert metrics["calibration_sizes"]["value"] == 3
    assert metrics["default_calibration_size"]["value"] == 40
    assert metrics["fp32_accuracy"]["value"] == pytest.approx(1.0)
    assert metrics["min_accuracy"]["value"] == pytest.approx(1.0)
    assert metrics["best_method"]["value"] == "minmax"
    assert metrics["minmax_logit_mae"]["value"] == pytest.approx(
        0.059224708212746516
    )
    assert metrics["percentile_logit_mae"]["value"] > metrics["minmax_logit_mae"]["value"]
    assert metrics["mse_logit_mae"]["value"] > metrics["minmax_logit_mae"]["value"]
    # MSE-optimal behaves as advertised locally even though end-to-end drift rises.
    assert metrics["best_activation_mse"]["value"] == pytest.approx(
        metrics["mse_activation_mse"]["value"]
    )
    assert metrics["mse_activation_mse"]["value"] < metrics["minmax_activation_mse"]["value"]
    assert metrics["mse_vs_minmax_logit_reduction"]["value"] < 0.0
    assert metrics["minmax_max_clipping_fraction"]["value"] == 0.0
    assert metrics["percentile_max_clipping_fraction"]["value"] > 0.0

    rows = result["measurements"]
    assert len(rows) == 9
    assert {(row["method"], row["calibration_samples"]) for row in rows} == {
        (method, size)
        for method in ("minmax", "percentile", "mse")
        for size in (16, 40, 80)
    }
    assert all(row["accuracy"] == pytest.approx(1.0) for row in rows)
    minmax_rows = [row for row in rows if row["method"] == "minmax"]
    assert max(row["max_clipping_fraction"] for row in minmax_rows) == 0.0


def test_qat_finetuning_result() -> None:
    result = load_result("qat-finetuning")
    metrics = result["metrics"]
    assert result["environment"]["kind"] == "desktop"
    assert metrics["fp32_accuracy"]["value"] == pytest.approx(1.0)
    assert metrics["ptq_w8_logit_mae"]["value"] == pytest.approx(0.0601176, rel=1e-5)
    assert metrics["ptq_w4_logit_mae"]["value"] == pytest.approx(0.43709, rel=1e-4)
    assert (
        metrics["qat_w8_conservative_logit_mae_mean"]["value"]
        < metrics["ptq_w8_logit_mae"]["value"]
    )
    assert metrics["qat_w8_best_schedule"]["value"] == "conservative"
    assert (
        metrics["qat_w8_aggressive_logit_mae_mean"]["value"]
        > metrics["ptq_w8_logit_mae"]["value"]
    )
    assert metrics["qat_w4_best_schedule"]["value"] == "moderate"
    assert metrics["qat_w4_best_reduction_vs_ptq"]["value"] > 0.25
    for name, metric in metrics.items():
        if name.endswith("accuracy_mean"):
            assert metric["value"] == pytest.approx(1.0)

    rows = result["measurements"]
    assert len(rows) == 2 + 2 * 3 * 3
    ptq_rows = [row for row in rows if row["method"] == "ptq"]
    assert {row["bits"] for row in ptq_rows} == {8, 4}
    qat_rows = [row for row in rows if row["method"] == "qat"]
    assert len(qat_rows) == 18
    assert {row["schedule"] for row in qat_rows} == {
        "conservative",
        "moderate",
        "aggressive",
    }
    assert all(row["accuracy"] == pytest.approx(1.0) for row in rows)
