from __future__ import annotations

import json

import numpy as np
import pytest

from mica.kernels import (
    conv2d_direct,
    conv2d_im2col,
    dequantize_q15,
    matmul_q15,
    quantize_q15,
)
from mica.paths import REPO_ROOT

DOMAIN = REPO_ROOT / "05-kernel-optimization"


def load_result(slug: str) -> dict:
    path = DOMAIN / "experiments" / slug / "results" / "latest.json"
    assert path.exists(), f"missing committed result: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


def test_direct_and_im2col_convolutions_agree() -> None:
    rng = np.random.default_rng(7)
    x = rng.standard_normal((2, 3, 8, 8)).astype(np.float32)
    weight = (rng.standard_normal((4, 3, 3, 3)) * 0.2).astype(np.float32)
    bias = rng.standard_normal(4).astype(np.float32)
    direct = conv2d_direct(x, weight, bias, padding=1)
    lowered = conv2d_im2col(x, weight, bias, padding=1)
    assert direct.shape == lowered.shape == (2, 4, 8, 8)
    assert np.max(np.abs(direct - lowered)) < 1e-5


def test_convolution_without_padding_changes_shape() -> None:
    rng = np.random.default_rng(3)
    x = rng.standard_normal((1, 1, 6, 6)).astype(np.float32)
    weight = rng.standard_normal((2, 1, 3, 3)).astype(np.float32)
    bias = np.zeros(2, dtype=np.float32)
    assert conv2d_direct(x, weight, bias).shape == (1, 2, 4, 4)
    assert conv2d_im2col(x, weight, bias).shape == (1, 2, 4, 4)


def test_q15_round_trip_and_known_product() -> None:
    values = np.array([0.5, -0.25, 0.0, 0.999969], dtype=np.float32)
    quantized = quantize_q15(values)
    assert quantized.tolist() == [16384, -8192, 0, 32767]
    assert np.max(np.abs(dequantize_q15(quantized) - values)) <= 1 / 32768

    half = quantize_q15(np.array([[0.5]], dtype=np.float32))
    result = matmul_q15(half, half.T, accumulator="int64")
    assert int(result["result"][0, 0]) == 8192
    assert result["overflowed_elements"] == 0
    assert result["saturated_elements"] == 0


def test_q15_int32_accumulator_wraps_at_full_scale() -> None:
    extreme = quantize_q15(np.full((1, 4), 1.0, dtype=np.float32))
    wrapped = matmul_q15(extreme, extreme.T, accumulator="int32")
    safe = matmul_q15(extreme, extreme.T, accumulator="int64")
    assert wrapped["overflowed_elements"] == 1
    assert int(wrapped["result"][0, 0]) == -8
    assert int(safe["result"][0, 0]) == 32767
    assert safe["overflowed_elements"] == 0


def test_im2col_results_record_equivalence_and_workspace() -> None:
    result = load_result("conv-im2col")
    metrics = result["metrics"]
    assert metrics["equivalence_pass"]["value"] == 1
    assert metrics["max_abs_diff"]["value"] < 1e-5
    rows = {row["spatial_size"]: row for row in result["measurements"]}
    assert rows[8]["workspace_to_output_ratio"] == pytest.approx(3.375)
    assert rows[32]["im2col_workspace_bytes"] == 110_592
    assert rows[32]["speedup"] > rows[8]["speedup"]


def test_fixed_point_results_separate_error_and_overflow() -> None:
    result = load_result("fixed-point-matmul")
    metrics = result["metrics"]
    assert metrics["normalised_q15_max_error"]["value"] < 1e-4
    assert metrics["normalised_q31_max_error"]["value"] < 1e-8
    assert metrics["normalised_q15_saturated"]["value"] == 0
    assert metrics["full_scale_q15_int32_overflow"]["value"] > 1_000
    assert metrics["extreme_q15_int32_value"]["value"] == -8
    assert metrics["extreme_q15_int64_value"]["value"] == 32767


def test_fusion_saves_a_buffer_but_not_host_time() -> None:
    result = load_result("operator-fusion")
    metrics = result["metrics"]
    assert metrics["max_abs_diff"]["value"] == 0.0
    assert metrics["traffic_saved_bytes_32"]["value"] == 65_536
    assert metrics["retained_ratio_32"]["value"] > 1.8
    assert metrics["speedup_32"]["value"] < 1.0
    rows = {row["spatial_size"]: row for row in result["measurements"]}
    assert rows[32]["retained_saved_bytes"] >= rows[32]["activation_bytes"]
