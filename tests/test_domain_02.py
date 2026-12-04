from __future__ import annotations

import json

import pytest

from mica.onnx_export import (
    build_tiny_cnn_onnx,
    graph_depths,
    graph_inventory,
    graph_summary,
    resolve_tensor_info,
    to_dot,
    to_mermaid,
)
from mica.paths import REPO_ROOT
from mica.reference_models import load_reference_model

DOMAIN = REPO_ROOT / "02-model-graphs"


def load_result(slug: str) -> dict:
    path = DOMAIN / "experiments" / slug / "results" / "latest.json"
    assert path.exists(), f"missing committed result: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def graph():
    model, metadata = load_reference_model("image-tiny-cnn")
    proto = build_tiny_cnn_onnx(model, opset=17)
    return model, metadata, proto, resolve_tensor_info(proto)


def test_onnx_inspection_structure_and_parity() -> None:
    result = load_result("onnx-graph-inspection")
    assert result["environment"]["kind"] == "desktop"
    metrics = result["metrics"]
    assert metrics["nodes"]["value"] == 7
    assert metrics["unique_operators"]["value"] == 5
    assert metrics["initializer_tensors"]["value"] == 6
    assert metrics["initializer_bytes"]["value"] == 5196
    assert metrics["file_bytes"]["value"] == 5884
    assert metrics["opset"]["value"] == 17
    assert metrics["parity_max_abs_diff"]["value"] < 1e-5
    assert metrics["prediction_agreement"]["value"] == 1.0
    assert metrics["parity_pass"]["value"] == 1


def test_operator_profiles_count_support_levels() -> None:
    result = load_result("operator-compatibility")
    metrics = result["metrics"]
    assert metrics["tflm_ops_supported_nodes"]["value"] == 6
    assert metrics["tflm_ops_lowering_nodes"]["value"] == 1
    assert metrics["tflm_ops_unsupported_nodes"]["value"] == 0
    assert metrics["cmsis_nn_kernels_supported_nodes"]["value"] == 3
    assert metrics["cmsis_nn_kernels_lowering_nodes"]["value"] == 4
    assert metrics["cmsis_nn_kernels_unsupported_nodes"]["value"] == 0


def test_graph_rendering_is_deterministic(graph) -> None:
    _, _, proto, info = graph
    dot = to_dot(proto, info)
    mermaid = to_mermaid(proto, info)
    assert to_dot(proto, info) == dot
    assert to_mermaid(proto, info) == mermaid
    assert dot.startswith("digraph mica_graph {")
    assert "conv1.weight" in dot
    assert "GlobalAveragePool" in dot
    assert mermaid.startswith("flowchart LR")
    assert "t_conv2_weight" in mermaid

    result = load_result("graph-visualisation")
    assert result["metrics"]["deterministic_render"]["value"] == 1
    assert result["metrics"]["operators"]["value"] == 7
    assert result["metrics"]["activation_bytes"]["value"] == 4748
    assert result["metrics"]["initializer_bytes"]["value"] == 5196
    assert result["metrics"]["longest_path_operators"]["value"] == 7

    artifacts = DOMAIN / "experiments" / "graph-visualisation" / "results"
    assert (artifacts / "graph" / "tiny-cnn.dot").exists()
    assert (artifacts / "graph" / "tiny-cnn.mmd").exists()
    assert (artifacts / "figures" / "operator-chain.png").exists()


def test_tensor_info_uses_float32_and_exact_bytes(graph) -> None:
    _, _, _, info = graph
    assert info["input"]["dtype"] == "float32"
    assert info["input"]["shape"] == [1, 1, 8, 8]
    assert info["input"]["bytes"] == 256
    assert info["output"]["shape"] == [1, 3]
    assert info["output"]["bytes"] == 12
    assert info["conv2.weight"]["initializer"] is True
    assert info["conv2.weight"]["bytes"] == 4608


def test_graph_inventory_and_depths(graph) -> None:
    _, _, proto, info = graph
    inventory = graph_inventory(proto, info)
    assert inventory["operator_nodes"] == 7
    assert inventory["tensor_values"] == 14
    assert inventory["activation_tensors"] == 8
    assert inventory["edges"] == 7
    assert inventory["activation_bytes"] == 4748
    assert inventory["longest_path_operators"] == 7

    depths = graph_depths(proto)
    assert depths["input"] == 0
    assert depths["conv1_out"] == 1
    assert depths["output"] == 7


def test_summary_matches_stored_result(graph) -> None:
    _, metadata, proto, _ = graph
    summary = graph_summary(proto)
    result = load_result("onnx-graph-inspection")
    assert summary["nodes"] == result["metrics"]["nodes"]["value"]
    assert summary["initializer_bytes"] == result["metrics"]["initializer_bytes"]["value"]
    assert result["config"]["reference_model_sha256"] == metadata["sha256"]
    assert summary["operator_counts"] == {"Conv": 2, "Relu": 2, "GlobalAveragePool": 1, "Flatten": 1, "Gemm": 1}


def test_inventory_counts_initializer_bytes_once(graph) -> None:
    _, _, proto, info = graph
    inventory = graph_inventory(proto, info)
    summary = graph_summary(proto)
    assert inventory["initializer_bytes"] == summary["initializer_bytes"] == 5196
