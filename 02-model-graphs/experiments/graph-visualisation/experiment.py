"""Render the reference graph as deterministic DOT, Mermaid and PNG artifacts.

The graph is built twice from the same reference weights and both renderings are
compared byte for byte. That makes the determinism claim testable rather than
assumed. Tensor shapes come from ONNX shape inference, not from hand-written
tables, so the diagram follows the graph if the model changes.

The PNG is a convenience view of the operator chain. DOT and Mermaid are the
machine-readable artifacts: they are plain text, diffable and deterministic.
"""

from __future__ import annotations

import hashlib

from mica.experiment import ExperimentSpec, RunOutput, main
from mica.onnx_export import (
    build_tiny_cnn_onnx,
    graph_depths,
    graph_inventory,
    resolve_tensor_info,
    to_dot,
    to_mermaid,
)
from mica.plotting import plot_operator_chain
from mica.reference_models import load_reference_model

SPEC = ExperimentSpec(
    domain="02-model-graphs",
    slug="graph-visualisation",
    title="Deterministic graph rendering",
    description=(
        "Emit DOT, Mermaid and PNG views of the reference graph, check that "
        "repeated renders are byte-identical, and inventory tensors and edges."
    ),
    kind="desktop",
    default_seed=2026,
)


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def run(context):
    config = context.config
    opset = int(config.get("opset", 17))

    model, metadata = load_reference_model("image-tiny-cnn")
    proto = build_tiny_cnn_onnx(model, opset=opset)
    info = resolve_tensor_info(proto)
    depths = graph_depths(proto)
    inventory = graph_inventory(proto, info)

    dot = to_dot(proto, info)
    mermaid = to_mermaid(proto, info)

    # Independent second build: same weights, same opset, fresh objects.
    second_proto = build_tiny_cnn_onnx(model, opset=opset)
    second_info = resolve_tensor_info(second_proto)
    second_dot = to_dot(second_proto, second_info)
    second_mermaid = to_mermaid(second_proto, second_info)
    deterministic = dot == second_dot and mermaid == second_mermaid

    dot_path = context.artifact_path("tiny-cnn.dot", subdir="graph")
    mermaid_path = context.artifact_path("tiny-cnn.mmd", subdir="graph")
    dot_path.write_text(dot, encoding="utf-8", newline="\n")
    mermaid_path.write_text(mermaid, encoding="utf-8", newline="\n")

    steps = []
    for node in proto.graph.node:
        output = node.output[0]
        output_info = info[output]
        shape_text = "[" + ", ".join(str(dim) for dim in output_info["shape"]) + "]"
        steps.append(
            {
                "label": f"{node.name}\n{node.op_type}",
                "detail": f"{output_info['dtype']} {shape_text}",
            }
        )
    figure = plot_operator_chain(
        steps,
        context.figure_path("operator-chain.png"),
        title="Reference CNN operator chain (shapes from ONNX inference)",
        footnote=(
            f"{len(proto.graph.node)} operators · "
            f"{inventory['activation_bytes']:,} bytes of activation tensors · "
            f"longest path {inventory['longest_path_operators']} operators"
        ),
    )

    rows = []
    for index, node in enumerate(proto.graph.node):
        output = node.output[0]
        output_info = info[output]
        rows.append(
            {
                "index": index,
                "name": node.name,
                "op_type": node.op_type,
                "depth": int(depths[output]),
                "inputs": [name for name in node.input if name],
                "output": output,
                "output_dtype": output_info["dtype"],
                "output_shape": output_info["shape"],
                "output_bytes": int(output_info["bytes"]),
            }
        )

    metrics = {
        "operators": {
            "value": inventory["operator_nodes"],
            "unit": "nodes",
            "direction": "neutral",
        },
        "tensor_values": {
            "value": inventory["tensor_values"],
            "unit": "tensors",
            "direction": "neutral",
        },
        "activation_tensors": {
            "value": inventory["activation_tensors"],
            "unit": "tensors",
            "direction": "neutral",
        },
        "edges": {
            "value": inventory["edges"],
            "unit": "edges",
            "direction": "neutral",
        },
        "activation_bytes": {
            "value": inventory["activation_bytes"],
            "unit": "bytes",
            "direction": "lower",
        },
        "initializer_bytes": {
            "value": inventory["initializer_bytes"],
            "unit": "bytes",
            "direction": "lower",
        },
        "longest_path_operators": {
            "value": inventory["longest_path_operators"],
            "unit": "operators",
            "direction": "lower",
        },
        "dot_bytes": {
            "value": len(dot.encode("utf-8")),
            "unit": "bytes",
            "direction": "neutral",
        },
        "mermaid_bytes": {
            "value": len(mermaid.encode("utf-8")),
            "unit": "bytes",
            "direction": "neutral",
        },
        "deterministic_render": {
            "value": int(deterministic),
            "unit": "boolean",
            "direction": "higher",
        },
    }

    notes = [
        "DOT and Mermaid files are plain text and diffable; the PNG is a convenience view of the operator chain.",
        "Both artifacts are generated twice from independent model builds and compared byte for byte.",
        "Tensor shapes and dtypes come from ONNX shape inference; initializer shapes come from the stored arrays.",
        "activation_bytes is the sum of every activation tensor. A real allocator can reuse buffers, so this is a graph inventory, not a measured peak.",
        "Initializers include 5,196 bytes of float32 weights; the graph container adds structure on top of the raw arrays.",
        "No Graphviz or Mermaid binary was invoked. The DOT and Mermaid text is emitted and checked structurally, not rendered by those tools.",
        f"Reference model SHA-256: {metadata['sha256'][:16]}...",
    ]

    return RunOutput(
        metrics=metrics,
        measurements=rows,
        artifacts=[str(dot_path), str(mermaid_path), figure],
        notes=notes,
        config={
            "opset": opset,
            "dot_sha256": _digest(dot),
            "mermaid_sha256": _digest(mermaid),
            "inventory": inventory,
            "reference_model_sha256": metadata["sha256"],
        },
    )


if __name__ == "__main__":
    main(SPEC, run, __file__)
