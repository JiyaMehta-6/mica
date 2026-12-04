"""Build a small ONNX graph from the NumPy reference CNN.

This module exists so graph experiments share one exporter. It intentionally
constructs the graph by hand from the reference weights instead of depending on
a training framework. Shapes are static and the operator set is small.

``onnx`` is imported lazily: it is an optional dependency for graph work, not a
requirement for the core reference path.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .nn import Sequential


def build_tiny_cnn_onnx(model: Sequential, *, opset: int = 17):
    """Return an ONNX ModelProto equivalent to the reference CNN."""
    try:
        import onnx
        from onnx import TensorProto, helper, numpy_helper
    except ImportError as error:  # pragma: no cover - dependency guard
        raise RuntimeError(
            "onnx is required for graph experiments; install it in the existing "
            "environment with the repository's pinned dependencies"
        ) from error

    state = model.state_dict()
    initializers = [
        numpy_helper.from_array(
            np.asarray(state["layer0.weight"], dtype=np.float32), "conv1.weight"
        ),
        numpy_helper.from_array(
            np.asarray(state["layer0.bias"], dtype=np.float32), "conv1.bias"
        ),
        numpy_helper.from_array(
            np.asarray(state["layer2.weight"], dtype=np.float32), "conv2.weight"
        ),
        numpy_helper.from_array(
            np.asarray(state["layer2.bias"], dtype=np.float32), "conv2.bias"
        ),
        numpy_helper.from_array(
            np.asarray(state["layer5.weight"], dtype=np.float32), "classifier.weight"
        ),
        numpy_helper.from_array(
            np.asarray(state["layer5.bias"], dtype=np.float32), "classifier.bias"
        ),
    ]

    nodes = [
        helper.make_node(
            "Conv",
            ["input", "conv1.weight", "conv1.bias"],
            ["conv1_out"],
            name="conv1",
            strides=[1, 1],
        ),
        helper.make_node("Relu", ["conv1_out"], ["relu1_out"], name="relu1"),
        helper.make_node(
            "Conv",
            ["relu1_out", "conv2.weight", "conv2.bias"],
            ["conv2_out"],
            name="conv2",
            strides=[1, 1],
        ),
        helper.make_node("Relu", ["conv2_out"], ["relu2_out"], name="relu2"),
        helper.make_node(
            "GlobalAveragePool", ["relu2_out"], ["gap_out"], name="global_average_pool"
        ),
        helper.make_node("Flatten", ["gap_out"], ["flatten_out"], name="flatten", axis=1),
        helper.make_node(
            "Gemm",
            ["flatten_out", "classifier.weight", "classifier.bias"],
            ["output"],
            name="classifier",
            transB=1,
        ),
    ]

    graph = helper.make_graph(
        nodes,
        "mica-tiny-cnn",
        [
            helper.make_tensor_value_info(
                "input", TensorProto.FLOAT, list(model.input_shape)
            )
        ],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 3])],
        initializer=initializers,
    )
    proto = helper.make_model(
        graph,
        producer_name="mica",
        opset_imports=[helper.make_opsetid("", opset)],
    )
    onnx.checker.check_model(proto)
    return proto


def save_onnx_model(proto, path: Path) -> Path:
    import onnx

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(proto, path)
    return path


def graph_summary(proto) -> dict[str, Any]:
    """Return exact structural facts about a ModelProto."""
    from onnx import numpy_helper

    initializers = []
    total_bytes = 0
    for tensor in proto.graph.initializer:
        array = numpy_helper.to_array(tensor)
        nbytes = int(array.nbytes)
        total_bytes += nbytes
        initializers.append(
            {
                "name": tensor.name,
                "dtype": str(array.dtype),
                "shape": list(array.shape),
                "elements": int(array.size),
                "bytes": nbytes,
            }
        )

    ops = sorted({node.op_type for node in proto.graph.node})
    op_counts: dict[str, int] = {}
    for node in proto.graph.node:
        op_counts[node.op_type] = op_counts.get(node.op_type, 0) + 1

    return {
        "ir_version": int(proto.ir_version),
        "opset": [int(item.version) for item in proto.opset_import],
        "nodes": len(proto.graph.node),
        "operators": ops,
        "operator_counts": op_counts,
        "initializers": initializers,
        "initializer_bytes": total_bytes,
        "graph_inputs": [value.name for value in proto.graph.input],
        "graph_outputs": [value.name for value in proto.graph.output],
    }


def resolve_tensor_info(proto) -> dict[str, dict[str, Any]]:
    """Return dtype and shape for every value in the graph.

    Shapes come from ONNX shape inference. Initializers are added from their
    stored arrays because inference does not always list them as value_info.
    """
    import onnx
    from onnx import numpy_helper

    inferred = onnx.shape_inference.infer_shapes(proto)
    info: dict[str, dict[str, Any]] = {}

    def add_value(value) -> None:
        tensor_type = value.type.tensor_type
        info[value.name] = {
            "dtype": np.dtype(
                onnx.helper.tensor_dtype_to_np_dtype(tensor_type.elem_type)
            ).name,
            "shape": [int(dim.dim_value) for dim in tensor_type.shape.dim],
            "initializer": False,
        }

    for value in list(inferred.graph.input):
        add_value(value)
    for value in list(inferred.graph.value_info):
        add_value(value)
    for value in list(inferred.graph.output):
        add_value(value)
    for tensor in proto.graph.initializer:
        array = numpy_helper.to_array(tensor)
        info[tensor.name] = {
            "dtype": str(array.dtype),
            "shape": list(array.shape),
            "initializer": True,
            "bytes": int(array.nbytes),
        }
    for meta in info.values():
        meta.setdefault("bytes", _tensor_bytes(meta))
    return info


def _format_shape(shape: list[int] | tuple[int, ...]) -> str:
    return "[" + ", ".join(str(int(dim)) for dim in shape) + "]"


def _tensor_bytes(info: dict[str, Any]) -> int:
    if "bytes" in info:
        return int(info["bytes"])
    try:
        itemsize = np.dtype(info["dtype"]).itemsize
    except TypeError:  # pragma: no cover - unusual dtype guard
        return 0
    count = 1
    for dim in info["shape"]:
        count *= int(dim)
    return int(count * itemsize)


def graph_depths(proto) -> dict[str, int]:
    """Return the longest-path depth of every tensor in the graph.

    Inputs and initializers are depth 0; each operator increments the depth of
    its outputs. ONNX requires graph nodes to be topologically sorted, so a
    single pass is sufficient.
    """
    depths: dict[str, int] = {}
    for value in proto.graph.input:
        depths.setdefault(value.name, 0)
    for tensor in proto.graph.initializer:
        depths.setdefault(tensor.name, 0)
    for node in proto.graph.node:
        depth = max([depths.get(name, 0) for name in node.input] + [0])
        for name in node.output:
            depths[name] = depth + 1
    return depths


def _identifier(name: str) -> str:
    clean = "".join(character if character.isalnum() else "_" for character in name)
    return f"t_{clean}"


def _tensor_label(name: str, meta: dict[str, Any] | None) -> str:
    if not meta:
        return name
    return f"{name}\\n{meta['dtype']} {_format_shape(meta['shape'])}"


def to_dot(proto, info: dict[str, dict[str, Any]] | None = None) -> str:
    """Render the graph as deterministic Graphviz DOT.

    Operator and tensor nodes are both present, so edges show which tensor sits
    between two operators. Initializer tensors are dashed notes.
    """
    if info is None:
        info = resolve_tensor_info(proto)

    lines = [
        "digraph mica_graph {",
        "  rankdir=LR;",
        '  graph [fontname="Helvetica"];',
        '  node [fontname="Helvetica", fontsize=9];',
        '  edge [fontname="Helvetica", fontsize=8];',
        '  label="MICA graph: %d operators, opset %s";'
        % (len(proto.graph.node), ",".join(str(v.version) for v in proto.opset_import)),
        "  labelloc=t;",
    ]

    emitted: set[str] = set()

    def tensor_node(name: str) -> None:
        node_id = _identifier(name)
        if node_id in emitted:
            return
        emitted.add(node_id)
        meta = info.get(name)
        label = _tensor_label(name, meta) if meta else name
        if meta and meta.get("initializer"):
            lines.append(
                f'  {node_id} [label="{label}", shape=note, style=dashed, '
                'fillcolor="#f4efe2"];'
            )
        else:
            kind = "input" if name in {v.name for v in proto.graph.input} else "tensor"
            lines.append(
                f'  {node_id} [label="{label}", shape=ellipse, '
                f'fillcolor="#eef3f6", style=filled, tooltip="{kind}"];'
            )

    for name in [value.name for value in proto.graph.input]:
        tensor_node(name)

    for index, node in enumerate(proto.graph.node):
        op_id = f"op{index}"
        op_label = f"{node.name}\\n{node.op_type}" if node.name else node.op_type
        lines.append(
            f'  {op_id} [label="{op_label}", shape=box, style="rounded,filled", '
            'fillcolor="#d8e6ee"];'
        )
        for name in node.input:
            if not name:
                continue
            tensor_node(name)
            style = " [style=dashed]" if info.get(name, {}).get("initializer") else ""
            lines.append(f"  {_identifier(name)} -> {op_id}{style};")
        for name in node.output:
            if not name:
                continue
            tensor_node(name)
            lines.append(f"  {op_id} -> {_identifier(name)};")

    for name in [value.name for value in proto.graph.output]:
        tensor_node(name)

    lines.append("}")
    return "\n".join(lines) + "\n"


def to_mermaid(proto, info: dict[str, dict[str, Any]] | None = None) -> str:
    """Render the graph as a deterministic Mermaid flowchart."""
    if info is None:
        info = resolve_tensor_info(proto)

    lines = ["flowchart LR"]
    emitted: set[str] = set()

    def ensure_tensor(name: str) -> str:
        node_id = _identifier(name)
        if node_id in emitted:
            return node_id
        emitted.add(node_id)
        meta = info.get(name)
        if meta is None:
            lines.append(f'  {node_id}["{name}"]')
        else:
            text = f"{name}<br/>{meta['dtype']} {_format_shape(meta['shape'])}"
            if meta.get("initializer"):
                lines.append(f'  {node_id}[("{text}")]')
            else:
                lines.append(f'  {node_id}["{text}"]')
        return node_id

    for value in proto.graph.input:
        ensure_tensor(value.name)

    for index, node in enumerate(proto.graph.node):
        op_id = f"op{index}"
        op_label = f"{node.name}<br/>{node.op_type}" if node.name else node.op_type
        lines.append(f'  {op_id}("{op_label}")')
        for name in node.input:
            if not name:
                continue
            source = ensure_tensor(name)
            arrow = "-.->" if info.get(name, {}).get("initializer") else "-->"
            lines.append(f"  {source} {arrow} {op_id}")
        for name in node.output:
            if not name:
                continue
            target = ensure_tensor(name)
            lines.append(f"  {op_id} --> {target}")

    for value in proto.graph.output:
        ensure_tensor(value.name)

    return "\n".join(lines) + "\n"


def graph_inventory(proto, info: dict[str, dict[str, Any]] | None = None) -> dict[str, Any]:
    """Summarize tensors, edges and the longest operator path."""
    if info is None:
        info = resolve_tensor_info(proto)
    depths = graph_depths(proto)

    initializer_names = {tensor.name for tensor in proto.graph.initializer}
    tensor_names = [
        name
        for name in info
        if name not in initializer_names
    ]
    tensor_bytes = sum(_tensor_bytes(info[name]) for name in tensor_names)
    consumed = {
        name
        for node in proto.graph.node
        for name in node.input
        if name and name not in initializer_names
    }
    produced = {
        name
        for node in proto.graph.node
        for name in node.output
        if name
    }
    edges = sum(
        1
        for node in proto.graph.node
        for name in node.input
        if name and name not in initializer_names
    )
    return {
        "operator_nodes": len(proto.graph.node),
        "tensor_values": len(info),
        "activation_tensors": len(tensor_names),
        "initializer_tensors": len(initializer_names),
        "edges": edges,
        "consumed_tensors": len(consumed),
        "produced_tensors": len(produced),
        "activation_bytes": int(tensor_bytes),
        "initializer_bytes": int(
            sum(_tensor_bytes(info[name]) for name in initializer_names)
        ),
        "longest_path_operators": max(depths.values(), default=0),
    }
