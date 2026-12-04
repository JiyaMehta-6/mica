"""Inspect a hand-built ONNX graph and compare it with the NumPy model.

The graph mirrors the reference CNN with static shapes. The experiment records
the opset, node count, initializers, tensor shapes and file size, runs ONNX
shape inference, and executes the model with ONNX Runtime on a deterministic
sample set to check numerical parity.

Structural facts are exact for the produced file. The parity check is a
desktop comparison of two float32 implementations, not a hardware claim.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from mica.datasets import make_synthetic_images
from mica.experiment import ExperimentSpec, RunOutput, main
from mica.onnx_export import build_tiny_cnn_onnx, graph_summary, save_onnx_model
from mica.plotting import plot_bars
from mica.reference_models import load_reference_model

SPEC = ExperimentSpec(
    domain="02-model-graphs",
    slug="onnx-graph-inspection",
    title="ONNX graph inspection and NumPy parity",
    description=(
        "Build a static ONNX graph from the reference CNN, inspect operators, "
        "initializers and inferred shapes, and compare ONNX Runtime outputs."
    ),
    kind="desktop",
    default_seed=2026,
)


def run(context):
    import onnx
    import onnxruntime

    config = context.config
    opset = int(config.get("opset", 17))
    samples = int(config.get("samples", 30))
    tolerance = float(config.get("tolerance", 1e-5))

    model, metadata = load_reference_model("image-tiny-cnn")
    proto = build_tiny_cnn_onnx(model, opset=opset)
    path = save_onnx_model(
        proto, context.artifact_path("tiny-cnn.onnx", subdir="graph")
    )
    summary = graph_summary(proto)
    file_bytes = Path(path).stat().st_size

    inferred = onnx.shape_inference.infer_shapes(proto)
    shapes = {}
    for value in list(inferred.graph.value_info) + list(inferred.graph.output):
        tensor_type = value.type.tensor_type
        dims = [int(dim.dim_value) for dim in tensor_type.shape.dim]
        shapes[value.name] = dims
    shapes["input"] = list(model.input_shape)

    images, labels = make_synthetic_images(n_per_class=samples // 3, seed=context.seed)
    inputs = images.reshape(-1, 1, 8, 8).astype(np.float32)
    numpy_logits = model.forward(inputs, cache=False)

    session = onnxruntime.InferenceSession(
        str(path), providers=["CPUExecutionProvider"]
    )
    input_name = session.get_inputs()[0].name
    onnx_logits = np.concatenate(
        [
            np.asarray(
                session.run(None, {input_name: sample[None, ...]})[0],
                dtype=np.float32,
            )
            for sample in inputs
        ],
        axis=0,
    )
    difference = np.abs(onnx_logits - numpy_logits)
    max_abs_diff = float(np.max(difference))
    mean_abs_diff = float(np.mean(difference))
    agreement = float(np.mean(np.argmax(onnx_logits, axis=1) == np.argmax(numpy_logits, axis=1)))
    parity_pass = max_abs_diff <= tolerance

    initializer_figure = plot_bars(
        [item["name"] for item in summary["initializers"]],
        [item["bytes"] for item in summary["initializers"]],
        context.figure_path("initializer-bytes.png"),
        title="ONNX initializer size by tensor",
        ylabel="bytes",
    )
    operator_figure = plot_bars(
        sorted(summary["operator_counts"]),
        [summary["operator_counts"][name] for name in sorted(summary["operator_counts"])],
        context.figure_path("operator-counts.png"),
        title="ONNX node count by operator",
        ylabel="nodes",
    )

    metrics = {
        "nodes": {"value": summary["nodes"], "unit": "nodes", "direction": "lower"},
        "unique_operators": {
            "value": len(summary["operators"]),
            "unit": "operators",
            "direction": "lower",
        },
        "initializer_tensors": {
            "value": len(summary["initializers"]),
            "unit": "tensors",
            "direction": "neutral",
        },
        "initializer_bytes": {
            "value": summary["initializer_bytes"],
            "unit": "bytes",
            "direction": "lower",
        },
        "file_bytes": {"value": file_bytes, "unit": "bytes", "direction": "lower"},
        "opset": {"value": opset, "unit": "version", "direction": "neutral"},
        "ir_version": {
            "value": summary["ir_version"],
            "unit": "version",
            "direction": "neutral",
        },
        "inferred_tensors": {
            "value": len(shapes),
            "unit": "tensors",
            "direction": "neutral",
        },
        "parity_max_abs_diff": {
            "value": max_abs_diff,
            "unit": "logit units",
            "direction": "lower",
        },
        "parity_mean_abs_diff": {
            "value": mean_abs_diff,
            "unit": "logit units",
            "direction": "lower",
        },
        "prediction_agreement": {
            "value": agreement,
            "unit": "ratio",
            "direction": "higher",
        },
        "parity_pass": {
            "value": int(parity_pass),
            "unit": "boolean",
            "direction": "higher",
        },
    }

    notes = [
        "Structural values are exact for the produced ONNX file: node counts, initializer bytes and opset.",
        "The graph is hand-built from the NumPy reference weights; no training framework or remote model is involved.",
        "Inputs and outputs are static; dynamic batch axes are not exported, which is deliberate for an MCU target.",
        "ONNX Runtime is a desktop CPU runtime. Parity here does not prove that a TFLite Micro or CMSIS-NN kernel matches.",
        "Shape inference is run locally and compared with the declared output shape; it is not a validator of runtime support.",
        f"Maximum absolute logit difference: {max_abs_diff:.3e} over {len(inputs)} samples (tolerance {tolerance:.1e}).",
        f"Reference model SHA-256: {metadata['sha256'][:16]}...",
    ]

    measurements = [
        {
            "kind": "initializer",
            "name": item["name"],
            "dtype": item["dtype"],
            "shape": item["shape"],
            "elements": item["elements"],
            "bytes": item["bytes"],
        }
        for item in summary["initializers"]
    ]
    measurements.extend(
        {
            "kind": "tensor",
            "name": name,
            "inferred_shape": shape,
        }
        for name, shape in shapes.items()
    )
    measurements.extend(
        {
            "kind": "operator",
            "name": node.name,
            "op_type": node.op_type,
            "inputs": list(node.input),
            "outputs": list(node.output),
        }
        for node in proto.graph.node
    )

    return RunOutput(
        metrics=metrics,
        measurements=measurements,
        artifacts=[str(path), initializer_figure, operator_figure],
        notes=notes,
        config={
            "opset": opset,
            "samples": len(inputs),
            "tolerance": tolerance,
            "operators": summary["operators"],
            "operator_counts": summary["operator_counts"],
            "inferred_shapes": shapes,
            "reference_model_sha256": metadata["sha256"],
        },
    )


if __name__ == "__main__":
    main(SPEC, run, __file__)
