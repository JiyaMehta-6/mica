# 02 — Model Graphs & Interoperability

## Scope

The computational graph is the contract between training and deployment.
This domain inspects, validates and converts graph formats, with emphasis on
what survives the path to a microcontroller: static shapes, operator coverage,
dtype constraints and unsupported nodes.

## Questions

- What is actually inside an ONNX or TFLite file: tensors, dtypes, shapes,
  initialisers, operators, opset/version?
- Which operators are unsupported by a target runtime, and where do they appear?
- Does shape inference agree with the export tool?
- What changes during conversion, and how much of the graph is fused?

## Planned experiments

| Experiment | Purpose | Kind |
|---|---|---|
| `onnx-graph-inspection` | Build a small ONNX model locally, inspect initialisers, shapes, opset and operator counts; run shape inference | Desktop |
| `operator-compatibility` | Map a model's operator set against a documented TFLM/CMSIS-NN support subset; report unsupported nodes | Desktop |
| `graph-visualisation` | Emit a deterministic DOT/Mermaid graph with tensors and operators | Desktop |
| `conversion-audit` | Compare source and converted graph metadata when TensorFlow is installed | Desktop |

## Measurement notes

This domain makes structural claims, not performance claims. Operator counts and
file sizes are exact for the produced model. Support matrices must cite the
runtime version; they change between releases.

## Dependencies

Core experiments use `onnx` only. TFLite conversion is optional and gated on
TensorFlow being installed. No remote model download is used.

## Status

**Planned.** Scope documented; implementation follows the foundation release.
