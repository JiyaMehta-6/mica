# 02 — Model Graphs & Interoperability

## Scope

The computational graph is the contract between training and deployment. This
domain inspects, validates and renders graph formats, with emphasis on what
survives the path to a microcontroller: static shapes, operator coverage, dtype
constraints, container overhead and unsupported nodes.

The experiments build their own ONNX graph from the committed NumPy reference
weights. No training framework, remote model or cloud converter is involved.

## Questions

- What is actually inside an ONNX file: tensors, dtypes, shapes, initializers,
  operators, opset and IR version?
- Does the exported graph compute the same function as the reference model?
- Which operators are directly supported by a target runtime, which need
  lowering, and which are unsupported?
- Does the graph render deterministically, and what does the tensor inventory
  look like?
- What changes during conversion, and how much of the graph is fused?

## Experiments

| Experiment | Purpose | Kind | Status |
|---|---|---|---|
| [`onnx-graph-inspection`](experiments/onnx-graph-inspection/) | Build a static ONNX graph, inspect structure, run shape inference and ONNX Runtime parity | Desktop | Implemented |
| [`operator-compatibility`](experiments/operator-compatibility/) | Map the operator set onto TFLite Micro and CMSIS-NN profiles | Desktop | Implemented |
| [`graph-visualisation`](experiments/graph-visualisation/) | Emit deterministic DOT, Mermaid and PNG; inventory tensors and edges | Desktop | Implemented |
| `conversion-audit` | Compare source and converted graph metadata with TensorFlow installed | Desktop | Planned (optional dependency) |

## Measured summary

Run on 2026-12-03, Python 3.14.7, ONNX 1.23.2, ONNX Runtime 1.32.0, desktop.

**ONNX inspection** (`20261203T114041Z-e6d1723e`): the graph has 7 nodes, 5
operator types, 6 initializers and 5,196 initializer bytes in a 5,884-byte file
(688 bytes of container overhead). Shape inference resolves all 8 tensors, from
`[1, 1, 8, 8]` input to `[1, 3]` output. ONNX Runtime matches the NumPy model
with a maximum absolute logit difference of 2.38e-6 and identical predictions on
30 samples. The 1e-5 tolerance passes.

**Operator compatibility** (`20261203T114103Z-5c72941b`): against a TFLite Micro
profile, 6 of 7 nodes map directly and 1 needs lowering (global average pool),
a direct ratio of 0.857. Against a CMSIS-NN kernel profile, 3 nodes map directly
and 4 need lowering (ReLU fusion, pooling, flatten), a direct ratio of 0.429.
No node is unsupported in either profile.

**Graph visualisation** (`20261203T114627Z-a0022c40`): the graph contains 14
tensor values (8 activations, 6 initializers), 7 activation edges and a
7-operator longest path. Activation tensors total 4,748 bytes, dominated by the
two 6×6 and 4×4 convolution outputs. Two independent builds produced
byte-identical DOT (3,006 bytes) and Mermaid (1,411 bytes) files.

## What the experiments establish

- The hand-built ONNX graph is numerically equivalent to the NumPy reference on
  the tested distribution, not merely structurally similar.
- Container overhead is small here (688 bytes) but real, and weight bytes
  dominate both the file and the activation inventory.
- Direct operator support is not the same as numerical parity. A runtime can
  have a named kernel and still differ in rounding or layout.
- Text renderings can be made deterministic and checksummed, which makes graph
  changes reviewable.

## Important limits

- **Desktop only.** ONNX Runtime on a host CPU is not TFLite Micro, CMSIS-NN or
  a board. No firmware was built or run.
- The graph is hand-built from one small CNN. Exporter quirks, dynamic batch
  axes, quantized operators and control flow are not covered.
- The operator profiles are pinned tables, not live queries against a runtime
  version. Support changes between releases.
- Parity covers 30 synthetic samples from one distribution, in float32 only.
- Activation bytes are a sum of tensors, not a measured peak; buffer reuse is
  studied in domain 06.
- Conversion to TFLite is not implemented. TensorFlow is optional and was not
  installed; the `conversion-audit` experiment stays planned rather than being
  faked with a metadata-only substitute.

## Dependencies

Core experiments use `onnx` and `onnxruntime`, both installed in the existing
virtual environment. Matplotlib is used for figures. TensorFlow is not required.
No model or dataset is downloaded.

## Status

**Implemented (desktop).** Three experiments with committed results, artifacts
and regression tests. The optional TensorFlow conversion audit remains planned.
