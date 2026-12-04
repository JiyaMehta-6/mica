# Operator Compatibility

## Objective

Map every operator in the reference ONNX graph onto two target profiles — a
TFLite Micro operator set and a CMSIS-NN kernel set — and count nodes that are
directly supported, require lowering, or have no mapping. The result is a
structural audit of the graph, not a claim that a runtime executes it correctly.

## Background

An operator name in a source graph rarely maps one-to-one to an embedded kernel.
Three cases matter:

- **Direct support.** The target has a named operator or kernel with compatible
  semantics, for example ONNX `Conv` to TFLite `CONV_2D`.
- **Lowering required.** The operation exists but needs a rewrite, a host-side
  step, or fusion into a neighbour. ONNX `GlobalAveragePool` is often expressed
  as a mean over spatial axes plus a reshape.
- **Unsupported.** No reasonable mapping exists in the profile; the model needs
  a graph rewrite, a custom kernel, or a different target.

Counting nodes alone can mislead: one unsupported node on the main path is worse
than several supported activations. This experiment reports the counts per
status and leaves the latency and memory consequences to other domains.

## Method

| Item | Value |
|---|---|
| Graph | 7-node ONNX reference CNN from `onnx-graph-inspection` |
| Profiles | `tflm-ops`, `cmsis-nn-kernels` |
| Opset | 17 |
| Profiles source | `config.json`, pinned for this run |

Profile mapping:

| ONNX op | TFLite Micro | CMSIS-NN |
|---|---|---|
| Conv | Conv2D (supported) | `arm_convolve_s8` (supported) |
| Relu | Relu (supported) | fused into preceding kernel (lowering) |
| GlobalAveragePool | Mean + Reshape (lowering) | average pool + reshape (lowering) |
| Flatten | Reshape (supported) | host-side view (lowering) |
| Gemm | FullyConnected (supported) | `arm_fully_connected_s8` (supported) |

The mapping is intentionally conservative. A profile entry marked `lowering`
means the target needs more than a direct node substitution.

## How to run

```bash
python -m mica run model-graphs --experiment operator-compatibility
```

Runtime is under a second. Outputs `results/latest.json`,
`results/metrics.csv` and `results/figures/operator-coverage.png`.

## Results

Measured 2026-12-03, run `20261203T114103Z-5c72941b`, desktop, Python 3.14.7.

| Profile | Directly supported | Lowering required | Unsupported | Direct ratio |
|---|---:|---:|---:|---:|
| `tflm-ops` | 6 | 1 | 0 | 0.857 |
| `cmsis-nn-kernels` | 3 | 4 | 0 | 0.429 |

Node-level detail:

| Profile | Operator | Nodes | Mapping | Status |
|---|---|---:|---|---|
| tflm-ops | Conv | 2 | Conv2D | supported |
| tflm-ops | Relu | 2 | Relu | supported |
| tflm-ops | GlobalAveragePool | 1 | Mean + Reshape | lowering |
| tflm-ops | Flatten | 1 | Reshape | supported |
| tflm-ops | Gemm | 1 | FullyConnected | supported |
| cmsis-nn-kernels | Conv | 2 | `arm_convolve_s8` | supported |
| cmsis-nn-kernels | Relu | 2 | fused | lowering |
| cmsis-nn-kernels | GlobalAveragePool | 1 | pool + reshape | lowering |
| cmsis-nn-kernels | Flatten | 1 | host-side view | lowering |
| cmsis-nn-kernels | Gemm | 1 | `arm_fully_connected_s8` | supported |

Observations:

- **TFLite Micro needs one lowering step.** Six of seven nodes map directly; the
  global average pool needs a mean-plus-reshape rewrite. This is the simplest
  path for the reference graph.
- **CMSIS-NN exposes the fusion boundary.** Only the two convolutions and the
  fully connected layer map to named kernels. ReLU is normally fused into the
  convolution kernel, the pool is a separate kernel plus reshape, and flatten is
  a host-side view. Counting these as "lowering" is more honest than calling
  them supported nodes.
- **No node is unsupported in either profile.** That is a property of this
  deliberately small graph, not a general result. A model with Softmax, Gather,
  dynamic Reshape or control flow would change the table.
- **Node counts hide cost.** The two convolutions are 6 of 7 TFLM nodes but
  carry almost all MACs. A compatibility report should be read alongside the
  arithmetic profile, not instead of it.
- **Profile pinning matters.** Runtime operator support changes between
  releases. The mapping above is valid for the profile recorded in
  `config.json`, not for every TFLite Micro or CMSIS-NN version.
- **Direct support is not numerical parity.** A named kernel can still differ in
  rounding, saturation or layout requirements.

## Limitations

- **No runtime or converter was invoked.** This is a table lookup against a
  documented subset, not an execution test. TensorFlow and a board toolchain are
  optional and were not used.
- The profile is coarse: it does not model dtype constraints, per-channel
  quantization requirements, layout expectations or kernel size restrictions.
- The graph has only five operator types. It cannot represent the long tail of
  deployment failures.
- Mapping decisions are judgement calls. "Lowering" versus "supported" depends on
  whether the toolchain counts a fused op as one node.
- The audit does not estimate the cost of the lowering steps, their memory, or
  their numerical effect.
- Support matrices change; the pinned profile must be updated deliberately.

## References

1. TensorFlow Lite for Microcontrollers, *Supported operators* (versioned
   operator list).
2. Arm, *CMSIS-NN documentation*, convolution, depthwise convolution, fully
   connected and pooling kernels.
3. ONNX, *Operators and IR specification*, opset 17.
4. MICA [`02-model-graphs/onnx-graph-inspection`](../onnx-graph-inspection/)
   (source graph and parity check).
