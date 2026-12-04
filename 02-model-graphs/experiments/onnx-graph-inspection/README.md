# ONNX Graph Inspection and NumPy Parity

## Objective

Build a small ONNX graph from the reference CNN's weights, inspect its exact
structure, run ONNX shape inference, and compare ONNX Runtime outputs with the
NumPy implementation. The experiment answers a concrete question: does the
graph contract describe the same computation, and what does the container cost
beyond the raw tensors?

## Background

A deployment format is not just a blob of weights. It contains:

- a graph of operators and tensor edges,
- static shape and dtype declarations,
- initializers with their own storage cost,
- an opset and IR version that define the semantics,
- producer and metadata fields.

Two models can have identical parameter counts and different graph costs. Two
runtimes can execute the same graph and differ in the last bits because of
summation order or kernel selection. The experiment therefore reports structure
and numerical parity separately.

Shape inference is a local check that the declared shapes are consistent. It is
not a promise that a particular embedded runtime supports the operators or the
opset.

## Method

| Item | Value |
|---|---|
| Source model | `image-tiny-cnn` (NumPy reference) |
| ONNX opset | 17 |
| IR version | 14 (as written by the installed ONNX package) |
| Graph input | static `[1, 1, 8, 8]` float32 |
| Graph output | static `[1, 3]` float32 |
| Operators | Conv, Relu, GlobalAveragePool, Flatten, Gemm |
| Parity samples | 30 synthetic images |
| Parity tolerance | `1e-5` absolute |
| Runtime | ONNX Runtime CPU execution provider |
| Seed | 2026 |

The graph is constructed by hand from the committed reference weights, not
exported from a training framework. Convolution weights keep the `OIHW` layout;
the classifier uses `Gemm` with `transB=1` to match the NumPy `x @ W.T + b`.

## How to run

```bash
python -m mica run model-graphs --experiment onnx-graph-inspection
```

Runtime is about 1 second. Outputs `results/latest.json`,
`results/metrics.csv`, `results/graph/tiny-cnn.onnx`,
`results/figures/initializer-bytes.png` and
`results/figures/operator-counts.png`.

## Results

Measured 2026-12-03, run `20261203T114041Z-e6d1723e`, desktop, Python 3.14.7,
ONNX 1.23.2, ONNX Runtime 1.32.0.

### Structure

| Item | Value |
|---|---:|
| Nodes | 7 |
| Unique operators | 5 |
| Initializer tensors | 6 |
| Initializer bytes | 5,196 |
| ONNX file bytes | 5,884 |
| Container overhead | 688 bytes |
| Inferred tensors | 8 |
| Max abs logit difference | 2.38e-6 |
| Mean abs logit difference | 3.47e-7 |
| Prediction agreement | 1.000 |

| Initializer | Shape | Elements | Bytes |
|---|---|---:|---:|
| conv1.weight | `[8, 1, 3, 3]` | 72 | 288 |
| conv1.bias | `[8]` | 8 | 32 |
| conv2.weight | `[16, 8, 3, 3]` | 1,152 | 4,608 |
| conv2.bias | `[16]` | 16 | 64 |
| classifier.weight | `[3, 16]` | 48 | 192 |
| classifier.bias | `[3]` | 3 | 12 |

Inferred activations:

| Tensor | Shape |
|---|---|
| input | `[1, 1, 8, 8]` |
| conv1_out / relu1_out | `[1, 8, 6, 6]` |
| conv2_out / relu2_out | `[1, 16, 4, 4]` |
| gap_out | `[1, 16, 1, 1]` |
| flatten_out | `[1, 16]` |
| output | `[1, 3]` |

Observations:

- **Parity is within float32 noise.** The maximum difference is 2.38e-6 and the
  mean is 3.47e-7, both below the declared 1e-5 tolerance, with identical
  predictions. The graph computes the same function on these samples.
- **The container adds 688 bytes over the tensors.** 5,196 bytes of weights are
  stored in a 5,884-byte file. The overhead is protobuf structure, names, shape
  declarations and producer metadata. On a flash-constrained device this is
  real but small relative to a larger model.
- **conv2 dominates the weight budget.** It holds 4,608 of the 5,196 bytes
  (88.7%). The classifier is only 204 bytes. Optimising the classifier cannot
  move flash use; the second convolution is the target.
- **Static shapes keep the graph simple.** There are no dynamic axes, no control
  flow and no shape operators. The inferred activation shapes match the NumPy
  path exactly.
- **The 8×8 input shrinks quickly.** conv1 produces 6×6, conv2 4×4, and global
  average pooling removes the spatial dimensions. The activation peak is
  therefore small, which is why the model is usable as a reference.
- **Parity is not portability.** ONNX Runtime on a desktop CPU is a different
  execution environment from TFLite Micro or CMSIS-NN. The operator mapping is
  studied separately in `operator-compatibility`.

## Limitations

- **One graph, one opset, one runtime.** Opset 17 and ONNX Runtime do not
  represent all deployment paths. A different opset can change operator
  semantics or available attributes.
- The graph is hand-built from one architecture. It does not exercise exporter
  quirks, dynamic batch axes, quantized operators or control flow.
- Parity is measured on 30 synthetic samples from one distribution, not on a
  broad corpus or adversarial inputs.
- The float32 comparison does not cover INT8 ONNX operators or per-channel
  quantization parameters.
- Shape inference validates consistency, not target support or memory fit.
- File size includes filesystem allocation effects only through `stat`; it is
  not a flash-page-rounded size.

## References

1. ONNX, *Operators and IR specification*, opset 17.
2. ONNX Runtime documentation, CPU execution provider.
3. MICA [`src/mica/onnx_export.py`](../../../src/mica/onnx_export.py) (exporter
   and graph summary).
4. MICA [`01-model-architecture`](../../../01-model-architecture/) (reference
   architecture and parameter accounting).
