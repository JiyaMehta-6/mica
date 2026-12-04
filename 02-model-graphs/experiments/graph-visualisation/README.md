# Deterministic Graph Rendering

## Objective

Emit the reference graph as Graphviz DOT, Mermaid and PNG, and verify that two
independent builds produce byte-identical text. The experiment also inventories
the graph: tensors, edges, activation bytes, initializer bytes and the longest
operator path.

## Background

A graph diagram is useful only if it describes the graph that actually runs. A
hand-drawn architecture picture drifts from the code; a renderer that reads the
model cannot. The two properties that make a diagram trustworthy are:

- **Derived, not hand-written.** Shapes and dtypes come from ONNX shape
  inference and the stored initializer arrays.
- **Deterministic.** The same model produces the same bytes. Without that, every
  run changes the diff and the artifact cannot be reviewed or checksummed.

DOT and Mermaid are both plain text. They can be committed, diffed and rendered
by free tools, and they carry no binary dependency. The PNG is a convenience for
the README; the text files are the authoritative artifacts.

The tensor inventory is not a memory measurement. Summing every activation
tensor counts values that a real allocator would reuse. It is a graph property,
and it is labelled as such.

## Method

| Item | Value |
|---|---|
| Source model | `image-tiny-cnn` (NumPy reference) |
| ONNX opset | 17 |
| Tensor shapes | ONNX shape inference |
| Initializer shapes | stored NumPy arrays |
| Determinism check | two independent builds, byte comparison |
| Renderers | DOT text, Mermaid text, Matplotlib PNG |
| External renderers | none invoked |
| Seed | 2026 |

For every operator the experiment records its index, name, op type, depth,
inputs, output name, output dtype, output shape and output bytes. Depth is the
longest path from an input or initializer, so the chain depth is seven
operators.

## How to run

```bash
python -m mica run model-graphs --experiment graph-visualisation
```

Runtime is about one second. Outputs `results/latest.json`,
`results/metrics.csv`, `results/graph/tiny-cnn.dot`,
`results/graph/tiny-cnn.mmd` and `results/figures/operator-chain.png`.

## Results

Measured 2026-12-03, run `20261203T114627Z-a0022c40`, desktop, Python 3.14.7,
ONNX 1.23.2.

| Metric | Value |
|---|---:|
| Operators | 7 |
| Tensor values | 14 |
| Activation tensors | 8 |
| Initializer tensors | 6 |
| Activation dataflow edges | 7 |
| Activation tensor bytes | 4,748 |
| Initializer bytes | 5,196 |
| Longest operator path | 7 |
| DOT bytes | 3,006 |
| Mermaid bytes | 1,411 |
| Deterministic render | yes |
| DOT SHA-256 | `b944c52f9f0b70a4…` |
| Mermaid SHA-256 | `1ef19cc48ea7660b…` |

Per-operator activation sizes:

| # | Operator | Type | Depth | Output shape | Bytes |
|---:|---|---|---:|---|---:|
| 0 | conv1 | Conv | 1 | `[1, 8, 6, 6]` | 1,152 |
| 1 | relu1 | Relu | 2 | `[1, 8, 6, 6]` | 1,152 |
| 2 | conv2 | Conv | 3 | `[1, 16, 4, 4]` | 1,024 |
| 3 | relu2 | Relu | 4 | `[1, 16, 4, 4]` | 1,024 |
| 4 | global_average_pool | GlobalAveragePool | 5 | `[1, 16, 1, 1]` | 64 |
| 5 | flatten | Flatten | 6 | `[1, 16]` | 64 |
| 6 | classifier | Gemm | 7 | `[1, 3]` | 12 |

The DOT file starts as follows:

```dot
digraph mica_graph {
  rankdir=LR;
  t_input [label="input\nfloat32 [1, 1, 8, 8]", shape=ellipse, ...];
  op0 [label="conv1\nConv", shape=box, ...];
  t_input -> op0;
  t_conv1_weight [label="conv1.weight\nfloat32 [8, 1, 3, 3]", shape=note, style=dashed, ...];
  t_conv1_weight -> op0 [style=dashed];
  ...
}
```

Observations:

- **The render is reproducible.** Two separate builds produced identical DOT
  and Mermaid strings, so the files are safe to checksum and review as diffs.
- **Weights are visible as dashed inputs.** Each convolution and the classifier
  show their weight and bias tensors. The dashed style distinguishes parameters
  from activations.
- **The activation inventory is dominated by the two convolutions.** conv1 and
  relu1 are 1,152 bytes each and conv2/relu2 are 1,024 bytes each. The classifier
  output is only 12 bytes. The early layers, not the head, set the activation
  budget.
- **The sum is not the peak.** 4,748 bytes is the total across all eight
  activation tensors. An allocator that reuses buffers needs much less; the
  measured peak is studied in domain 06.
- **The graph is a pure chain.** Seven operators form a path of length seven,
  with no branches or residual connections. That makes depth and ordering easy
  to check, and it is why the PNG is readable as a single row.
- **Initializers are 5,196 bytes, slightly more than all activations.** Weights,
  not activations, dominate this model's storage. The 4,608-byte conv2 weight is
  88.7% of the parameter bytes.
- **Shapes shrink quickly.** The 8×8 input becomes 6×6 after conv1, 4×4 after
  conv2, and 1×1 after global average pooling. The spatial dimensions disappear
  before the classifier.

## Limitations

- **No external renderer was run.** The DOT and Mermaid text is checked
  structurally and compared byte for byte; Graphviz and Mermaid themselves were
  not invoked, so their layout output is not part of the result.
- **One model and one opset.** Branches, residual connections, control flow,
  subgraphs and dynamic shapes are not represented.
- The PNG is a hand-laid-out operator chain, not a general graph layout engine.
  It assumes a mostly linear graph and would need a real layout for branching
  models.
- `activation_bytes` sums all tensors and ignores lifetime and reuse. It is not a
  peak-memory estimate.
- Determinism is checked within one Python and ONNX version. A different ONNX
  release may order or format graph fields differently.
- The inventory counts graph values, not the serialized file size. Container
  overhead is measured separately in `onnx-graph-inspection`.

## References

1. Graphviz, *DOT language* specification.
2. Mermaid, *Flowchart syntax* documentation.
3. ONNX, *Shape inference* and *IR specification*, opset 17.
4. MICA [`src/mica/onnx_export.py`](../../../src/mica/onnx_export.py) (DOT,
   Mermaid and inventory implementation).
