# Parameter and MAC Accounting

## Objective

Verify that the model-cost accounting used throughout MICA is correct for the
three layer types that dominate small vision models: standard convolution,
depthwise convolution and dense layers. The check is a comparison between the
library's shape-based accounting and independent nested-loop counters.

## Background

Counting parameters is straightforward but easy to get subtly wrong:

- convolution weights: `C_out · C_in · K_h · K_w`, biases: `C_out`;
- depthwise weights: `C · K_h · K_w`, biases: `C`;
- dense weights: `out · in`, biases: `out`.

MACs are per inference, not per batch. For an output map of `H_out × W_out`:

```text
standard conv:  H_out · W_out · C_out · C_in · K_h · K_w + H_out · W_out · C_out
depthwise:      H_out · W_out · C · K_h · K_w           + H_out · W_out · C
dense:          features · in · out                     + features · out
```

The bias term is one addition per output element. Some papers count only
multiply-accumulates and omit bias; MICA states its convention so comparisons
are reproducible.

## Method

1. Build the MLP, standard CNN and depthwise CNN with a fixed seed.
2. For each layer, obtain the library's reported MACs from the input shape.
3. Recompute MACs using explicit loops over output positions, output channels,
   input channels and kernel elements. These routines do not call the layer
   accounting code.
4. Compare every layer and the total; fail the experiment on any mismatch.

No timing is involved. The result is exact integer arithmetic for the declared
tensor shapes.

## How to run

```bash
python -m mica run model-architecture --experiment parameter-mac-accounting
```

Runtime is under a second. The experiment writes `results/latest.json` and
`results/metrics.csv`.

## Expected output

```text
mlp_parameters                2179 count
mlp_macs                      2179 MACs/inference
cnn_parameters                1299 count
cnn_macs                     21619 MACs/inference
depthwise-cnn_parameters       355 count
depthwise-cnn_macs           10995 MACs/inference
mismatches                       0 count
layers_checked                  18 count
```

Measured on 2026-12-03 (run `20261203T110238Z-af170108`), Python 3.14.7. The
`mismatches` metric is the pass criterion and is zero.

## Results

| Model | Parameters | MACs/inference | Layers checked | Mismatches |
|---|---:|---:|---:|---:|
| MLP | 2,179 | 2,179 | 4 | 0 |
| Standard CNN | 1,299 | 21,619 | 6 | 0 |
| Depthwise CNN | 355 | 10,995 | 8 | 0 |

The MLP's parameter count and MAC count happen to be equal: every parameter is
used exactly once per inference, and the bias additions match the bias
parameters. That coincidence is a useful sanity check, not a general rule.

## Limitations

- MACs are an arithmetic proxy, not latency. Memory access, instruction mix,
  vectorisation and kernel implementation determine real time.
- The count assumes dense execution. It does not model sparsity, zero skipping
  or fused operators.
- Batch size is one. For batch `B`, multiply work scales by `B`, but some
  overheads do not.
- The explicit counters are independent of the library but still encode the
  same mathematical definition. A shared misunderstanding of the convention
  would not be caught; the convention is therefore written down explicitly.

## References

1. Howard et al., *MobileNets*, arXiv:1704.04861 (depthwise separable cost).
2. MICA [`docs/glossary.md`](../../../docs/glossary.md) (MAC/FLOP convention).
3. MICA [`docs/benchmark-methodology.md`](../../../docs/benchmark-methodology.md)
   (why arithmetic cost is not latency).
