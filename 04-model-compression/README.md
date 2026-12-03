# 04 — Model Compression & Reduction

## Scope

Reducing model size and, where possible, compute: unstructured and structured
pruning, weight sharing, low-rank factorisation and knowledge distillation.
Compression is judged by the accuracy retained at a stated budget, and by
whether the technique reduces **realised storage or compute** rather than only
producing zeros.

## Questions

- At what sparsity does magnitude pruning destroy accuracy on the reference
  model, and how much does masked fine-tuning recover?
- Does structured unit pruning reduce dense compute more usefully than
  unstructured sparsity for MCU kernels?
- How much storage do weight sharing and low-rank factorisation actually save
  once codebooks and indices are counted?
- What is the size/accuracy trade-off at each step?

## Experiments

| Experiment | Purpose | Kind | Status |
|---|---|---|---|
| [`magnitude-pruning`](experiments/magnitude-pruning/) | Global and per-layer unstructured pruning sweep, zero-shot and masked fine-tuning, sparse-storage estimate | Desktop | Implemented |
| [`structured-pruning`](experiments/structured-pruning/) | Hidden-unit importance pruning of an MLP with real tensor-shape reduction | Desktop | Implemented |
| [`weight-sharing`](experiments/weight-sharing/) | K-means codebook weight sharing (per-layer and global) and low-rank SVD of a convolution matrix | Desktop | Implemented |
| `distillation` | Train a compact student from a larger teacher on synthetic data | Desktop | Planned |

## Measured summary

From `magnitude-pruning` on the reference CNN (baseline accuracy 1.000):

| Sparsity | Global fine-tuned | Per-layer fine-tuned |
|---:|---:|---:|
| 70% | 1.000 | 1.000 |
| 80% | 1.000 | 0.867 |
| 90% | 0.983 | 0.717 |
| 95% | 0.833 | 0.300 |

From `structured-pruning` on a 64-unit MLP: 8 hidden units (547 parameters,
87.4% fewer than the 4,355-parameter baseline) retain 0.983 accuracy, while 4
units fall to 0.700. From `weight-sharing`: a 16-entry per-layer codebook stores
1,272 weights in 828 bytes (6.1× smaller than FP32) at 1.000 accuracy; a rank-12
SVD of the conv2 matrix uses 91.7% of the original parameters and still has
19.6% relative weight error.

## Measurement notes

- Sparsity is reported separately from realised storage. A sparse format must
  pay for indices; with an 8-bit value and 32-bit index, dense int8 is smaller
  until roughly 80% sparsity.
- Structured pruning is the only technique here that actually reduces dense
  parameter and MAC counts without a specialised kernel.
- Weight-sharing accuracy is non-monotonic in codebook size on this task;
  reconstruction RMSE is not a reliable proxy for task damage.
- All results are desktop numerical experiments. No latency, energy or MCU
  memory claim is made.

## Status

**Implemented (desktop).** Three experiments with committed results, figures and
regression tests. Distillation, iterative pruning and channel pruning remain
planned. Quantisation of the pruned survivors is covered in Domain 03.
