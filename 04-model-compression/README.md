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
| [`distillation`](experiments/distillation/) | Train a compact student from a larger teacher: hard labels vs. distilled soft targets at T ∈ {1, 2, 4} | Desktop | Implemented (desktop) |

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

From `distillation`: a TinyCNN teacher (1,299 parameters, 21,619 MACs, 1.000
accuracy) distils MLP students of 8 hidden units (547 parameters, 97.5% fewer
MACs) and 4 hidden units (275 parameters, 98.7% fewer MACs). At 8 units all
variants tie with hard labels at 0.933; at the tighter 4-unit point, T = 2
distillation lifts accuracy from 0.800 to 0.883.

## Measurement notes

- Sparsity is reported separately from realised storage. A sparse format must
  pay for indices; with an 8-bit value and 32-bit index, dense int8 is smaller
  until roughly 80% sparsity.
- Structured pruning and distillation both reduce dense parameter and MAC
  counts without a specialised kernel: pruning by removing units,
  distillation by fitting a smaller architecture from the start.
- Distillation changes training only: the teacher is needed while fitting the
  student, not at inference. On this task it helped only where the student was
  capacity-limited (4 hidden units), and changed nothing at 8 hidden units.
- Weight-sharing accuracy is non-monotonic in codebook size on this task;
  reconstruction RMSE is not a reliable proxy for task damage.
- All results are desktop numerical experiments. No latency, energy or MCU
  memory claim is made.

## Status

**Implemented (desktop).** Four experiments with committed results, figures and
regression tests. Iterative pruning and channel pruning remain planned.
Quantisation of the pruned survivors is covered in Domain 03.
