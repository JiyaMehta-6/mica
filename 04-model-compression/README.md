# 04 — Model Compression & Reduction

## Scope

Reducing model size and, where possible, compute: unstructured and structured
pruning, weight sharing, low-rank factorisation and knowledge distillation.
Compression is judged by the accuracy retained at a stated budget, not by
sparsity alone.

## Questions

- At what sparsity does unstructured magnitude pruning destroy accuracy on the
  reference model?
- Does structured filter pruning reduce dense compute more usefully than
  unstructured sparsity for MCU kernels?
- How much of a teacher's accuracy survives distillation into a smaller student?
- What is the size/accuracy trade-off of k-means weight sharing and low-rank
  factorisation?

## Planned experiments

| Experiment | Purpose | Kind |
|---|---|---|
| `magnitude-pruning` | Global and layer-wise unstructured pruning sweep with fine-tuning | Desktop |
| `structured-pruning` | Filter/channel importance pruning with actual dense-shape reduction | Desktop |
| `distillation` | Train a compact student from a larger teacher on synthetic data | Desktop |
| `weight-sharing` | K-means weight clustering; report codebook, indices and error | Desktop |
| `low-rank-factorization` | SVD-based factorisation of dense layers; rank vs error | Desktop |

## Measurement notes

Report effective sparsity separately from *realised* size. Random sparsity does
not necessarily reduce dense kernel time. Every compression result states
whether retraining was used and for how long.

## Status

**Planned.** Scope documented; implementation follows the foundation release.
