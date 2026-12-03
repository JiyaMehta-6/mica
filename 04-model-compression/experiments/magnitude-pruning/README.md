# Magnitude Pruning with Masked Fine-Tuning

## Objective

Measure how unstructured magnitude pruning affects the shared reference CNN at
sparsity levels from 0% to 98%, with a global threshold and with a separate
threshold per layer. Each pruned model is evaluated twice: immediately after
pruning, and after short fine-tuning in which the pruning mask is re-applied
after every optimiser step.

## Background

Magnitude pruning removes the weights with the smallest absolute value. With a
global threshold, one distribution decides which weights survive across the
whole model; with a per-layer threshold, every layer loses the same fraction of
its own weights. The two policies behave differently when layers have different
weight scales.

Removing a weight creates a zero, not a smaller tensor. A dense kernel still
executes the same multiply-accumulates unless it has a sparse path or hardware
zero-skipping. A sparse *storage* format can still save memory, but it must pay
for an index per nonzero. With an 8-bit value and a 32-bit index, sparse storage
costs 40 bits per nonzero versus 8 bits per weight dense, so it only wins above
80% sparsity.

Fine-tuning a pruned model must not let the optimiser regrow removed weights.
The correct procedure is to apply the mask after every update; Adam momentum on
a pruned coordinate is discarded each step.

## Method

| Item | Value |
|---|---|
| Model | `image-tiny-cnn` (1,299 parameters incl. biases; 1,272 weights) |
| Data | Synthetic 8×8 images, 240 total, deterministic 75/25 split |
| Sparsities | 0, 25, 50, 70, 80, 90, 95, 98% |
| Scopes | Global threshold; per-layer threshold |
| Fine-tuning | Adam, 10 epochs, batch 16, lr 0.005, mask re-applied each step |
| Seed | 2026 |
| Storage estimate | 8-bit value + 32-bit index per nonzero |

The experiment uses the committed reference model, so every run starts from
identical weights. Fine-tuning sees only the training split; accuracy is
reported on the held-out split.

## How to run

```bash
python -m mica run model-compression --experiment magnitude-pruning
```

Runtime is roughly 30–60 seconds on a laptop. Outputs `results/latest.json`,
`results/metrics.csv` and `results/figures/accuracy-vs-sparsity.png`.

## Results

Measured 2026-12-03, run `20261203T111054Z-7ebc9f22`, desktop, Python 3.14.7,
NumPy 2.5.5. Baseline accuracy is 1.000.

| Sparsity | Global zero-shot | Global fine-tuned | Per-layer zero-shot | Per-layer fine-tuned | Sparse/dense bytes |
|---:|---:|---:|---:|---:|---:|
| 0% | 1.000 | 1.000 | 1.000 | 1.000 | 6360 / 1272 (0.20×) |
| 25% | 1.000 | 1.000 | 1.000 | 1.000 | 4770 / 1272 (0.27×) |
| 50% | 1.000 | 1.000 | 1.000 | 1.000 | 3180 / 1272 (0.40×) |
| 70% | 1.000 | 1.000 | 0.550 | 1.000 | 1910 / 1272 (0.67×) |
| 80% | 0.950 | 1.000 | 0.433 | 0.867 | 1275 / 1272 (1.00×) |
| 90% | 0.700 | 0.983 | 0.300 | 0.717 | 640 / 1272 (1.99×) |
| 95% | 0.300 | 0.833 | 0.300 | 0.300 | 320 / 1272 (3.98×) |
| 98% | 0.300 | 0.300 | 0.300 | 0.300 | 130 / 1272 (9.78×) |

Observations:

- **Global pruning tolerates high sparsity on this model.** At 90%, zero-shot
  accuracy falls to 0.70 but masked fine-tuning recovers 0.983, within 1.7
  percentage points of baseline.
- **Per-layer pruning is worse at high sparsity.** At 70% it is already at
  0.55 zero-shot. The final classifier has only 51 weights; removing 70% of them
  per layer is far more destructive than removing 70% of the model's weights
  globally, most of which come from the larger early layers.
- **Fine-tuning recovers a lot but not everything.** Global 95% improves from
  0.30 to 0.833; 98% does not recover. There is a capacity cliff between 90%
  and 98% for this architecture.
- **Storage is a separate question from sparsity.** The sparse format only beats
  dense int8 at about 80% sparsity, and the break-even point is exactly the
  regime where accuracy starts to require fine-tuning. Compression ratio alone
  is not a deployment argument.
- **MAC count is unchanged at every sparsity level.** This experiment makes no
  latency claim; the dense NumPy kernel does the same work on zeros.

## Limitations

- One model, one synthetic and saturated task. The 90% result is not a general
  claim about CNNs.
- Fine-tuning is short (10 epochs). Longer recovery, learning-rate schedules and
  iterative pruning were not explored.
- The sparse storage estimate assumes one 32-bit index per nonzero. Real
  formats use block indices, run-length coding or compressed bitmaps, which can
  change the break-even point substantially.
- No sparse kernel is implemented or benchmarked. Whether a sparse model is
  actually faster is a Domain 05/12 question.
- Only magnitude importance is used. Movement pruning, gradient-based importance
  and structured criteria are out of scope here.

## References

1. Han et al., *Learning both Weights and Connections for Efficient Neural
   Networks*, arXiv:1506.02626.
2. Zhu & Gupta, *To prune, or not to prune: exploring the efficacy of pruning
   for model compression*, arXiv:1710.01878.
3. Gale et al., *The State of Sparsity in Deep Neural Networks*,
   arXiv:1902.09574.
4. MICA [`docs/benchmark-methodology.md`](../../../docs/benchmark-methodology.md).
