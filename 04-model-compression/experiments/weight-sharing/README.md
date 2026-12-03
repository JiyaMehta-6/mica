# K-Means Weight Sharing and Low-Rank Factorisation

## Objective

Reduce the number of distinct values stored by a model using two classical
compression techniques:

1. **Weight sharing**: cluster scalar weights into a small codebook and store an
   index per weight instead of a full-precision value.
2. **Low-rank factorisation**: replace a dense weight matrix with two smaller
   factors from a truncated SVD.

The experiment reports reconstruction error, task accuracy and an explicit
storage estimate for both.

## Background

Weight sharing turns a dense tensor into a codebook plus indices. With `k`
clusters, each weight needs `ceil(log2 k)` index bits instead of 8 or 32, at the
cost of one FP32 codebook entry per cluster. For a tensor with `N` weights:

```text
stored bits = k · 32 + N · ceil(log2 k)
```

A per-layer codebook adapts to each tensor's distribution; a global codebook
uses one table for the whole model and has less codebook overhead but must
represent every layer with the same entries.

Low-rank factorisation writes a matrix `W ∈ R^{m×n}` as `U·V` with rank `r`,
storing `m·r + r·n` parameters instead of `m·n`. It only helps when
`r < m·n / (m+n)`; for the 16×72 convolution matrix studied here the break-even
is `r < 13.09`, so rank 12 is the largest saving rank and rank 16 is larger than
the original.

Neither technique reduces dense MAC count unless the kernel is changed: weight
sharing looks up values rather than multiplying fewer times, and a factorised
dense layer must be implemented as two smaller layers.

## Method

| Item | Value |
|---|---|
| Model | `image-tiny-cnn` (1,272 weights) |
| Data | Synthetic 8×8 images, 240 total, deterministic 75/25 split |
| Codebook sizes | 2, 4, 8, 16, 32, 64 |
| Scopes | Per-layer codebook; one global codebook |
| Clustering | k-means++ seeding, Lloyd iterations, 3 restarts, best distortion |
| Low-rank target | `conv2` weights reshaped from (16, 8, 3, 3) to (16, 72) |
| Ranks | 1, 2, 4, 8, 12, 16 |
| Seed | 2026 |

Storage estimates include FP32 codebook entries and packed indices, and exclude
alignment, headers and kernel lookup tables. Accuracy is measured by running
the reconstructed weights through the reference model on the held-out split.

## How to run

```bash
python -m mica run model-compression --experiment weight-sharing
```

Runtime is a few seconds. Outputs `results/latest.json`, `results/metrics.csv`
and three figures: accuracy and RMSE versus codebook size, and the low-rank
trade-off.

## Results

Measured 2026-12-03, run `20261203T111406Z-cd6601a6`, desktop, Python 3.14.7,
NumPy 2.5.5. Baseline accuracy is 1.000.

### Weight sharing

| Clusters | Bits/weight | Per-layer accuracy | Per-layer bytes | Global accuracy | Global bytes |
|---:|---:|---:|---:|---:|---:|
| 2 | 1 | 1.000 | 183 | 1.000 | 167 |
| 4 | 2 | 0.533 | 366 | 0.300 | 334 |
| 8 | 3 | 0.950 | 573 | 0.983 | 509 |
| 16 | 4 | 1.000 | 828 | 1.000 | 700 |
| 32 | 5 | 1.000 | 1,179 | 1.000 | 923 |
| 64 | 6 | 1.000 | 1,658 | 1.000 | 1,210 |

Dense FP32 storage is 5,088 bytes; dense INT8 is 1,272 bytes. A 16-entry
per-layer codebook stores the weights in 828 bytes, a 6.1× reduction versus
FP32, while retaining 1.000 accuracy on this task.

### Low-rank factorisation

| Rank | Factorised parameters | Ratio to original | Relative RMSE |
|---:|---:|---:|---:|
| 1 | 88 | 0.076 | 0.808 |
| 2 | 176 | 0.153 | 0.591 |
| 4 | 352 | 0.306 | 0.484 |
| 8 | 704 | 0.611 | 0.332 |
| 12 | 1,056 | 0.917 | 0.196 |
| 16 | 1,408 | 1.222 | 0.000 |

Observations:

- **Accuracy is not a monotonic function of codebook size.** Two clusters
  reaches 1.000 while four clusters collapses to 0.533 per-layer and 0.300
  globally. Clustering to two values produces an extreme binary-like network
  that this saturated task happens to tolerate; four clusters moves several
  important weights by a smaller amount but in a direction the model is
  sensitive to. Reconstruction RMSE is *lower* at 4 clusters than at 2
  (0.209 vs 0.221 per-layer) yet accuracy is worse. Error magnitude alone does
  not predict task damage.
- **The non-monotonicity is real, not a missing restart.** Three k-means
  restarts with best-distortion selection still produce the pattern. It is a
  property of this model, codebook size and task, and a warning against
  selecting compression by RMSE alone.
- **Sixteen entries recover full accuracy** for both scopes on this task. The
  global codebook is 128 bytes smaller at 16 entries because it pays for one
  codebook rather than three.
- **Low rank needs most of the rank to be accurate.** At rank 12 the matrix uses
  91.7% of the original parameters and still has 19.6% relative RMSE. The
  convolution weight matrix is not strongly low-rank, so factorisation is a poor
  fit for this layer.
- **Storage savings are not compute savings.** The dense kernel still performs
  the same MACs; a real deployment needs codebook lookups or factorised layers.

## Limitations

- The synthetic task is saturated and tiny. The exact cluster counts at which
  accuracy survives will not transfer to other models.
- K-means minimises squared weight error, not task loss. A task-aware clustering
  or fine-tuning after clustering could change the picture.
- The storage estimate uses packed indices (`ceil(log2 k)` bits) and no
  alignment. Real formats often use byte-aligned indices, which is worse at
  small `k`.
- Low rank is evaluated on one matrix only and through reconstruction error, not
  by deploying a factorised convolution.
- Codebook lookup latency, cache behaviour and instruction cost are not measured.
- One seed and 3 restarts. Repeated runs with different seeds would quantify
  clustering variance.

## References

1. Han et al., *Deep Compression: Compressing Deep Neural Networks with
   Pruning, Trained Quantization and Huffman Coding*, arXiv:1510.00149.
2. Denton et al., *Exploiting Linear Structure Within Convolutional Networks for
   Efficient Evaluation*, arXiv:1404.0736.
3. Jaderberg et al., *Speeding up Convolutional Neural Networks with Low Rank
   Expansions*, arXiv:1405.3866.
4. MICA [`docs/benchmark-methodology.md`](../../../docs/benchmark-methodology.md).
