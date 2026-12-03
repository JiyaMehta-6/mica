# Per-Layer Latency Attribution

## Objective

Find where inference time is spent inside the reference CNN and compare each
layer's latency share with its arithmetic share. The result shows how strongly
wall-clock time can diverge from MAC count in an interpreted, memory-bound
implementation.

## Background

A layer's arithmetic cost is `MACs`, but its time also includes input lowering
(im2col), memory allocation, loop overhead in Python and cache behaviour.
Amdahl-style reasoning needs measured per-layer time, not just operation count.

This experiment times each layer in isolation on the activation produced by the
preceding layers. Isolated timing is not a full profile: a layer measured alone
repeatedly may enjoy warmer caches than it does in a complete forward pass, and
per-layer Python call overhead does not accumulate the same way. The sum of
per-layer medians is therefore reported next to the whole-model median rather
than assumed to equal it.

## Method

| Item | Value |
|---|---|
| Model | `image-tiny-cnn` (conv1 → ReLU → conv2 → ReLU → GAP → dense) |
| Input | One 1×1×8×8 float32 sample |
| Iterations | 300 per layer |
| Warm-up | 20 calls per layer |
| Timer | `time.perf_counter_ns` |
| Seed | 2026 |

Each layer is timed after the preceding layers have produced its input. The
whole model is timed separately with the same iteration count and `inner_loops`
of 5; per-layer timing uses `inner_loops=1` because the layers are short.

## How to run

```bash
python -m mica run latency-profiling --experiment layer-profile
```

Runtime is about 2 seconds. Outputs `results/latest.json`, `results/metrics.csv`,
`results/figures/p50-by-layer.png` and
`results/figures/latency-vs-mac-share.png`.

## Results

Measured 2026-12-03, run `20261203T112111Z-7b40bfdd`, desktop, Python 3.14.7,
NumPy 2.5.5. Whole-model P50: **0.193 ms**. Sum of per-layer P50:
**0.165 ms** (ratio 0.857).

| Layer | MACs | MAC share | P50 ms | Latency share |
|---|---:|---:|---:|---:|
| conv1 | 2,880 | 13.3% | 0.0715 | 43.3% |
| relu | 0 | 0% | 0.0036 | 2.2% |
| conv2 | 18,688 | 86.4% | 0.0773 | 46.8% |
| relu | 0 | 0% | 0.0036 | 2.2% |
| global_average_pool | 0 | 0% | 0.0064 | 3.9% |
| classifier | 51 | 0.2% | 0.0028 | 1.7% |

Observations:

- **conv2 has 6.5× the MACs of conv1 but only 8% more median latency**
  (0.0773 vs 0.0715 ms). In this NumPy implementation, im2col construction and
  memory movement dominate, and the two convolutions have the same output
  spatial work per kernel position. MAC count alone would have predicted conv2
  to be about 6.5× slower.
- **The two convolutions account for 90% of measured layer time but 99.8% of
  MACs.** Optimising the classifier or pooling cannot move the total much.
- **Small layers sit near the timing floor.** Each ReLU costs ~3.6 µs, which is
  only ~18× the 200 ns timer overhead and is strongly affected by Python call
  overhead.
- **The per-layer sum is lower than the whole-model median** (0.857×). Isolated
  layers run on a warm, identical input and avoid the full sequential traversal
  and its Python loop overhead per sample. The ratio is a warning: per-layer
  timings are attribution, not an exact decomposition of end-to-end time.
- **A real optimisation target is im2col and kernel structure, not just the
  largest MAC count.** This motivates Domain 05's kernel experiments and a
  vendor-kernel comparison on hardware.

## Limitations

- **Desktop only.** Python and NumPy overhead dominate; this is not an MCU
  layer profile.
- Isolated repeated calls can benefit from cache reuse that a full inference may
  not.
- The whole model uses `inner_loops=5`; per-layer measurements use
  `inner_loops=1`. The comparison is reported transparently but is not
  perfectly matched.
- ReLU and GAP measurements are close to the timing floor; their shares should be
  read as approximate.
- No backward pass, preprocessing or data movement outside the layers is
  included.
- Results vary with host load and NumPy version.

## References

1. Graham et al., *Layered Performance Analysis*, ACM SIGMETRICS 2005
   (per-layer attribution and its pitfalls).
2. Lai et al., *CMSIS-NN*, arXiv:1801.06601 (im2col and kernel structure on
   Cortex-M).
3. MICA [`docs/benchmark-methodology.md`](../../../docs/benchmark-methodology.md).
