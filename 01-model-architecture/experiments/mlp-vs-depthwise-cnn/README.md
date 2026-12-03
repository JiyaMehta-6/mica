# MLP vs Standard CNN vs Depthwise-Separable CNN

## Objective

Train three small classifiers on an identical data split and compare task
accuracy against four cost measures: parameter count, multiply-accumulates
(MACs), weight bytes and estimated peak activation memory. Host inference
latency is recorded as a secondary observation, explicitly labelled desktop.

## Background

For a standard convolution with input channels `C_in`, output channels `C_out`
and a `K × K` kernel over an `H × W` map, the multiplication count per output
element is `C_in · K · K`. Depthwise separable convolution splits this into:

1. a depthwise convolution: one `K × K` filter per channel, `C_in · K · K`
   multiplications for all channels together;
2. a pointwise `1 × 1` convolution: `C_in · C_out` multiplications per spatial
   position.

The ratio of standard to separable multiply work is approximately
`C_out / (1 + C_out)`, before considering how channel widths are chosen. The
separable form trades a larger number of layers for far fewer parameters. It is
the basis of MobileNet-style architectures.

On a microcontroller this usually matters because flash and SRAM are small and
MACs compete for energy. It does **not** guarantee lower latency: depthwise
kernels have low arithmetic intensity and need optimised implementations
(CMSIS-NN, ESP-NN) to use the available cores efficiently.

## Method

| Item | Value |
|---|---|
| Data | `mica.datasets.make_synthetic_images`, 8×8 grayscale, 3 classes, 80/class |
| Split | 75% train / 25% test, deterministic permutation |
| Seed | 2026 |
| Optimiser | Adam, learning rate 0.01, batch size 16, 60 epochs |
| MLP | flatten 64 → dense 32 → ReLU → dense 3 |
| CNN | conv 3×3 (1→8) → ReLU → conv 3×3 (8→16) → ReLU → GAP → dense 3 |
| Depthwise | conv 3×3 (1→8) → ReLU → depthwise 3×3 (8, pad 1) → ReLU → pointwise 1×1 (8→16) → ReLU → GAP → dense 3 |
| Latency | 200 timed single-sample forwards after 20 warm-up calls |

MACs are counted per single inference. One multiply-accumulate is one MAC; bias
additions are counted separately. The activation peak is the maximum
`input_bytes + output_bytes` under sequential liveness with 4-byte tensors and
4-byte alignment. It excludes allocator metadata and operator workspaces.

## How to run

```bash
python -m mica run model-architecture --experiment mlp-vs-depthwise-cnn
```

Dependencies: NumPy and Matplotlib only. Runtime is roughly 10–20 seconds on a
laptop. Outputs:

- `results/latest.json`, `results/runs/<run-id>.json`, `results/metrics.csv`
- `results/figures/accuracy-by-model.png`
- `results/figures/macs-by-model.png`
- `results/figures/desktop-latency-by-model.png`

## Results

Measured 2026-12-03, run `20261203T110251Z-2532d221`.
Environment: Windows 11, Python 3.14.7, NumPy 2.5.5, Intel64 Family 6
Model 158 Stepping 10. **All timings are desktop host measurements; they are not
microcontroller results.**

| Model | Test accuracy | Macro F1 | Parameters | MACs/inference | FP32 weight bytes | Est. peak activations | Host P50 latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| MLP | 0.983 | 0.984 | 2,179 | 2,179 | 8,716 | 512 B | 0.0094 ms |
| Standard CNN | 1.000 | 1.000 | 1,299 | 21,619 | 5,196 | 2,304 B | 0.187 ms |
| Depthwise CNN | 1.000 | 1.000 | 355 | 10,995 | 1,420 | 4,608 B | 0.805 ms |

Observations:

- The depthwise model uses **73% fewer parameters** and **49% fewer MACs** than
  the standard CNN at the same test accuracy. The synthetic task is saturated,
  so this is a cost result, not evidence of an accuracy advantage.
- The depthwise model is **slower on the host** (0.805 ms vs 0.187 ms P50).
  The Python depthwise implementation loops over channels and has low
  arithmetic intensity. MAC count alone does not predict wall-clock latency;
  kernel structure and memory access dominate. This is exactly why vendor
  kernels exist.
- The MLP is the cheapest in MACs but stores more parameters than either CNN.
  Parameter count and compute are different budgets.
- The depthwise model's padded 3×3 layer keeps an 8×8 spatial map, so its
  estimated activation peak is larger despite fewer weights. Memory is a third,
  independent budget.

## Limitations

- The dataset is synthetic and saturated. Accuracy differences near 1.0 are not
  meaningful; the experiment is about cost accounting.
- Latency is Python/NumPy host time. It cannot be compared with Cortex-M
  cycle counts.
- Activation memory is an analytic estimate for a sequential schedule. It
  excludes allocator metadata, im2col buffers and kernel workspaces.
- Only one seed is reported. A full study would repeat training across seeds
  and report mean and spread.
- The depthwise model was not tuned; width choices are illustrative.

## References

1. Howard et al., *MobileNets*, arXiv:1704.04861.
2. Sandler et al., *MobileNetV2*, arXiv:1801.04381.
3. Lai et al., *CMSIS-NN*, arXiv:1801.06601.
4. MICA [`docs/benchmark-methodology.md`](../../../docs/benchmark-methodology.md).
