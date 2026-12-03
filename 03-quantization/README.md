# 03 — Quantization & Numerical Representation

## Scope

Reducing numerical precision while preserving useful behaviour: FP16, INT8 and
INT4 representations, post-training quantisation, calibration and the error
introduced at each stage. A from-scratch affine implementation makes the
arithmetic inspectable rather than hidden behind a framework flag.

## Experiments

| Experiment | Purpose | Kind | Status |
|---|---|---|---|
| [`affine-quantization`](experiments/affine-quantization/) | Implement affine quantisation from scratch; verify round-trip bounds, saturation, rounding and per-channel scaling | Desktop | Implemented |
| [`int8-ptq`](experiments/int8-ptq/) | Quantise the reference CNN; compare per-tensor vs per-channel weights, activation quantisation, accuracy and logit drift | Desktop | Implemented |
| `calibration-sweep` | Activation-range sensitivity to calibration size and outliers | Desktop | Planned |
| `qat-comparison` | Quantisation-aware training comparison (requires TensorFlow) | Desktop | Planned |

## Measured summary

From `affine-quantization` (synthetic 16×8 weights with a 12× outlier):

| Scheme | Weight MAE | SNR |
|---|---:|---:|
| INT8 symmetric, per-tensor | 0.001381 | 36.33 dB |
| INT8 asymmetric, per-tensor | 0.001009 | 39.13 dB |
| INT8 symmetric, per-channel | 0.000299 | 46.68 dB |
| INT4 symmetric, per-channel | 0.005777 | 21.14 dB |

Per-channel scaling cuts weight MAE by 78.4% on this distribution. On the
reference CNN, per-channel scales cut logit MAE roughly in half; INT8 full
quantisation still changes the logits by ~0.059 absolute while preserving every
argmax on the held-out split. INT4 preserves task accuracy on the saturated
synthetic task but drifts by ~0.437. See the experiment READMEs for the full
tables.

## Important limits

These experiments use **fake quantisation**: tensors are quantised and
dequantised, then processed in float. They measure numerical behaviour, not
integer-kernel speed, memory traffic or energy. Integer accumulation is
demonstrated in Domain 15. The synthetic task is saturated, so accuracy alone
is a weak signal; logit and weight error are reported alongside it.

## Status

**Implemented (desktop).** Two experiments, committed results, plots and
regression tests. Calibration sensitivity and QAT remain planned; QAT will be
optional because it requires TensorFlow.
