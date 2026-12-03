# 03 — Quantization & Numerical Representation

## Scope

Reducing numerical precision while preserving useful behaviour: FP16, INT8 and
INT4 representations, post-training quantisation, calibration and the error
introduced at each stage. A from-scratch affine implementation makes the
arithmetic inspectable rather than hidden behind a framework flag.

## Questions

- How much error does symmetric per-tensor INT8 introduce on weights and
  activations of a small CNN?
- When is per-channel weight quantisation materially better than per-tensor?
- How does calibration-set choice affect activation ranges?
- What accuracy is retained after full-integer quantisation, and where does it
  fail?

## Planned experiments

| Experiment | Purpose | Kind |
|---|---|---|
| `affine-quantization` | Implement asymmetric affine quantisation from scratch; verify round-trip bounds, saturation and zero-point handling | Desktop |
| `int8-ptq` | Quantise the reference CNN; compare per-tensor vs per-channel weights, accuracy and error | Desktop |
| `calibration-sweep` | Measure activation-range sensitivity to calibration sample size and outliers | Desktop |
| `qat-comparison` | Optional quantisation-aware training comparison when TensorFlow is installed | Desktop |

## Measurement notes

Report task accuracy plus numerical error (MAE, relative error, cosine
similarity) and the exact quantisation scheme. INT4 results are experimental and
state the packing and kernel assumptions. No quantised latency is claimed
without a runtime measurement.

## Status

**Planned.** Scope documented; implementation follows the foundation release.
