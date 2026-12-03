# INT8 Post-Training Quantisation

## Objective

Quantise the shared reference CNN after training and quantify two different
effects: task accuracy and numerical drift in the logits. The experiment
isolates per-tensor versus per-channel weight scales and weight-only versus
full activation quantisation.

## Background

Post-training quantisation (PTQ) converts a trained float model to low
precision using a calibration set to estimate activation ranges. Weights are
available ahead of time and can use per-channel scales; activations are
observed at runtime, so per-tensor scales are the common microcontroller
choice.

Fake quantisation evaluates `dequantize(quantize(x))` before float arithmetic.
It captures the numerical error but not the speed or memory behaviour of an
integer kernel. Accuracy is the task-level result; logit error reveals drift
that the argmax can hide.

## Method

| Item | Value |
|---|---|
| Model | `image-tiny-cnn` (1,299 parameters, 21,619 MACs) |
| Data | Synthetic 8×8 images, 240 total, deterministic 75/25 split |
| Calibration | First 40 training samples |
| Evaluation | 60 held-out samples |
| Weight schemes | Per-tensor symmetric, per-channel symmetric |
| Activation scheme | Symmetric per-tensor from calibration min/max |
| Bits | INT8; exploratory INT4 |
| Seed | 2026 |

Schemes:

1. FP32 reference;
2. INT8 weights, per-tensor;
3. INT8 weights, per-channel;
4. INT8 weights + activations, per-tensor;
5. INT8 weights + activations, per-channel;
6. INT4 weights + activations, per-channel.

The bias is not quantised in this simulation, and the forward pass uses float
arithmetic after dequantisation.

## How to run

```bash
python -m mica run quantization --experiment int8-ptq
```

Runtime is under a second. Outputs include `results/latest.json`,
`results/metrics.csv`, `results/figures/accuracy-by-scheme.png` and
`results/figures/logit-mae-by-scheme.png`.

## Results

Measured 2026-12-03, run `20261203T110724Z-241ebf90`, desktop, Python 3.14.7,
NumPy 2.5.5. Reference model SHA-256:
`c8c0bfc2f6c48024…`.

| Scheme | Accuracy | Δ accuracy | Logit MAE | Logit cosine | Weight MAE | Weight bytes |
|---|---:|---:|---:|---:|---:|---:|
| FP32 | 1.000 | — | 0 | 1.000000 | — | 5,196 |
| INT8 weights, per-tensor | 1.000 | 0 | 0.0721 | 0.999937 | 0.003073 | 1,299 |
| INT8 weights, per-channel | 1.000 | 0 | 0.0338 | 0.999984 | 0.001705 | 1,299 |
| INT8 full, per-tensor | 1.000 | 0 | 0.0947 | 0.999884 | 0.003073 | 1,299 |
| INT8 full, per-channel | 1.000 | 0 | 0.0592 | 0.999952 | 0.001705 | 1,299 |
| INT4 full, per-channel | 1.000 | 0 | 0.4373 | 0.997291 | 0.031194 | 650 |

Observations:

- **Accuracy hides quantisation drift on this task.** Every scheme preserves
  the argmax for all 60 test samples, including INT4, while logit MAE varies by
  more than 7× between the best and worst 8-bit schemes. A saturated synthetic
  task is a weak accuracy test; numeric error is the more informative signal.
- Per-channel weight scales reduce mean weight MAE by 44.5% and halve logit MAE
  for weight-only quantisation (0.0721 → 0.0338).
- Adding activation quantisation roughly doubles the logit error at INT8
  (0.0721 → 0.0947 per-tensor; 0.0338 → 0.0592 per-channel). Activations are
  the larger source of drift for this model.
- INT4 weights plus activations keep accuracy but introduce 0.437 logit MAE.
  That may be acceptable for a 3-class saturated task and unacceptable for
  regression or safety-critical thresholds. The task decides.
- The 8-bit weight storage estimate is 1,299 bytes versus 5,196 bytes FP32; the
  4-bit estimate is 650 bytes. Scale and metadata overhead are not included.

## Limitations

- **Fake quantisation only.** There is no integer kernel, no accumulator
  overflow, no per-channel activation quantisation and no measured latency.
- The synthetic task is saturated. Accuracy results do not extrapolate to real
  datasets; see Domain 17 for a harder robustness setting.
- Calibration uses only 40 training samples and no outlier handling.
- Bias is kept in float, which flatters the full-integer result.
- INT4 is packed only in the byte estimate; the forward pass uses the same
  quantise/dequantise path.
- A single seed is reported. Repeat across seeds before drawing fine-grained
  conclusions.

## References

1. Jacob et al., arXiv:1712.05877.
2. Krishnamoorthi, arXiv:1806.08342.
3. Nagel et al., arXiv:2106.08295.
4. MICA [`docs/benchmark-methodology.md`](../../../docs/benchmark-methodology.md).
