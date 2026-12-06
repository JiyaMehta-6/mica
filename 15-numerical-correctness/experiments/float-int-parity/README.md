# Float versus Int8 Fake-Quantised Forward Pass

## Objective

Quantise the committed reference CNN to int8 and ask two questions: how much
numerical error does each layer add, and does the argmax decision change? Then
measure a genuinely integer dense layer separately, so quantisation error is
not confused with integer-kernel performance.

## Background

Fake quantisation keeps float arithmetic but rounds weights and activations
through an int8 grid:

```
q = round(x / scale) + zero_point
x̂ = (q − zero_point) · scale
```

If the scale is chosen from the observed range, the rounding error is bounded
by half a step. Errors accumulate through layers, but a classifier can absorb
substantial logit error while keeping the same argmax.

The separate integer path does the real thing: int8 weights and activations,
int32 accumulation, per-output-channel weight scales and a requantising shift.

## Method

| Item | Value |
|---|---|
| Model | `image-tiny-cnn`, 1,299 parameters, 21,099 MACs |
| Weight/activation bits | 8 |
| Weight granularity | Per-tensor symmetric (per-channel disabled) |
| Activation granularity | Per-tensor symmetric, calibrated |
| Calibration set | 360 synthetic images (120/class), seed 7 |
| Evaluation set | 450 synthetic images (150/class), seed 99 |
| Pixel noise | 0.15 |
| Integer dense | Per-output-channel weight scales, int32 accumulation |
| Seed | 2026 |

Calibration ranges are collected by running the calibration set through the
model layer by layer. Each layer input is quantised at its own scale; weights
are quantised once. The evaluation images come from a different seed than
calibration, so the scales are not fitted to the test data.

## How to run

```bash
python -m mica run numerical-correctness --experiment float-int-parity
```

Runtime is a few hundred milliseconds. Outputs `results/latest.json`,
`results/metrics.csv`, a per-layer error bar chart and a logit-error histogram.

## Results

Measured 2026-12-06, run `20261206T142537Z-d3e314b9`, desktop, Python 3.14.7,
NumPy 2.5.5.

| Layer | Output shape | Max abs error | Relative RMSE | SNR (dB) | Cosine |
|---|---|---:|---:|---:|---:|
| conv1 | 450×8×6×6 | 0.0331 | 0.635% | 43.95 | 0.99998 |
| relu | 450×8×6×6 | 0.0497 | 1.018% | 39.85 | 0.99995 |
| conv2 | 450×16×4×4 | 0.3326 | 1.316% | 37.62 | 0.99992 |
| relu | 450×16×4×4 | 0.3363 | 1.393% | 37.12 | 0.99991 |
| global_average_pool | 450×16 | 0.2211 | 0.943% | 40.51 | 0.99996 |
| classifier | 450×3 | 0.3649 | 1.520% | 36.36 | 0.99989 |
| classifier (integer) | 450×3 | 0.1876 | 0.760% | 42.39 | 0.99997 |

| Metric | Value |
|---|---:|
| Float accuracy | 1.000 |
| Int8 fake-quantised accuracy | 1.000 |
| Accuracy drop | 0.000 |
| Argmax agreement | 1.000 |
| Final-logit max abs error | 0.3649 |
| Final-logit relative RMSE | 1.520% |
| Final-logit SNR | 36.36 dB |
| Worst layer | classifier |

Observations:

- **The decision never changed.** 450/450 argmax labels agree and both models
  are 100% accurate on this controlled synthetic task. That is a property of
  the task as much as the quantiser: the classes are well separated.
- **Error grows layer by layer, then partially recovers.** Relative RMSE rises
  from 0.64% at conv1 to 1.52% at the classifier. Global average pooling
  averages 16 spatial values and lowers the relative error to 0.94% before the
  final layer.
- **`max_abs` is largest where activations are largest.** The second ReLU
  reaches 14.6 and has a 0.336 absolute error, but its relative RMSE is only
  1.39%. Absolute logit error is not comparable across layers.
- **The integer dense layer is more accurate than the fake-quantised one.**
  Its relative RMSE is 0.76% against 1.52% for the classifier row. The integer
  path uses per-output-channel weight scales, which fit each class weight
  vector separately, and requantises through int32 rather than rounding the
  input twice.
- **A 36 dB logit SNR is comfortable for this model.** It would be marginal for
  a model whose winning logit margin is much smaller than 0.36. Accuracy parity
  on an easy task is not proof of parity on a hard one.
- **The model is tiny.** At 1,299 parameters and 21,099 MACs it exercises the
  pipeline, not the numerical behaviour of a production network.

## Limitations

- **Fake quantisation, not integer arithmetic.** Weights and activations are
  rounded then dequantised; the arithmetic stays float. Only the classifier row
  uses real integer accumulation, and only for one layer.
- Per-tensor symmetric activations. Per-channel activation scales, asymmetric
  zero points or percentile clipping would change the error.
- Calibration and evaluation use the same synthetic generator. Real images have
  a different range and shift the activation scales.
- 100% task accuracy and 100% argmax agreement on an easy three-class problem
  say little about a hard task. The logit margin distribution is not measured.
- The integer dense path does not fuse requantisation into the next layer, does
  not test overflow at production scale and does not model kernel latency.
- No bias-correction, no quantisation-aware training, no per-channel activation
  scales.
- One model, one seed pair. No confidence intervals.
- Desktop float32/float64 arithmetic; embedded FPUs may differ in the last bit.

## References

1. Jacob et al., *Quantization and Training of Neural Networks for
   Efficient Integer-Arithmetic-Only Inference*, CVPR 2018.
2. Krishnamoorthi, *Quantizing deep convolutional networks for efficient
   inference: A whitepaper*, arXiv:1806.08342, 2018.
3. MICA [`src/mica/numerics.py`](../../../src/mica/numerics.py) (parity and
   integer accumulation helpers).
4. MICA [`src/mica/quantization.py`](../../../src/mica/quantization.py)
   (affine quantisation and integer dense forward).
5. MICA [`shared/reference-models`](../../../shared/reference-models/)
   (model manifest and training script).
