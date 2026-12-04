# Normalisation Parity: Float, Fixed-Point and int8

## Objective

Measure how three input normalisation paths change the tensor the model sees and
the logits it produces:

- float z-score,
- Q1.15 fixed-point z-score with a saturating output range,
- Q1.15 fixed-point z-score with a wider output range,
- float z-score followed by per-tensor int8 affine quantisation.

The raw `[0, 1]` pixel pipeline is included as the accuracy reference. Separating
the raw baseline matters because a training/deployment mismatch can change
accuracy even when the float and fixed-point paths agree with each other.

## Background

Z-score normalisation is

```
z = (x - mean) / std
```

On a microcontroller the division may be replaced by a reciprocal multiply, and
both the input and the result may be fixed-point. Two errors then appear:

1. **Representation error**: `x`, `mean`, `1/std` and `z` are quantised.
2. **Range error**: if `z` exceeds the output format's range, it is clipped.

The second dominates when the calibration statistics are not chosen with the
format range in mind. Here the raw images are in `[0, 1]`, the calibration mean
is 0.3882 and the standard deviation is 0.4340. A pixel at 1.0 therefore gives

```
z = (1.0 - 0.3882) / 0.4340 = 1.41
```

which does not fit in a signed Q1.15 value in `[-1, 1)`. The experiment reports
the consequence rather than hiding it.

The fixed-point path quantises inputs and the mean to Q1.15, stores the
reciprocal of `std · value_scale` in Q8.8, accumulates in int64, rounds with
add-half-then-shift and clips the result. `value_scale = 1` gives a Q1.15 output
range; `value_scale = 2` behaves like Q2.14 and represents `[-2, 2)`.

## Method

| Item | Value |
|---|---|
| Calibration set | 240 synthetic images (80/class), seed 2026 |
| Evaluation set | 120 synthetic images (40/class), seed 777 |
| Model | `image-tiny-cnn`, fixed weights |
| Normalisation | per-dataset z-score |
| Fixed-point | Q1.15 input/mean, Q8.8 reciprocal, int64 product |
| int8 | per-tensor asymmetric affine, then dequantise |
| Seed | 2026 |

All pipelines run through the same float32 model. The fixed-point and int8 paths
quantise the *input representation*; they do not turn the model into an integer
kernel.

## How to run

```bash
python -m mica run input-preprocessing --experiment normalization-parity
```

Runtime is a few seconds. Outputs `results/latest.json`, `results/metrics.csv`,
`results/figures/pipeline-accuracy.png` and `results/figures/logit-drift.png`.

## Results

Measured 2026-12-04, run `20261204T105856Z-bc410c91`, desktop, Python 3.14.7,
NumPy 2.5.5.

| Pipeline | Accuracy | Max logit drift vs float | Input max error | Clipped fraction |
|---|---:|---:|---:|---:|
| raw float `[0, 1]` | 1.000 | 32.21 | — | 0 |
| float z-score | 0.817 | 0.0 | 0.0 | 0 |
| Q1.15, `value_scale=1` | 0.667 | 7.45 | 0.4097 | 32.9% |
| Q1.15, `value_scale=2` | 0.817 | 0.0097 | 3.54e-4 | 0 |
| float z-score + int8 | 0.817 | 0.0531 | 4.52e-3 | 0 |

Prediction agreement with the float z-score pipeline is 85.0% for the saturating
Q1.15 path and 100% for both the scaled Q1.15 and int8 paths.

Observations:

- **Float z-score itself changes accuracy: 1.000 → 0.817.** The model was
  trained on raw pixels in `[0, 1]`, not on standardised pixels. The float
  pipeline is numerically exact and still loses 22 of 120 predictions. Pipeline
  parity is not pipeline correctness: matching the training distribution matters
  more than the arithmetic having low error.
- **A Q1.15 output range is the wrong choice for these z-scores.** 32.9% of
  inputs have `|z| > 1` and are clipped. The maximum input error is 0.410, the
  maximum logit drift is 7.45 and accuracy falls another 15 points to 0.667.
  This is a format-range failure, not a rounding failure.
- **Widening the output range removes almost all of the error.** With
  `value_scale=2`, the maximum input error drops to 3.54e-4 and the logit drift
  to 0.0097. Accuracy and predictions are identical to the float path. The
  remaining error is Q1.15 input quantisation and Q8.8 reciprocal rounding.
- **int8 is coarser but still agrees on every prediction.** Its input error is
  4.52e-3 and logit drift 0.0531, about 5.5× the Q15 scaled drift, because 8 bits
  give 256 levels instead of 65,536. The three classes remain separated.
- **The fixed-point error is deterministic and directional.** Clipping only
  moves large positive or negative z-scores toward zero; it is not random noise,
  so a few saturated pixels can consistently flip a decision.

## Limitations

- **The model remains float32.** Only the input representation is quantised. A
  fully integer network would add weight, activation and accumulator effects.
- The accuracy drop from z-score is caused by a deliberate distribution mismatch.
  The model was not retrained on normalised inputs. A deployment that trains with
  the same normalisation would not be expected to show the same drop.
- The calibration set is the synthetic generator run used to train the reference
  model. It is representative of this toy task only.
- int8 parameters are fitted per tensor to the evaluation tensor, which is
  optimistic. A deployed input quantiser uses fixed parameters from calibration.
- One image size, one model and three synthetic classes. No real camera data.
- `value_scale=2` is a chosen format, not an automatically selected one. A real
  pipeline should derive it from the calibrated range plus a safety margin.
- Q8.8 reciprocal rounding contributes a relative error up to about 0.2%; a
  wider reciprocal format would reduce it.

## References

1. Jacob et al., *Quantization and Training of Neural Networks for Efficient
   Integer-Arithmetic-Only Inference*, CVPR 2018.
2. Arm, *CMSIS-NN documentation*, fixed-point requantisation and saturation.
3. Texas Instruments, *Q15 and Q31 fixed-point arithmetic* application notes.
4. MICA [`src/mica/preprocessing.py`](../../../src/mica/preprocessing.py)
   (float and fixed-point normalisation).
5. MICA [`03-quantization`](../../../03-quantization/) (affine quantisation of
   weights and activations).
