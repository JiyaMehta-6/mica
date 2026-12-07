# Confidence Calibration Before and After Controlled Input Shifts

## Objective

Measure whether a classifier's confidence still matches its accuracy when the
input distribution changes. The reference CNN is evaluated on clean synthetic
images and on four deterministic shifts. Expected calibration error (ECE) and
negative log-likelihood (NLL) are reported before and after two
temperature-scaling strategies:

- one temperature fitted on **clean** validation data and reused everywhere;
- a separate temperature fitted on **shifted** validation data for each
  condition.

The second strategy knows the deployment condition and is an upper bound. The
first is what a team can do when it does not.

## Background

Temperature scaling divides logits by a scalar `T` before the softmax:

```text
p = softmax(logits / T)
```

It changes confidence without changing the predicted class. A temperature above
one softens an overconfident model; a temperature below one sharpens an
underconfident one.

Calibration is usually reported with expected calibration error: bin predictions
by confidence, compare mean confidence with empirical accuracy in each bin, and
weight the gap by bin population. NLL is a proper scoring rule that penalises
both wrong and badly calibrated predictions.

The interesting failure mode is **distribution shift**: accuracy falls, but the
model keeps producing high confidence. A temperature fitted on clean data cannot
know that shift has occurred.

## Method

| Item | Value |
|---|---|
| Model | `image-tiny-cnn`, 1,299 parameters |
| Validation samples | 300 (seed 7) |
| Test samples | 360 (seed 99) |
| Conditions | clean, noise σ=0.6, contrast ×0.5, 4×4 occlusion, 3×3 blur |
| ECE bins | 15 |
| Temperature grid | 0.05 to 20, 400 log-spaced points |
| Objective | validation NLL |
| Seed | 2026 |
| Measurement | desktop |

All shifts are deterministic given the seed. Noise is clipped to `[0, 1]`;
contrast is `(x − 0.5) × 0.5 + 0.5`; occlusion zeroes a central 4×4 square; blur
is a 3×3 box average with edge padding.

## How to run

```bash
python -m mica run robustness-testing --experiment calibration-under-shift
```

Runtime is about a second. Outputs `results/latest.json`, `results/metrics.csv`
and two figures.

## Results

Measured 2026-12-07, run `20261207T102931Z-b1b529f8`, desktop, Python 3.14.7,
NumPy 2.5.5.

### Accuracy and calibration by condition

| Condition | Accuracy | Mean confidence | ECE uncalibrated | ECE clean-fitted T | ECE condition-fitted T | Condition T |
|---|---:|---:|---:|---:|---:|---:|
| Clean | 1.000 | 0.99998 | 0.00002 | **0.00000** | 0.00000 | 0.05 |
| Noise σ=0.6 | 0.808 | 0.899 | 0.098 | 0.191 | 0.060 | 1.76 |
| Contrast ×0.5 | 0.356 | 0.938 | 0.582 | 0.641 | 0.397 | 6.02 |
| Occlusion 4×4 | 0.333 | 0.998 | 0.665 | 0.667 | 0.279 | 20.00 |
| Blur 3×3 | 0.611 | 0.937 | 0.367 | 0.387 | 0.281 | 7.10 |

### Aggregate

| Metric | Value |
|---|---:|
| Clean accuracy | 1.000 |
| Mean shifted accuracy | 0.527 |
| Worst shifted accuracy | 0.333 |
| Mean shifted ECE, uncalibrated | 0.428 |
| Mean shifted ECE, clean-fitted T | 0.472 |
| Mean shifted ECE, condition-fitted T | **0.254** |
| Worst shifted ECE, uncalibrated | 0.665 |
| Worst shifted ECE, condition-fitted T | **0.397** |
| Clean-fitted temperature | 0.050 (grid lower bound) |
| Clean-fitted validation NLL | 0.000 |

Observations:

- **Clean calibration is degenerate.** Clean validation accuracy is 100% and
  confidence is already 0.99998, so NLL decreases monotonically as `T` shrinks.
  The grid returns its lower bound, 0.05, with NLL 0. A perfect validation set
  provides no signal for a meaningful temperature. This is a property of the
  controlled task, and it would not happen with a realistic error rate.
- **The model is catastrophically overconfident under shift.** Occlusion leaves
  accuracy at 0.333 while mean confidence is 0.998; contrast reduction leaves
  0.356 accuracy at 0.938 confidence. Uncalibrated ECE reaches 0.665.
- **A clean-fitted temperature makes shift worse.** It sharpens the model
  (`T < 1`), so mean shifted ECE rises from 0.428 to 0.472. The clean condition
  looks perfect and the shifted conditions get worse — the exact failure a
  shift-blind calibration pipeline produces.
- **A condition-specific temperature helps substantially but is not a fix.**
  Mean ECE falls to 0.254 and the worst case to 0.397, but occlusion still needs
  `T = 20` (the grid maximum) and remains the worst condition. Temperature
  scaling cannot repair predictions that are confidently wrong; it only adjusts
  the confidence attached to them.
- **Accuracy is unchanged by design.** Every temperature column has the same
  accuracy because dividing logits by a positive scalar preserves the argmax.
  Calibration is not an accuracy intervention.
- **Noise is the easiest shift and occlusion the hardest.** Noise both lowers
  confidence and keeps more predictions correct; occlusion preserves confidence
  while destroying accuracy.

## Limitations

- **Synthetic shifts**, not camera noise, real occlusion, motion blur or sensor
  drift. The magnitudes are chosen to produce a readable spread, not calibrated
  to a device.
- One scalar temperature per model. Per-class, per-sample or per-layer
  calibration is not tested.
- Clean validation is saturated at 100% accuracy, which makes the clean-fitted
  temperature hit a grid boundary. A realistic validation set would give a
  non-degenerate value.
- ECE depends on the number and width of bins. NLL is reported alongside it
  because NLL is bin-free.
- Temperature is fitted on validation labels; the condition-fitted variant
  assumes the deployment condition is known and represented in validation data.
- No label shift, no open-set inputs and no OOD detection; Domain 17's
  `ood-detection` experiment covers score-based OOD separation.
- Desktop NumPy inference; no MCU, quantisation or latency interaction.
- Calibration on a 1,299-parameter synthetic model does not transfer
  quantitatively to a real deployed model.

## References

1. Guo, Pleiss, Sun and Weinberger, *On Calibration of Modern Neural Networks*,
   ICML, 2017.
2. Naeini, Cooper and Hauskrecht, *Obtaining Well Calibrated Probabilities
   Using Bayesian Binning*, AAAI, 2015.
3. Gneiting and Raftery, *Strictly Proper Scoring Rules, Prediction, and
   Estimation*, JASA, 2007.
4. MICA [`src/mica/robustness.py`](../../../src/mica/robustness.py)
   (`fit_temperature`, NLL and softmax helpers).
5. MICA [`17-robustness-testing/experiments/noise-sweep`](../noise-sweep/)
   (accuracy and confidence versus noise without calibration).
