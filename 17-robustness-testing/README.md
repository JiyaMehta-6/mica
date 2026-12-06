# 17 — Robustness Testing

## Scope

A model that passes a clean test can fail when inputs are noisy, incomplete or
simply not from the training distribution. This domain measures three failure
modes on the committed reference CNN:

- additive input noise, and whether confidence tracks accuracy;
- missing pixels, rows and blocks, with zero versus mean filling;
- out-of-distribution detection using confidence, max logit and energy scores.

All three are `desktop` experiments on synthetic data. They establish behaviour
of this model and this data generator, not a hardware or field-robustness claim.

## Questions

- How much additive noise does accuracy tolerate, and does confidence degrade
  at the same rate?
- Does the fill strategy matter when input values are missing, and does the
  corruption pattern matter more than the raw missing fraction?
- Can simple output scores separate unseen inputs from known ones, and where do
  they fail?

## Experiments

| Experiment | Purpose | Kind | Status |
|---|---|---|---|
| [`noise-sweep`](experiments/noise-sweep/) | Accuracy, confidence and margin versus Gaussian pixel noise | Desktop | Implemented |
| [`missing-data`](experiments/missing-data/) | Random pixels, whole rows and blocks; zero vs mean fill | Desktop | Implemented |
| [`ood-detection`](experiments/ood-detection/) | AUROC and TPR-at-FPR for confidence, max logit and energy scores | Desktop | Implemented |

Shared helpers live in [`src/mica/robustness.py`](../../src/mica/robustness.py):
softmax, log-sum-exp, energy, entropy, AUROC with tie handling,
TPR-at-fixed-FPR, deterministic missing masks and fill strategies.

## Measured summary

Run on 2026-12-06, Python 3.14.7, NumPy 2.5.5, all `desktop`.

**Noise sweep** (`20261206T142946Z-5d87c13e`): accuracy stays at 100% through
sigma 0.15 and 99.0% at 0.3, crosses 90% between 0.5 and 0.75, and 50% between
1.0 and 1.25. At sigma 2.0 accuracy is **41.2%** while mean top-class confidence
is still **87.6%** and true-class probability is 40.9%. The logit margin falls
from 13.46 to about 3.9 and then plateaus, which is why confidence stays high
after the ranking is mostly wrong.

**Missing data** (`20261206T142948Z-9deed0f4`): at 50% random pixels, mean fill
reaches **77.1%** accuracy against **38.0%** for zero fill, a 39.1-point gain.
For 50% whole rows the numbers are 82.4% versus 52.4%. A 14.1% square block is
harsher than 10% random pixels: zero fill scores 83.1% for the block against
95.3% for scattered loss, and mean fill raises the block to 98.9%. At 80–90%
zero-filled pixels every configuration collapses to the 33.3% chance rate while
confidence rises to **99.99%**.

**OOD detection** (`20261206T143155Z-bc505fff`): energy scores reach **0.968**
AUROC on uniform noise and **0.994** on heavily noised images, but only 0.600
on inverted images and 0.551 on checkerboards. Max softmax is worse, with a
**0.342** AUROC on checkerboards — below chance, because the checkerboard is
more confident than in-distribution data. Pooled energy AUROC is 0.778, but at
a 5% false-positive rate it catches only 48.8% of OOD inputs.

## What the experiments establish

- Accuracy and confidence degrade at different rates. A model can be 41%
  accurate and 88% confident, so confidence alone is not a safe accept/reject
  signal.
- Missing-data handling is not a detail. Zero fill injects a black pattern and
  can fall to chance; per-sample mean fill preserves enough DC level to keep
  most of the accuracy through moderate missingness.
- The missing pattern matters as much as the fraction. A contiguous block
  destroys a local feature that scattered missing pixels leave recoverable.
- Confidence can be anti-correlated with OOD-ness on structured inputs.
  Checkerboards receive near-maximal confidence.
- Energy is a better ranking score than confidence for noise-like OOD, but it
  is close to random for structured OOD that stays near the logit manifold.
- Pooled AUROC hides the split between easy and hard OOD types; an operating
  point (TPR at fixed FPR) is more honest than a single pooled number.
- Degenerate inputs can produce near-1.0 confidence at chance accuracy, so a
  deployment needs an input-validity check in addition to a model score.

## Important limits

- **Synthetic data and one tiny model.** 1,299 parameters, three easy classes,
  one generator. Thresholds and AUROCs do not transfer to other models or real
  data.
- Noise is additive Gaussian on pixels, not sensor noise: no optics, exposure,
  compression, motion blur or MCU capture path.
- Missingness is synthetic and independent of image content; no stuck pixels,
  dead rows, lens blockage or correlated faults.
- Only zero and mean fill. No median, inpainting, masked convolution or learned
  imputation.
- OOD sets are hand-built. No real near-OOD data, no open-set training.
- Energy uses temperature 1; no ODIN, Mahalanobis, ensemble or Bayesian method.
- AUROC is a ranking metric, not calibration. TPR-at-FPR depends on the chosen
  FPR and is still an estimate from 450 samples.
- Confidence is the raw softmax of an uncalibrated model.
- All results are desktop; no embedded deployment or hardware was used.

## Status

**Implemented (desktop).** Three experiments with committed results, figures
and regression tests. Sensor-noise robustness, real missing-data faults and
field OOD monitoring remain hardware-phase work.
