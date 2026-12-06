# Accuracy and Confidence versus Additive Input Noise

## Objective

Measure how a small image classifier degrades as additive Gaussian noise is
added to its inputs, and whether its confidence tracks that degradation. The
experiment sweeps noise from clean to a level where accuracy approaches the
three-class chance rate.

## Background

A model trained on clean-ish data sees perturbed inputs in deployment. Two
questions matter separately:

- **Does accuracy hold?** The argmax may be robust to a surprising amount of
  noise.
- **Does confidence hold?** A model that stays 88% confident while being 41%
  accurate is dangerous for any downstream accept/reject decision.

The two answers are not the same, and this experiment measures both on the same
images.

## Method

| Item | Value |
|---|---|
| Model | `image-tiny-cnn`, 1,299 parameters |
| Evaluation set | 450 synthetic images (150/class), seed 99 |
| Pixel noise | additive Gaussian, then clipped to [0, 1] |
| Noise sigmas | 0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0 |
| Trials per sigma | 3 |
| Seed | 2026 |

The clean images themselves already contain 0.15 pixel noise from the
generator. The sweep adds noise on top. Three independent draws are averaged
per level. Accuracy is against the true labels of the clean images.

## How to run

```bash
python -m mica run robustness-testing --experiment noise-sweep
```

Runtime is a few seconds. Outputs `results/latest.json`, `results/metrics.csv`
and two figures.

## Results

Measured 2026-12-06, run `20261206T142946Z-5d87c13e`, desktop, Python 3.14.7,
NumPy 2.5.5.

| Sigma | Accuracy | Mean confidence | True-class prob. | Logit margin | Entropy |
|---:|---:|---:|---:|---:|---:|
| 0.00 | 1.000 | 1.0000 | 1.0000 | 13.46 | 0.0002 |
| 0.15 | 1.000 | 0.9998 | 0.9998 | 11.75 | 0.0016 |
| 0.30 | 0.990 | 0.9882 | 0.9841 | 8.84 | 0.036 |
| 0.50 | 0.901 | 0.9358 | 0.8796 | 5.64 | 0.169 |
| 0.75 | 0.683 | 0.8899 | 0.6670 | 4.30 | 0.274 |
| 1.00 | 0.559 | 0.8685 | 0.5539 | 3.82 | 0.324 |
| 2.00 | 0.412 | 0.8764 | 0.4085 | 3.91 | 0.310 |

| Metric | Value |
|---|---:|
| Clean accuracy | 1.000 |
| First sigma below 90% accuracy | 0.75 |
| First sigma below 50% accuracy | 1.25 |
| Accuracy at sigma 0.5 | 0.9015 |
| Accuracy at sigma 1.0 | 0.5593 |
| Accuracy at sigma 2.0 | 0.4119 |
| Confidence at sigma 1.0 | 0.8685 |
| Confidence at sigma 2.0 | 0.8764 |
| Accuracy drop at sigma 1.0 | 0.4407 |

Observations:

- **Accuracy is flat, then falls fast.** It is still 100% at sigma 0.15 and
  99.0% at 0.3, but drops to 68.3% at 0.75 and 55.9% at 1.0. The 90% level is
  crossed between 0.5 and 0.75, and 50% between 1.0 and 1.25. The three-class
  chance rate is 33.3%, and the sweep reaches 41.2% at sigma 2.0.
- **Confidence falls much more slowly than accuracy.** At sigma 2.0 accuracy is
  41.2% but mean top-class confidence is still **87.6%**. True-class probability
  falls to 40.9%, close to accuracy, so the model is confidently wrong: it
  spreads probability across the wrong classes rather than expressing doubt.
- **The logit margin collapses and then plateaus.** It falls from 13.5 to about
  3.8 by sigma 1.0 and stays near 3.9. A margin near 4 is large enough to keep
  softmax confidence high even when the ranking is wrong.
- **Entropy peaks near sigma 1.25.** It rises from 0.0002 to about 0.33 nats and
  slightly falls at 2.0 as the model becomes confidently wrong again. Entropy
  is a better uncertainty signal than confidence here, but still not calibrated.
- **The noise levels are large in pixel units.** Sigma 1.0 on a [0, 1] image is
  a standard deviation equal to the full signal range; sigma 2.0 is extreme.
  The model's tolerance to sigma 0.15 is the practically relevant region.
- **A clean 100% is a property of this easy task.** Three well-separated
  synthetic patterns do not stress the decision boundary the way real classes
  would.

## Limitations

- **Synthetic pixel noise, not sensor noise.** No optics, exposure, colour
  pipeline, compression, motion blur or MCU capture path. Additive Gaussian
  noise is not a model of a real camera.
- The clean images already contain 0.15 generator noise; the reported sigma is
  the *additional* noise, not the total.
- One tiny model on one easy three-class task. The thresholds do not transfer.
- Confidence is the raw softmax of an uncalibrated model. No temperature
  scaling, ensembling or calibration set is used.
- Accuracy is measured against clean-image labels, so a visually ambiguous
  noisy image still counts as an error if the argmax changes.
- Three trials per level; the per-level standard deviation is small but the
  curve is not a confidence band over models or datasets.
- No adversarial noise, blur, occlusion or correlated corruption; those are
  different failure modes.
- Desktop only.

## References

1. Hendrycks and Dietterich, *Benchmarking Neural Network Robustness to Common
   Corruptions and Perturbations*, ICLR 2019.
2. Guo et al., *On Calibration of Modern Neural Networks*, ICML 2017.
3. MICA [`src/mica/robustness.py`](../../../src/mica/robustness.py) (softmax,
   confidence and entropy helpers).
4. MICA [`17-robustness-testing/experiments/ood-detection`](../ood-detection/)
   (the same confidence problem on out-of-distribution inputs).
