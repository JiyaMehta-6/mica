# Out-of-Distribution Detection with Confidence and Energy Scores

## Objective

Test whether simple output scores can separate in-distribution images from
inputs the model was never trained on. Four kinds of out-of-distribution (OOD)
input are compared against three scores, using AUROC and the true-positive rate
at a fixed 5% false-positive rate.

## Background

A classifier produces logits for its known classes whatever it is shown. A
useful OOD score should be low for known inputs and high for unknown ones. Three
common choices are:

- **max softmax** — the largest predicted probability. It is the default, and
  it is known to be overconfident on unfamiliar inputs.
- **max logit** — the largest raw output, which avoids the softmax squashing.
- **energy** — `−T · logsumexp(logits / T)`. Higher energy means the input lies
  farther from the logit manifold the model learned.

For a fair comparison every score is oriented so that higher means *more* OOD:
the confidence and max-logit scores are negated before AUROC.

The OOD sets are deliberately varied. Uniform noise and heavily noised images
are far from the training manifold; inverted images and checkerboards are
structured and can still excite confident logits.

## Method

| Item | Value |
|---|---|
| Model | `image-tiny-cnn`, 1,299 parameters |
| In-distribution set | 450 synthetic images (150/class), seed 99 |
| OOD samples per type | 450 |
| OOD types | uniform U(0,1), inverted (1−x), checkerboard, N(0,1.5) noise |
| Scores | energy, max softmax (inverted), max logit (inverted) |
| Energy temperature | 1.0 |
| False-positive rate | 5% |
| OOD seed | 1234 |

The threshold for each score is the 95th percentile of its in-distribution
values, rounded up to a sample so the measured false-positive rate does not
exceed 5%. It is 4.89% rather than exactly 5%.

## How to run

```bash
python -m mica run robustness-testing --experiment ood-detection
```

Runtime is a few seconds. Outputs `results/latest.json`, `results/metrics.csv`
and one grouped bar chart.

## Results

Measured 2026-12-06, run `20261206T143155Z-bc505fff`, desktop, Python 3.14.7,
NumPy 2.5.5.

| OOD type | Energy AUROC | Max softmax AUROC | Max logit AUROC | Energy TPR @ 5% FPR |
|---|---:|---:|---:|---:|
| Uniform noise | **0.968** | 0.943 | 0.968 | 0.804 |
| Inverted images | 0.600 | 0.490 | 0.600 | 0.187 |
| Checkerboard | 0.551 | **0.342** | 0.551 | 0.000 |
| Heavy noise (σ 1.5) | **0.994** | 0.994 | 0.994 | 0.960 |
| Pooled | **0.778** | 0.692 | 0.778 | 0.488 |

Confidence TPR at 5% FPR: uniform 0.733, inverted 0.176, checker 0.000, heavy
noise 0.962, pooled 0.468.

| Metric | In-distribution | Pooled OOD |
|---|---:|---:|
| Mean confidence | 0.99998 | 0.9581 |
| Mean energy | −8.292 | −5.188 |

Observations:

- **Energy works on noise-like OOD and fails on structured OOD.** It reaches
  0.968 on uniform noise and 0.994 on heavy noise, but only 0.600 on inverted
  images and 0.551 on checkerboards. Unfamiliar-looking patterns can still sit
  near the logit manifold.
- **Max softmax is worse and can be anti-correlated.** On checkerboards its
  AUROC is **0.342**, below chance: the checkerboard is *more* confident than
  in-distribution data. Its mean confidence is 0.9999989, essentially maximal.
  A confidence threshold would accept every checkerboard.
- **Inverted images fool both families.** Energy AUROC is 0.600 and confidence
  0.490, both close to random. Inverting a pattern preserves much of its
  spatial structure, so the model still finds familiar evidence.
- **The pooled numbers hide the split.** Energy's 0.778 pooled AUROC is a
  mixture of near-perfect noise detection and near-chance structured detection.
  Reporting only the pooled value would overstate the detector.
- **The operating point is weak.** At a 5% false-positive rate, energy catches
  only **48.8%** of pooled OOD inputs and confidence 46.9%. Half the OOD traffic
  gets through at a threshold that still rejects 5% of valid inputs.
- **Energy and max logit are nearly identical here.** With three classes the
  log-sum-exp is dominated by the largest logit, so the two scores rank almost
  the same inputs. They would diverge for a model with many classes and a
  flatter logit distribution.
- **Confidence is not calibrated for rejection.** In-distribution confidence is
  pinned near 1.0 and pooled OOD confidence is still 0.958. A 0.9 threshold
  rejects almost nothing. Temperature scaling or a dedicated OOD method would be
  needed for a deployable decision.

## Limitations

- **Synthetic OOD only.** The four sets are hand-built. No real near-OOD
  dataset, no corrupted-but-in-class data and no open-set training.
- One 1,299-parameter model on three easy synthetic classes. The scores and
  thresholds do not transfer.
- AUROC measures ranking, not calibration. A high AUROC does not give a usable
  threshold; the TPR-at-FPR column is closer to an operating point but still
  depends on the chosen FPR.
- Energy uses temperature 1.0. Temperature, input preprocessing (ODIN) and
  feature-space methods (Mahalanobis) are not tested.
- The in-distribution and OOD sets have equal size per type, which is convenient
  for AUROC but not representative of deployment prevalence.
- Only 450 samples per set; the AUROC has visible sampling noise.
- No ensembles, no Bayesian approximation, no reconstruction error.
- The model is not trained with an OOD objective, so this measures post-hoc
  scoring only.
- Desktop only.

## References

1. Hendrycks and Gimpel, *A Baseline for Detecting Misclassified and
   Out-of-Distribution Examples in Neural Networks*, ICLR 2017.
2. Liu et al., *Energy-based Out-of-distribution Detection*, NeurIPS 2020.
3. Hsu et al., *Generalized ODIN: Detecting Out-of-distribution Image without
   Training*, ICML 2020.
4. MICA [`src/mica/robustness.py`](../../../src/mica/robustness.py) (softmax,
   energy, AUROC and TPR-at-FPR helpers).
5. MICA [`17-robustness-testing/experiments/noise-sweep`](../noise-sweep/)
   (confidence under additive noise).
