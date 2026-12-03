# Regression Runner

## Objective

Compare candidate model and preprocessing variants against a baseline using a
documented policy, and emit a report that states exactly why each candidate
passed or failed. The candidates are real transformations, not fabricated
metrics: weight rounding, symmetric INT8 fake quantisation, input quantisation,
a single-weight perturbation and an intentionally broken convolution.

## Background

A regression run needs a baseline artifact, a fixed evaluation set and a policy
with explicit tolerances. Four checks are used here because they fail in
different ways:

| Check | Catches | Misses |
|---|---|---|
| Accuracy | real decision loss | small logit drift below the decision boundary |
| Prediction agreement | changed labels | confidence changes that keep the label |
| Max absolute logit difference | numerical drift | a systematically wrong but small output |
| Model checksum | any weight change | intended retraining unless the baseline is updated |

The checksum is an identity gate: it rejects every unreviewed weight change,
even one whose output deviation is below tolerance. The numerical gates accept
kernel reordering that produces harmless last-bit differences. A regression
policy needs both, and the report must say which gate fired.

## Method

| Item | Value |
|---|---|
| Model | `image-tiny-cnn` |
| Dataset | `make_synthetic_images`, 40 per class, 3 classes, noise 0.5 |
| Samples | 120 |
| Seed | 2026 (test data seed 2027) |
| Policy: accuracy drop | ≤ 0.01 |
| Policy: max abs logit diff | ≤ 0.05 |
| Policy: prediction agreement | ≥ 0.98 |
| Policy: checksum | required |
| Candidates | 7 |

The noisier test set (`noise=0.5` instead of the generator default) keeps the
baseline below perfect accuracy, so an accuracy regression can actually appear.
The model checksum is a stable digest of the state-dict arrays, not of the file
container.

Candidates:

1. `baseline` — unmodified model, unchanged inputs.
2. `weights-round-3dp` — round every weight and bias to three decimals.
3. `weights-round-1dp` — round to one decimal.
4. `weights-int8` — per-tensor symmetric INT8 fake quantisation and
   dequantisation.
5. `input-4bit` — quantise inputs to 16 levels over [0, 1].
6. `one-weight-1e-3` — add `1e-3` to one float32 weight.
7. `zero-conv2` — zero every conv2 weight and bias; a deliberately broken
   candidate used to prove the runner detects a real degradation.

## How to run

```bash
python -m mica run functional-testing --experiment regression-runner
```

Runtime is under a second. Outputs `results/latest.json`,
`results/metrics.csv`, `results/artifacts/regression-report.md`,
`results/artifacts/regression-report.csv` and two figures.

## Results

Measured 2026-12-03, run `20261203T112653Z-18ed02c8`, desktop, Python 3.14.7.
Baseline accuracy: **0.9583** (115/120).

| Candidate | Accuracy | Drop | Agreement | Max logit diff | Checksum | Result |
|---|---:|---:|---:|---:|---|---|
| baseline | 0.9583 | 0.0000 | 1.0000 | 0.000000 | match | pass |
| weights-round-3dp | 0.9583 | 0.0000 | 1.0000 | 0.012645 | changed | FAIL |
| weights-round-1dp | 0.9500 | 0.0083 | 0.9917 | 1.134768 | changed | FAIL |
| weights-int8 | 0.9583 | 0.0000 | 1.0000 | 0.220567 | changed | FAIL |
| input-4bit | 0.9583 | 0.0000 | 1.0000 | 0.330405 | match | FAIL |
| one-weight-1e-3 | 0.9583 | 0.0000 | 1.0000 | 0.001762 | changed | FAIL |
| zero-conv2 | 0.3333 | 0.6250 | 0.3250 | 9.235456 | changed | FAIL |

Only the baseline passes. The report records the reason for every failure, for
example:

```text
weights-round-1dp: max logit diff 1.1348 > 0.0500; model checksum changed
input-4bit:        max logit diff 0.3304 > 0.0500
one-weight-1e-3:   model checksum changed
zero-conv2:        accuracy drop 0.6250 > 0.0100; max logit diff 9.2355 > 0.0500;
                   agreement 0.3250 < 0.9800; model checksum changed
```

Observations:

- **Accuracy alone is nearly blind here.** Six of seven candidates keep the
  baseline accuracy, including INT8 weights and 4-bit inputs, yet several move
  logits by more than six times the tolerance. Only `zero-conv2` is caught by
  accuracy.
- **Prediction agreement is also coarse.** `weights-round-1dp` changes one
  prediction in 120 (agreement 0.9917), which still passes the 0.98 gate; its
  logit drift is what marks it as a real numerical change.
- **The checksum is the strictest gate.** `weights-round-3dp` and
  `one-weight-1e-3` produce max logit changes of 0.013 and 0.0018, both inside
  tolerance, but both are rejected because the artifact changed. That is
  correct for an unreviewed deployment artifact, and it explains why checksum
  failures must be reported separately from numerical failures.
- **`input-4bit` keeps the model checksum** because only the pipeline changed;
  it fails on logit deviation. This is the case a checksum cannot catch.
- **The deliberately broken candidate fails every gate**, which validates that
  the runner is not vacuously passing everything.
- **A regression report needs per-gate reasons.** "FAIL" without the gate and
  threshold would force a reviewer to guess whether the model, the data or the
  policy is responsible.

## Limitations

- **Desktop software regression only.** No firmware, compiler, board or
  instruction-set behaviour is exercised.
- The synthetic test set is easy and small (120 samples); absolute accuracy is
  not a meaningful generalisation estimate.
- The transformations are plausible but not exhaustive. A real pipeline should
  add preprocessing, feature extraction, postprocessing and serialisation
  candidates.
- Policy thresholds are illustrative. They must be derived from the
  application's error budget, not copied from this experiment.
- A checksum does not establish behavioural equivalence, and a tolerance does
  not establish identity. Both are reported because neither is sufficient.
- One seed is used for the baseline evaluation; repeated splits would show how
  much of the accuracy difference is sampling noise.

## References

1. Breck et al., *The ML Test Score: A Rubric for ML Production Readiness and
   Technical Debt Reduction*, IEEE Big Data 2017 (model regression and
   freshness tests).
2. Sculley et al., *Hidden Technical Debt in Machine Learning Systems*, NeurIPS
   2015 (pipeline changes and configuration debt).
3. MICA [`src/mica/testing.py`](../../../src/mica/testing.py) (digests and
   golden helpers).
4. MICA [`docs/benchmark-methodology.md`](../../../docs/benchmark-methodology.md)
   (tolerances and measurement labels).
