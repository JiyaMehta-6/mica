# Noise Floor and Drift Estimation with Spikes

## Objective

Estimate a linear drift and a noise floor from a synthetic sensor signal that
contains occasional large spikes. Compare ordinary least squares with the
Theil-Sen estimator for drift, and the standard deviation with the median
absolute deviation for noise. Then detect the spikes against a robust sigma.

## Background

A naive characterisation computes the mean and standard deviation of the raw
signal. That conflates three things:

- the trend, which inflates the spread,
- the noise, which is what we want,
- rare outliers, which dominate squared-error statistics.

Two robust alternatives are used here:

- **Theil-Sen drift**: the median of the slopes between all sample pairs. It
  tolerates up to roughly 29% outliers before breaking down.
- **MAD noise**: `1.4826 · median(|x - median(x)|)`, a consistent Gaussian
  standard-deviation estimate that is not driven by a few large residuals.

Spikes are then flagged where the detrended residual exceeds a chosen multiple of
the robust sigma. This is a simple outlier gate, not a full fault detector.

## Method

| Item | Value |
|---|---|
| Samples | 2,000 |
| Sample period | 10 ms |
| Baseline | 1.0 |
| True drift | 0.002 per sample (0.2 per second) |
| True noise | 0.05 Gaussian |
| Spikes | 1% of samples, ±1.0 amplitude |
| Spike threshold | 5 robust sigma |
| Seed | 2026 |

The true coefficients are known because the signal is generated. That allows the
estimator errors to be reported directly, which a real characterisation cannot
do. The point is to show which estimator survives the outliers, not to claim a
particular sensor's noise.

## How to run

```bash
python -m mica run sensor-acquisition --experiment noise-characterization
```

Runtime is a few seconds. Outputs `results/latest.json`, `results/metrics.csv`,
`results/figures/raw-and-trends.png` and
`results/figures/detrended-residuals.png`.

## Results

Measured 2026-12-04, run `20261204T111049Z-06cd79e0`, simulated hardware,
Python 3.14.7, NumPy 2.5.5.

### Noise estimates

| Estimator | Estimate | Error vs true 0.05 |
|---|---:|---:|
| Raw standard deviation, no detrending | 1.1543 | 22.1× too high |
| Standard deviation after Theil-Sen detrending | 0.09887 | 1.98× too high |
| MAD after Theil-Sen detrending | 0.05202 | 4.05% high |

### Drift estimates

| Estimator | Drift per sample | Absolute error |
|---|---:|---:|
| True | 0.002000 | — |
| Ordinary least squares | 0.001992 | 8.04e-6 |
| Theil-Sen | 0.001995 | 5.30e-6 |

### Spike detection

| Injected | Detected | Precision | Recall |
|---:|---:|---:|---:|
| 15 | 15 | 1.000 | 1.000 |

Observations:

- **The raw standard deviation is useless as a noise estimate here.** It reports
  1.154 because it includes the linear trend and the spikes. That is 23× the
  injected noise. Detrending alone is not enough: the detrended standard
  deviation is still 0.0989, about twice the true value, because 15 spikes carry
  a large share of the squared error.
- **MAD recovers the noise floor to 4%.** The robust estimate is 0.0520 against
  a true 0.05. The residual error is sampling variation plus the small bias from
  the spikes that remain inside the median window.
- **Least squares survives this spike rate for drift.** OLS error is 8.0e-6 per
  sample, slightly worse than Theil-Sen's 5.3e-6 but not catastrophic. The
  spikes are symmetric and only 0.75% of samples, so their leverage on a slope
  fit is limited. A higher spike rate or one-sided spikes would change this.
- **Theil-Sen is more accurate but much more expensive.** It evaluates all
  pairwise slopes, which is O(n²): about two million pairs for 2,000 samples.
  This is a reference estimator, not a streaming implementation.
- **A 5-sigma gate finds all 15 spikes with no false positives on this seed.**
  That is a clean result for a well-separated, symmetric spike model. Real
  outliers can be smaller than the gate or clustered, and a fixed threshold will
  trade precision against recall.
- **Precision and recall of 1.0 is not a general detector result.** It is one
  seeded realisation with spikes far outside the noise band. The experiment
  reports it as a controlled check, not as a field detection rate.

## Limitations

- **Synthetic stationary model.** Baseline, drift and noise are constant by
  construction. Real sensors add 1/f noise, temperature-dependent drift,
  hysteresis and non-Gaussian outliers.
- Spikes are independent, symmetric and large (±1.0 against 0.05 noise). Smaller
  or one-sided spikes would be harder to separate.
- Theil-Sen is O(n²) and not suitable for a 2,000-sample-per-second stream on an
  MCU. A real implementation would use a windowed median, a recursive robust
  filter or a trimmed fit.
- The 5-sigma threshold is fixed in advance, not tuned on the data. That avoids
  optimistic threshold selection but is not an adaptive detector.
- No confidence intervals are reported for the estimates.
- Simulation only; no specific sensor or board was measured.

## References

1. Theil, *A Rank-Invariant Method of Linear and Polynomial Regression
   Analysis*, 1950; Sen, *Estimates of the Regression Coefficient Based on
   Kendall's Tau*, JASA 1968.
2. Rousseeuw and Leroy, *Robust Regression and Outlier Detection*, Wiley 1987.
3. MICA [`src/mica/acquisition.py`](../../../src/mica/acquisition.py) (robust
   drift, noise and spike helpers).
4. MICA [`17-robustness-testing`](../../../17-robustness-testing/) (planned
   noise, missing-data and out-of-distribution experiments).
