# Measurement Variance, Sample Size and Detectable Differences

## Objective

Quantify how much a benchmark number can move before it means anything. The
experiment measures three independent sources of uncertainty on the desktop
host — tail-sample count, session drift and training-seed noise — and reports
the minimum difference a near-identical comparison can actually resolve.

## Background

A single P99, mean or accuracy is a point estimate. Its uncertainty has several
layers:

- **Sampling error**: a percentile estimated from few samples is unstable,
  especially in the tail. The bootstrap can show this directly.
- **Session drift**: the machine is not stationary. Frequency, scheduling and
  cache state differ between invocations, so a within-session interval can be
  much narrower than the run-to-run spread.
- **Seed noise**: training the same architecture on the same data with a
  different seed produces a different model. If that spread is comparable to
  the effect being measured, the effect is not established.

The minimum detectable difference (MDE) for a two-sample comparison is

```text
MDE ≈ (z_{1−α/2} + z_power) · sqrt(2 · σ² / n)
```

using a normal approximation with α = 0.05 and 80% power
(`z_{0.975} + z_{0.8} ≈ 1.96 + 0.84 = 2.80`). It is a planning number: it says
what sample size is needed to see an effect of a given size, assuming the noise
model is right. Session drift is exactly the assumption that often breaks.

**Everything here is desktop wall-clock.** None of these variance numbers
describe microcontroller timing.

## Method

| Item | Value |
|---|---|
| Model | `TinyCNN`, single 1×1×8×8 float32 inference |
| Data | 240 synthetic 8×8 images, 75/25 split, seed 2026, noise 0.6 |
| Bootstrap | 1,000 resamples, percentile method |
| Sample-count sweep | 25, 50, 100, 200, 400, 800, 1600, 2000 |
| Sessions | 8 independent sessions × 500 samples |
| Paired comparison | 1,000 interleaved iterations, two inputs from the same class |
| Seed sweep | 6 training seeds, 60 epochs, lr 0.01, batch 16 |
| Target effect | 0.05 ms |
| Measurement | desktop |

The paired workload uses two different test images with the same tensor shape, so
the arithmetic is identical and the only difference is data. Timing is
interleaved (A, B, A, B, …) to keep the pair exposed to the same machine state.

## How to run

```bash
python -m mica run latency-profiling --experiment measurement-variance
```

Runtime is about 25 seconds on the desktop host. Outputs `results/latest.json`,
`results/metrics.csv`, `results/runs/<run-id>.json` and three figures.

## Results

Measured 2026-12-07, run `20261207T110553Z-8acaf6b1`, desktop, Python 3.14.7,
NumPy 2.5.5.

### P99 bootstrap interval versus sample count

| Samples | P99 ms | 95% CI | Relative CI width |
|---:|---:|---|---:|
| 25 | 1.3046 | 1.1939 – 1.3325 | 0.1063 |
| 50 | 1.2756 | 1.1902 – 1.3325 | 0.1116 |
| 100 | 1.3336 | 1.2095 – 1.4382 | 0.1715 |
| 200 | 1.2481 | 1.1975 – 1.4382 | 0.1928 |
| 400 | 1.2166 | 1.1862 – 1.3325 | 0.1203 |
| 800 | 1.2160 | 1.1869 – 1.2474 | 0.0497 |
| 1,600 | 1.2409 | 1.2163 – 1.2647 | 0.0390 |
| 2,000 | 1.2336 | 1.2196 – 1.2553 | **0.0289** |

The interval does not shrink monotonically. With 25–200 samples the tail is
represented by one or two extreme observations, so the bootstrap resamples the
same few points and the interval depends on which outliers happened to be
collected. From 800 samples upward the interval settles. Going from 25 to 2,000
samples reduces the relative width to **0.272×**, but the first 400 samples buy
almost nothing reliable.

### Session drift (8 sessions × 500 samples)

| Statistic | Between-session CV | Range |
|---|---:|---:|
| P50 | 0.0154 | 0.0319 ms |
| P99 | 0.0616 | 0.2322 ms |

The within-session bootstrap interval for P50 is 0.0103 ms wide. The
between-session P50 range is 0.0319 ms, about 3× larger. A single session's
interval understates the variation a repeated run would show.

### Paired comparison and detectable difference

| Statistic | Difference | 95% CI | Excludes zero | MDE |
|---|---:|---|---:|---:|
| P50 | 0.0027 ms | −0.0020 – 0.0075 | no | 0.0272 ms |
| P99 | 0.0356 ms | −0.0106 – 0.0738 | no | 0.1144 ms |

Both confidence intervals include zero, so the two workloads are not resolved
as different. To detect a real 0.05 ms P50 difference at this noise level would
require **296 samples per group**.

### Seed noise versus binomial error

| Quantity | Value |
|---|---:|
| Mean accuracy over 6 seeds | 0.9917 |
| Seed standard deviation | 0.0091 |
| Seed range | 0.0167 |
| Binomial standard error (n=60) | 0.0117 |

Observations:

- **Tail percentiles need hundreds of samples.** P99 relative width is still
  above 10% at 200 samples and only stabilises past 800. Reporting P99 from 25
  or 50 samples produces an interval that looks precise but is driven by
  whichever few tail points were sampled.
- **A within-session interval is not a run-to-run interval.** P99 varies 0.232 ms
  between sessions (CV 6.2%), far more than a single session's bootstrap
  interval suggests. Benchmark comparisons should repeat whole sessions, not
  only iterations inside one session.
- **Near-identical workloads are not distinguishable.** The paired P50 and P99
  differences both have intervals spanning zero. The measured 0.0356 ms P99
  difference is smaller than the session-to-session spread and should not be
  reported as a real regression.
- **The MDE is the useful planning number.** At the observed pooled P50 noise,
  0.05 ms needs 296 samples per group. For P99, planning on the session spread
  gives an MDE of 0.114 ms, so a 0.05 ms tail claim is not supportable with this
  design.
- **Seed noise is no larger than sampling noise.** The seed std (0.0091) is below
  the binomial standard error for a 60-sample test set (0.0117). On this task,
  changing the seed is not adding variation beyond the finite test set; a larger
  test set would be the higher-value change.
- **The seed range is still worth reporting.** Six seeds span 1.7 percentage
  points, enough to turn a 1-point claimed improvement into a coin flip. Any
  accuracy comparison on 60 samples should state the test size and the seed
  spread.

## Limitations

- **Desktop only.** OS scheduling, Python overhead and NumPy kernels dominate.
  These results are not MCU latency, cycles or worst-case execution time.
- **One model and one input shape.** The variance structure of a different
  runtime, batch size or accelerator could differ substantially.
- **Bootstrap assumes exchangeability.** Resampling cannot repair a non-stationary
  session; that is why the separate session experiment matters.
- **Eight sessions is a small sample for a between-session estimate.** The
  session P99 std itself has wide uncertainty.
- **Normal-approximation MDE.** It assumes roughly Gaussian noise and a known
  variance; the observed heavy tail violates that. Treat it as planning guidance,
  not an exact power calculation.
- **Six training seeds.** The seed spread is estimated from six runs; it is
  indicative, not a stable variance estimate.
- **The paired workloads are different inputs, not different code paths.** A
  real optimisation may change the arithmetic, in which case pairing is less
  effective.

## References

1. Georges et al., *Statistically Rigorous Java Performance Evaluation*,
   OOPSLA 2007.
2. Hoefler & Belli, *Scientific Benchmarking of Parallel Computing Systems*,
   SC15.
3. Efron & Tibshirani, *An Introduction to the Bootstrap*, 1993.
4. MICA [`src/mica/statistics.py`](../../../src/mica/statistics.py)
   (`bootstrap_percentile_ci`, `paired_bootstrap_difference`,
   `minimum_detectable_difference`, `required_samples_for_difference`).
5. MICA [`12-latency-profiling/experiments/steady-state`](../steady-state/) for
   the base latency distributions.
