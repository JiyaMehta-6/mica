# Asynchronous Stream Alignment by Cross-Correlation

## Objective

Estimate the delay between two sensors sampling the same signal at different
rates, and measure the residual error after alignment. Sweep true delays from 0
to 50 ms and three noise levels.

## Background

Sensor fusion assumes samples refer to the same instant. When they do not, even
a perfect model sees a phase error. Two streams at different rates can be
aligned by:

1. resampling one stream onto the other's time grid,
2. estimating the integer lag that maximises normalised cross-correlation,
3. shifting the delayed stream by that lag.

The resolution of this method is one sample of the faster stream. At 100 Hz that
is 10 ms, so a 5 ms or 35 ms delay cannot be represented exactly; the estimator
must round to 0 or 1 sample (0 or 10 ms). This experiment reports that
quantisation as a real error, not as estimator failure.

## Method

| Item | Value |
|---|---|
| Duration | 4 s |
| Signal | 3, 7 and 13 Hz tones, amplitudes 0.5 / 0.3 / 0.2 |
| Sensor A | 100 Hz |
| Sensor B | 50 Hz, linear resample to 100 Hz |
| Delays | 0, 5, 10, 20, 35, 50 ms |
| Noise | 0.02, 0.05, 0.1 (independent per sensor) |
| Lag search | ±20 samples at 100 Hz |
| Seed | 2026 |

Sensor B is generated as `truth(t − delay)` and then sampled at 50 Hz. After
resampling to 100 Hz, a positive estimated lag means B is delayed relative to A.
Alignment shifts B left by the estimated lag. The first and last 20 samples are
excluded from the RMSE so edge effects do not dominate.

## How to run

```bash
python -m mica run sensor-fusion --experiment synchronization
```

Runtime is a few seconds. Outputs `results/latest.json`, `results/metrics.csv`,
`results/figures/estimated-lag.png` and
`results/figures/alignment-error.png`.

## Results

Measured 2026-12-06, run `20261206T141228Z-4aae3a6e`, simulated hardware,
Python 3.14.7, NumPy 2.5.5.

### Lag estimation at the lowest noise (0.02)

| True delay | True lag | Estimated lag | Error | Unaligned RMSE | Aligned RMSE |
|---:|---:|---:|---:|---:|---:|
| 0 ms | 0.0 | 0 | 0.0 | 0.0387 | 0.0387 |
| 5 ms | 0.5 | 0 | −0.5 | 0.0859 | 0.0859 |
| 10 ms | 1.0 | 1 | 0.0 | 0.1575 | 0.0382 |
| 20 ms | 2.0 | 2 | 0.0 | 0.2946 | 0.0392 |
| 35 ms | 3.5 | 3 | −0.5 | 0.4538 | 0.0866 |
| 50 ms | 5.0 | 5 | 0.0 | 0.5454 | 0.0397 |

### Noise sensitivity

Across all 18 settings the maximum absolute lag error is **0.5 sample (5 ms)**.
At noise 0.1 the 5 ms case estimated 1 instead of 0, and the 35 ms case estimated
4 instead of 3; the half-sample cases are decided by noise as well as
quantisation. Integer delays (10, 20, 50 ms) were estimated exactly at all three
noise levels.

At 20 ms delay and 0.02 noise, alignment reduces RMSE from 0.295 to 0.039, a
7.5× improvement. At 50 ms it reduces 0.545 to 0.040. The post-alignment RMSE is
comparable to the zero-delay case (0.039 versus 0.039).

Observations:

- **Cross-correlation recovers integer lags exactly on this signal.** The
  multi-tone signal has a clear correlation peak, and delays that are whole
  multiples of 10 ms are identified without error, even at the highest noise
  level tested.
- **Half-sample delays cannot be represented.** A 5 ms or 35 ms delay falls
  between the 100 Hz grid points. The estimator returns the nearest integer lag,
  leaving an unavoidable 5 ms error. The aligned RMSE for a 35 ms delay is
  0.0866, about 2.2× the 0.039 achieved for representable delays.
- **Unaligned error grows with delay, as expected.** The signal has components
  up to 13 Hz, so a 50 ms delay is a large fraction of a cycle and the unaligned
  RMSE reaches 0.545.
- **The 5 ms case is not improved by alignment.** The nearest lag is 0, so the
  aligned signal is the unaligned signal. Reporting a smaller number here would
  require fractional-delay interpolation, which this experiment does not do.
- **Fusion can be worse than the better sensor alone.** The 50/50 average at
  20 ms has RMSE 0.0218, while sensor A alone has 0.0195. The resampled B
  carries interpolation error, so a naive equal-weight average does not
  automatically beat A. A weighted or model-based fusion step is needed.
- **The estimator's resolution is set by the faster rate.** At 100 Hz the lag
  grid is 10 ms. A 1 kHz stream would give 1 ms resolution but more compute and
  memory.

## Limitations

- **Integer lag only.** No fractional-delay interpolation, parabolic peak fit or
  phase-slope estimator.
- **No clock drift.** The two clocks run at exactly 100 and 50 Hz for the whole
  record; real clocks drift and the offset changes over time.
- **No jitter or non-uniform sampling.** Samples are taken on exact grids.
- **Linear resampling without an anti-alias filter.** B is sampled at 50 Hz from
  a signal with content up to 13 Hz, so aliasing is not a concern here, but a
  wideband signal would need filtering.
- The signal is a stationary multi-tone. A broadband or non-stationary signal
  would give a broader correlation peak and more lag uncertainty.
- The lag is estimated on the full 4 s record, not in a streaming or windowed
  fashion.
- One fusion rule (equal-weight average); no Kalman or learned fusion.
- Simulation only; no sensor, bus or clock was measured.

## References

1. Knapp and Carter, *The Generalized Correlation Method for Estimation of Time
   Delay*, IEEE TASSP 1976.
2. Carter, *Coherence and Time Delay Estimation*, Proceedings of the IEEE 1987.
3. MICA [`src/mica/fusion.py`](../../../src/mica/fusion.py) (cross-correlation
   delay and linear resampling).
4. MICA [`11-sensor-fusion/experiments/kalman-filter`](../kalman-filter/)
   (model-based fusion with an explicit state).
