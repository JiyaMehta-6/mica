# 11 — Sensor Fusion

## Scope

Combining multiple sensors or modalities: complementary and Kalman filtering for
orientation, early versus late fusion of two sensor views, and timestamp
alignment of asynchronous streams.

All experiments use documented simulations with known ground truth. They are
labelled `simulated-hardware` or `desktop`; none is a measurement of a specific
IMU, clock, bus or board.

## Questions

- How much does a complementary filter improve orientation over raw gyro
  integration, and how sensitive is it to the blend coefficient?
- What does a linear Kalman filter add in accuracy and cost?
- Is early fusion (concatenated inputs) better than late fusion (per-sensor
  models) under the same parameter budget?
- What happens when sensor streams are misaligned or arrive at different rates?

## Experiments

| Experiment | Purpose | Kind | Status |
|---|---|---|---|
| [`complementary-filter`](experiments/complementary-filter/) | 1-D tilt simulation; alpha sweep against gyro and accelerometer | Simulated hardware | Implemented |
| [`kalman-filter`](experiments/kalman-filter/) | Two-state angle/bias filter tuned on one seed, validated on another | Simulated hardware | Implemented |
| [`early-vs-late-fusion`](experiments/early-vs-late-fusion/) | Equal-parameter fusion comparison with a corrupted-sensor stress test | Desktop | Implemented |
| [`synchronization`](experiments/synchronization/) | Cross-correlation lag estimation across rates and delays | Simulated hardware | Implemented |

## Measured summary

Run on 2026-12-04 and 2026-12-06, Python 3.14.7, NumPy 2.5.5.

**Complementary filter** (`20261204T112134Z-08f4623e`): on a 30 s, 0.1 Hz,
30° tilt with 0.5°/s gyro bias, 0.5°/s gyro noise and 2° accelerometer noise, the
best alpha is 0.95 with 0.343° RMSE. Raw accelerometer is 2.00°, gyro integration
is 7.75°. Alpha 0.98 has a slightly higher RMSE (0.349°) but the lowest maximum
error (0.918°). Alpha 1.0 drifts to 13.65° by the end.

**Kalman filter** (`20261204T112233Z-086a2a5a`): the tuned two-state filter
(`q_angle = 0.01`, `r_measure = 4`, `q_bias = 1e-5`) has 0.159° RMSE on the
tuning seed and **0.149°** on the held-out seed. The complementary baseline is
0.349°, accelerometer 2.014°, gyro 8.756°. One host predict+update step is
11.86 µs P50. The gain over complementary is 2.35× RMSE.

**Early versus late fusion** (`20261206T141144Z-d68375e1`): with two noisy views
of a 4-class latent vector and exactly 136 parameters each, early fusion scores
0.997 and late fusion 1.000 on a clean 1,000-sample test set. Sensor A alone
scores 0.999, so the clean-set headroom is negligible. When sensor B is replaced
by noise, early fusion falls to 0.925 while late fusion retains 0.992 and sensor
A alone stays at 0.999.

**Synchronization** (`20261206T141228Z-4aae3a6e`): a 100 Hz and a 50 Hz stream of
a 3/7/13 Hz multi-tone are aligned by normalised cross-correlation. Integer
delays of 10, 20 and 50 ms are recovered exactly at all three noise levels;
5 and 35 ms are half-sample delays and incur a 0.5-sample (5 ms) rounding error.
At 20 ms and 0.02 noise, alignment reduces RMSE from 0.295 to 0.039.

## What the experiments establish

- A complementary filter removes gyro bias drift while suppressing accelerometer
  noise, but its best alpha depends on which error metric is used.
- A two-state Kalman filter can estimate the gyro bias and roughly halve the
  error of a tuned complementary filter, at the cost of more arithmetic and
  tuning effort.
- Late fusion degrades gracefully when one sensor is corrupted; early fusion
  has no mechanism to ignore a bad input. Clean-set accuracy can hide that
  difference when the task is easy.
- Cross-correlation aligns asynchronous streams to the resolution of the faster
  sampling grid. Half-sample delays are a quantisation limit of the method, not
  a solver bug.
- Equal-weight fusion can be worse than the best sensor when one stream carries
  interpolation error; fusion weights matter.

## Important limits

- **Simulation only.** No IMU, clock, bus, sensor or board was measured. The
  orientation experiments are single-axis; the fusion experiment is a tabular
  surrogate, not multimodal perception.
- Noise is additive white Gaussian; bias is constant. Real sensors have
  temperature drift, correlated noise, nonlinearity and unit-to-unit variation.
- The Kalman tuning and validation use the same trajectory family and only a
  different seed. A real deployment needs a distinct tuning set.
- Cross-correlation uses integer lags and linear resampling. No clock drift,
  jitter, non-uniform sampling or fractional-delay interpolation.
- The fusion parameter counts are matched, but the compute, memory and energy of
  one 6-input model versus two 3-input models are not.
- The clean fusion task saturates at 0.999 for one sensor; the corrupted-sensor
  result is the meaningful comparison.
- Host timing is Python/NumPy and is not an MCU cycle count.

## Status

**Implemented (desktop / simulated hardware).** Four experiments with committed
results, figures and regression tests. Real IMU capture, bus timing and
on-device fusion remain firmware-phase work.
