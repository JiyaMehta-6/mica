# Kalman Filter Tuning and Held-Out Validation

## Objective

Tune a two-state (angle, gyro bias) Kalman filter on one simulated tilt stream,
then evaluate the selected filter on an independent stream. Compare it with the
complementary filter, the raw accelerometer and gyro integration.

## Background

The filter state is

```
x = [angle, gyro_bias]ᵀ
```

The prediction uses the measured rate minus the estimated bias:

```
angle⁻ = angle + dt · (gyro - bias)
bias⁻  = bias
```

with process noise on angle and a random walk on bias. The measurement is the
accelerometer angle. The covariance update follows the standard linear Kalman
equations. Unlike the complementary filter, the Kalman filter maintains an
explicit uncertainty and can estimate the gyro bias rather than only averaging
it out.

Two variances control the behaviour:

- `q_angle`: how much the angle can change unpredictably per step;
- `r_measure`: accelerometer measurement variance.

A larger `q_angle` trusts the accelerometer more; a larger `r_measure` trusts the
gyro more.

## Method

| Item | Value |
|---|---|
| Duration | 30 s at 100 Hz |
| True angle | 0.1 Hz sine, 30° amplitude |
| Gyro | derivative + 0.5°/s bias + 0.5°/s noise |
| Accelerometer | true angle + 2° noise |
| Tuning seed | 2026 |
| Evaluation seed | 777 |
| q_angle grid | 1e-5, 1e-4, 1e-3, 1e-2, 0.1 |
| q_bias | 1e-5 |
| r_measure grid | 1, 4, 9 |
| Complementary baseline | alpha 0.95 |
| Seed | 2026 |

The grid is 15 settings. The best by tuning RMSE is evaluated once on the held-
out seed. The reported Kalman error is therefore not the grid-selection error.

## How to run

```bash
python -m mica run sensor-fusion --experiment kalman-filter
```

Runtime is a few seconds. Outputs `results/latest.json`, `results/metrics.csv`,
`results/figures/tuning-rmse.png` and
`results/figures/evaluation-rmse.png`.

## Results

Measured 2026-12-04, run `20261204T112233Z-086a2a5a`, simulated hardware,
Python 3.14.7, NumPy 2.5.5.

### Tuning

The best setting was `q_angle = 0.01`, `q_bias = 1e-5`, `r_measure = 4.0`,
with tuning RMSE **0.1586°**. The grid was interior: `q_angle = 0.1` was worse
(0.1927° at R = 4), and R = 1 and R = 9 were both worse than R = 4 at that
q_angle.

### Held-out evaluation

| Method | RMSE | Max error | Mean error |
|---|---:|---:|---:|
| Kalman | **0.149°** | 0.487° | 0.021° |
| Complementary (alpha 0.95) | 0.349° | 1.129° | 0.085° |
| Accelerometer only | 2.014° | 6.900° | -0.009° |
| Gyro integration | 8.756° | 15.360° | 7.537° |

The Kalman filter is 2.35× better than the complementary filter on RMSE and
2.32× better on maximum error.

### Host cost

One predict-plus-update step takes **11.86 µs** P50 and **15.13 µs** P99 on the
host. This is a Python/NumPy scalar implementation, not an MCU cycle count.

Observations:

- **The gain over the complementary filter is real but comes at a cost.** The
  Kalman filter cuts RMSE from 0.349° to 0.149° by estimating the gyro bias
  explicitly. The trade-off is a covariance update with more arithmetic and
  state, and the need to tune process and measurement noise.
- **The selected parameters are interior, not at a grid edge.** The best
  `q_angle` is 0.01; 0.1 is clearly worse. That makes the selection less likely
  to be an artefact of a truncated search, though a finer grid could still move
  it.
- **Held-out performance is better than the tuning result.** The evaluation seed
  gives 0.149° versus 0.159° on the tuning seed. That is ordinary seed
  variation, not evidence that the filter generalises by improving. No
  confidence interval is reported.
- **The mean error is small but not zero.** The Kalman estimate has a 0.021°
  mean error, consistent with a small residual bias estimate error. The
  accelerometer's mean error is essentially zero but its instantaneous noise is
  much larger.
- **Gyro integration is the dominant failure mode.** Its 8.76° RMSE and 15.36°
  maximum error are the cost of a constant 0.5°/s bias over 30 s.
- **Host cost is not the embedded cost.** 11.86 µs in Python says nothing about
  a Cortex-M. The operation count is small (a 2×2 covariance update and a
  couple of scalar products), but a C implementation would need to be measured
  separately.

## Limitations

- **Tuning and evaluation use the same simulated noise model and trajectory
  family.** Only the random seed changes. Real data would need a separate
  tuning set and a different motion profile.
- The grid is coarse and `q_bias` is fixed at 1e-5. A joint search over
  `q_bias`, or a finer `q_angle` grid, could change the selected values.
- The filter is 1-D. No 3-D attitude, quaternion, magnetometer or gravity
  coupling.
- The accelerometer is treated as a direct angle measurement, not a specific-
  force vector with tilt geometry.
- Bias is constant and noise is white. Real gyro bias drifts with temperature
  and the noise has correlated components.
- The host timing excludes data acquisition and is not an MCU benchmark.
- No failure analysis for divergence, covariance ill-conditioning or outlier
  measurements.

## References

1. Kalman, *A New Approach to Linear Filtering and Prediction Problems*,
   Journal of Basic Engineering 1960.
2. Welch and Bishop, *An Introduction to the Kalman Filter*, UNC-Chapel Hill.
3. MICA [`src/mica/fusion.py`](../../../src/mica/fusion.py) (two-state filter
   and simulation).
4. MICA [`11-sensor-fusion/experiments/complementary-filter`](../complementary-filter/)
   (alpha sweep baseline).
