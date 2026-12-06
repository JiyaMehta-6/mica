# Complementary Filter: Gyro Bias versus Accelerometer Noise

## Objective

Sweep the blend coefficient of a 1-D complementary filter and measure angle RMSE
against the known true angle. Compare with pure gyro integration and the raw
accelerometer angle.

## Background

A rate gyro is accurate over short intervals but integrating its output drifts
because of bias. An accelerometer gives an absolute angle but is noisy. The
complementary filter combines them:

```
angle <- alpha · (angle + gyro · dt) + (1 - alpha) · accel
```

`alpha` close to one trusts the gyro on short time scales and uses the
accelerometer to correct long-term drift. The equivalent time constant is
roughly `alpha · dt / (1 - alpha)`. The filter is a first-order high-pass on the
gyro and low-pass on the accelerometer; it is not a statistically optimal
estimator.

## Method

| Item | Value |
|---|---|
| Duration | 30 s at 100 Hz |
| True angle | 0.1 Hz sine, 30° amplitude, no drift |
| Gyro | analytic derivative + 0.5°/s bias + 0.5°/s white noise |
| Accelerometer | true angle + 2° white noise |
| Alpha sweep | 0, 0.5, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 1.0 |
| Initial state | first accelerometer sample |
| Seed | 2026 |

`alpha = 1` is pure gyro integration; `alpha = 0` is the raw accelerometer. RMSE
includes the start-up transient and the full 30 s.

## How to run

```bash
python -m mica run sensor-fusion --experiment complementary-filter
```

Runtime is a few seconds. Outputs `results/latest.json`, `results/metrics.csv`,
`results/figures/rmse-vs-alpha.png` and `results/figures/angle-trace.png`.

## Results

Measured 2026-12-04, run `20261204T112134Z-08f4623e`, simulated hardware,
Python 3.14.7, NumPy 2.5.5.

| Alpha | RMSE | Max error | Mean error | Final error |
|---:|---:|---:|---:|---:|
| 0.0 (accel) | 2.002° | 7.242° | 0.056° | -1.540° |
| 0.5 | 1.157° | 4.213° | 0.061° | -0.827° |
| 0.8 | 0.665° | 2.600° | 0.075° | -0.351° |
| 0.9 | 0.460° | 1.836° | 0.098° | -0.243° |
| **0.95** | **0.343°** | 1.232° | 0.144° | -0.181° |
| 0.98 | 0.349° | 0.918° | 0.277° | 0.100° |
| 0.99 | 0.541° | 0.910° | 0.492° | 0.440° |
| 0.995 | 0.958° | 1.287° | 0.894° | 1.020° |
| 1.0 (gyro) | 7.587° | 13.648° | 6.370° | 13.648° |
| gyro-only reference | 7.747° | 13.837° | 6.559° | 13.837° |
| accel-only reference | 2.002° | 7.242° | 0.056° | -1.540° |

Observations:

- **The blend beats either sensor alone by a wide margin.** The best RMSE is
  0.343° at `alpha = 0.95`, versus 2.00° for the accelerometer and 7.75° for gyro
  integration. That is a 5.8× improvement over the accelerometer.
- **Pushing alpha too high reintroduces bias drift.** At 0.99 and 0.995 the
  mean error grows to 0.49° and 0.89° and RMSE rises, because the filter trusts
  the biased gyro for too long. At 1.0 the final error is 13.6°, close to the
  0.5°/s bias integrated over 30 s.
- **The RMSE optimum and the max-error optimum differ.** `alpha = 0.95` has the
  lowest RMSE (0.343°), but `alpha = 0.98` has the lowest maximum error (0.918°).
  A metric choice changes the "best" coefficient. This is a real trade-off, not
  a tie: 0.98 trades a slightly higher average error for fewer large excursions.
- **The alpha = 1 row differs slightly from the gyro-only reference.** The filter
  starts from the accelerometer sample and then integrates from index 1, while
  `integrate_gyro` accumulates from index 0. The 7.587° versus 7.747° difference
  is that one-sample start-up convention, not a different integrator.
- **The accelerometer's mean error is nearly zero but its noise is large.** It
  has no drift, which is exactly what the complementary filter needs for the
  long-term correction.
- **The optimum is tied to the simulated noise ratio.** A noisier accelerometer
  would push alpha higher; a noisier gyro would push it lower.

## Limitations

- **1-D, single-axis simulation.** No 3-D attitude, gravity direction change,
  magnetometer, vibration or mounting misalignment.
- The true angle is a pure slow sine. Real motion has higher-frequency content
  that the accelerometer low-pass can distort.
- Gyro bias is constant and the noise is white. Real bias varies with
  temperature and time, and rate noise is not white.
- The accelerometer is modelled as a direct angle sensor; in reality it measures
  specific force and needs tilt geometry.
- RMSE includes start-up. No warm-up exclusion or confidence interval.
- Alpha is selected on the same 30 s realisation that is reported. The result is
  a controlled comparison, not an out-of-sample tuning study. The Kalman
  experiment uses held-out validation.
- No MCU timing or memory measurement.

## References

1. Mahony, Hamel and Pflimlin, *Nonlinear Complementary Filters on the Special
   Orthogonal Group*, IEEE TAC 2008.
2. Madgwick, *An Efficient Orientation Filter for Inertial and Inertial/Magnetic
   Sensor Arrays*, 2010.
3. MICA [`src/mica/fusion.py`](../../../src/mica/fusion.py) (simulation,
   integration and complementary filter).
4. MICA [`11-sensor-fusion/experiments/kalman-filter`](../kalman-filter/)
   (held-out comparison with a two-state Kalman filter).
