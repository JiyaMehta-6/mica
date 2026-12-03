# 11 — Sensor Fusion

## Scope

Combining multiple sensors or modalities: early versus late fusion,
accelerometer-gyroscope orientation estimation, complementary and Kalman
filters, timestamp alignment and the compute cost of fusion.

## Questions

- How much does a complementary filter improve orientation over a raw
  gyroscope integration, and how sensitive is it to the blend coefficient?
- What does a linear Kalman filter add in accuracy and cost?
- Is early fusion (concatenated inputs) better than late fusion (per-sensor
  models) under the same parameter budget?
- What happens when sensor streams are misaligned or arrive at different rates?

## Planned experiments

| Experiment | Purpose | Kind |
|---|---|---|
| `complementary-filter` | Simulated accel/gyro orientation; alpha sweep and drift analysis | Desktop (simulation) |
| `kalman-filter` | 1-D/2-D linear Kalman filter; covariance and tuning analysis | Desktop (simulation) |
| `early-vs-late-fusion` | Train fusion variants on multi-channel synthetic windows | Desktop |
| `synchronization` | Resample and align asynchronous streams; error versus delay | Desktop (simulation) |

## Measurement notes

Simulated sensors use a documented noise model and seed. Orientation error is
reported against the known simulation ground truth, which is not available in a
real deployment. Fusion compute is counted in operations and optionally timed on
the host.

## Status

**Planned.** Scope documented; implementation follows the foundation release.
