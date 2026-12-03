# 09 — Sensor Acquisition & Calibration

## Scope

The signal chain before the model: ADC sampling, rates, calibration, offset and
gain correction, noise characterisation, sampling jitter and bus-level concerns
for I2C/SPI/UART sensors.

## Questions

- How does ADC resolution and reference voltage translate to physical
  resolution, and what is the effective number of bits under noise?
- How accurately can a static offset and gain be calibrated, and how does the
  error propagate to model inputs?
- What does sampling jitter do to a spectral feature?
- How should sensor errors be represented in test data?

## Planned experiments

| Experiment | Purpose | Kind |
|---|---|---|
| `adc-quantization` | Simulate ADC transfer function, noise and ENOB; report error vs bits | Desktop (simulation) |
| `calibration-offset` | Least-squares offset/gain calibration with held-out validation | Desktop (synthetic) |
| `sampling-jitter` | Inject timing jitter and measure spectral/feature degradation | Desktop (simulation) |
| `noise-characterization` | Estimate noise floor and drift from a synthetic sensor model | Desktop (synthetic) |

## Measurement notes

These are simulations of a signal chain, not measurements of a specific sensor.
Hardware validation requires a board, a known stimulus and a recorded
acquisition configuration; it will be labelled `hardware`.

## Status

**Planned.** Scope documented; implementation follows the foundation release.
