# 09 — Sensor Acquisition & Calibration

## Scope

The signal chain before the model: ADC resolution and noise, offset/gain
calibration, sampling jitter, and robust estimation of noise, drift and spikes.

All four experiments are deterministic simulations with explicitly stated signal
models. They are labelled `simulated-hardware`; none is a measurement of a
specific ADC, sensor, clock or board.

## Questions

- How do ADC resolution and reference voltage translate into physical
  resolution, and how many bits remain usable under noise?
- How much of a sensor's systematic error can a linear calibration remove, and
  what error is left at the noise floor?
- What does sampling jitter do to a tone and to a downstream MFCC feature?
- Which estimators recover a noise floor and drift when the signal contains
  outliers?

## Experiments

| Experiment | Purpose | Kind | Status |
|---|---|---|---|
| [`adc-quantization`](experiments/adc-quantization/) | ADC transfer function, noise and ENOB versus resolution | Simulated hardware | Implemented |
| [`calibration-offset`](experiments/calibration-offset/) | Least-squares offset/gain calibration with held-out validation and Q16.16 storage | Simulated hardware | Implemented |
| [`sampling-jitter`](experiments/sampling-jitter/) | Gaussian timing jitter; time-domain SNR and MFCC degradation | Simulated hardware | Implemented |
| [`noise-characterization`](experiments/noise-characterization/) | OLS vs Theil-Sen drift and standard deviation vs MAD under spikes | Simulated hardware | Implemented |

## Measured summary

Run on 2026-12-04, Python 3.14.7, NumPy 2.5.5, simulation.

**ADC** (`20261204T110635Z-12d17d1c`): a 3.3 V, 12-bit converter has an LSB of
805.9 µV; 16 bits gives 50.35 µV. A clean 12-bit tone measures 74.37 dB SNR and
12.06 ENOB, close to the 74.00 dB ideal. One LSB of additive noise costs 1.9
effective bits (10.14 ENOB); 0.5 LSB gives 11.01 and 2 LSB gives 9.19. At 6 bits,
2 LSB of noise clips 9.7% of samples.

**Calibration** (`20261204T110728Z-6f563222`): a sensor with gain 0.8 and offset
0.2 V is corrected by a fit on 64 points and evaluated on 64 held-out points.
RMSE falls from 0.402 to 0.0129 physical units, a 31.1× improvement. The residual
matches the 10 mV input noise propagated through the 1.25 slope, so it is noise-
limited rather than fit-limited. Q16.16 coefficients change RMSE by 0.009%.

**Jitter** (`20261204T110813Z-93861c04`): a 300 Hz tone at 4 kHz loses SNR
monotonically with timing error: 46.46 dB at 0.01 sample σ, 32.69 dB at 0.05,
26.53 dB at 0.10, 20.50 dB at 0.20 and 12.73 dB at 0.50. Mean MFCC RMSE against
the jitter-free features rises from 1.09 to 8.41 over the same range. Feature
damage is visible while the waveform SNR is still moderate.

**Noise and drift** (`20261204T111049Z-06cd79e0`): on a 2,000-sample signal with
0.05 Gaussian noise, 0.002/sample drift and 15 spikes, the raw standard deviation
reports 1.154, 23× too high. Detrended standard deviation is still 1.98× too high;
the MAD estimate is 0.0520, 4.05% high. Theil-Sen drift error is 5.3e-6 versus
8.0e-6 for OLS, and a 5-sigma gate detects all 15 spikes with no false positives
on this seed.

## What the experiments establish

- Resolution is not accuracy: the LSB, the input noise and the signal amplitude
  jointly determine usable bits. A 12-bit converter with 1 LSB of noise behaves
  like roughly a 10-bit one.
- Calibration removes systematic gain and offset but stops at the noise floor.
  Fixed-point coefficient storage at Q16.16 is negligible compared with sensor
  noise in this setting.
- Sampling jitter is a frequency-dependent error that grows as `20 log10(σ_t)` in
  the small-error regime and can move downstream features before it is obvious in
  the waveform.
- Outliers break squared-error statistics. Detrending alone does not recover the
  noise floor; a robust scale estimate does. The same outliers can have only a
  small effect on a slope when they are symmetric and sparse.

## Important limits

- **Simulation, not hardware.** There is no board, ADC, sensor, clock, bus or
  driver. No result here is a hardware measurement.
- Each experiment models one error mechanism at a time. Real acquisition chains
  combine reference drift, INL/DNL, aperture jitter, supply noise, temperature and
  bus errors.
- The calibration sensor is linear and time-invariant. No hysteresis,
  nonlinearity, ageing or unit-to-unit spread.
- Jitter is independent white Gaussian timing noise; correlated phase noise and
  clock spurs are not modelled.
- The noise-characterisation signal is stationary apart from a linear trend, and
  its spikes are large, symmetric and independent. The 1.0 precision/recall is one
  seeded realisation, not a detector benchmark.
- Theil-Sen is O(n²) and is used as a reference estimator, not a streaming
  embedded implementation.
- No confidence intervals are reported for the seeded estimates.

## Status

**Implemented (simulated hardware).** Four experiments with committed results,
figures and regression tests. Hardware capture, bus-level analysis and
temperature-dependent calibration remain firmware-phase work.
