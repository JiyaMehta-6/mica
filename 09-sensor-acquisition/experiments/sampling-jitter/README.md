# Sampling Jitter: SNR and MFCC Degradation

## Objective

Inject Gaussian timing error into the sample instants of a tone, measure the
resulting SNR, and propagate the same signal through an MFCC front end to see how
much a downstream feature moves. Jitter is swept from 0 to 0.5 of a sample
period, with 20 seeded trials per setting.

## Background

Sampling jitter means the sample is taken at `t + δ`, where `δ` has some
distribution. For a sine of frequency `f`, the voltage error is approximately

```
Δv ≈ 2π f A δ cos(2π f t)
```

so the error grows with signal frequency and amplitude. The signal-to-jitter
noise ratio for white timing noise with standard deviation `σ_t` is often
approximated as

```
SNR ≈ -20 log10(2π f σ_t)
```

This is a small-error approximation. At large jitter it breaks down, and the
experiment reports the measured time-domain SNR rather than relying on the
formula.

The second question is whether the damage is visible in a feature, not just in
the waveform. MFCC extraction is not a linear filter, so a small SNR change does
not map to a predictable coefficient change. Measuring the feature distance
shows whether the front end amplifies or hides the timing error.

## Method

| Item | Value |
|---|---|
| Signal | 300 Hz sine, 4 kHz sample rate |
| Duration | 0.25 s (1,000 samples) |
| Jitter σ | 0, 0.01, 0.05, 0.1, 0.2, 0.5 sample periods (0–125 µs) |
| Trials | 20 per setting, seeded |
| SNR | time domain against the ideal sine |
| Feature | 7×13 MFCC, 256/128 frame/hop, 26 mel bands |
| Seed | 2026 |

Jitter is applied by evaluating the analytic sine at `n/fs + δ_n`. The samples
are then treated as uniformly spaced by the MFCC extractor, which is exactly the
error a real front end would make: it does not know the true instants.

## How to run

```bash
python -m mica run sensor-acquisition --experiment sampling-jitter
```

Runtime is a few seconds. Outputs `results/latest.json`, `results/metrics.csv`,
`results/figures/snr-vs-jitter.png` and
`results/figures/mfcc-error-vs-jitter.png`.

## Results

Measured 2026-12-04, run `20261204T110813Z-93861c04`, simulated hardware,
Python 3.14.7, NumPy 2.5.5.

| Jitter σ (samples) | Jitter σ (µs) | Mean SNR | ENOB-equivalent | MFCC RMSE |
|---:|---:|---:|---:|---:|
| 0 | 0 | reference | — | 0.0 |
| 0.01 | 2.5 | 46.46 dB | 7.43 | 1.09 |
| 0.05 | 12.5 | 32.69 dB | 5.14 | 3.21 |
| 0.10 | 25.0 | 26.53 dB | 4.12 | 4.65 |
| 0.20 | 50.0 | 20.50 dB | 3.11 | 6.25 |
| 0.50 | 125.0 | 12.73 dB | 1.82 | 8.41 |

Observations:

- **A small timing error is expensive at audio frequencies.** 2.5 µs of jitter
  (1% of a sample) already costs about 10 dB relative to a clean 12-bit
  converter. The error is proportional to frequency, so the same clock jitter
  would be much less damaging for a slow sensor and much worse for a high-
  frequency one.
- **Every doubling of jitter costs about 6 dB.** The measured trend from 0.05 to
  0.1 to 0.2 samples is 32.69 → 26.53 → 20.50 dB. That is the expected
  `-20 log10(σ_t)` slope while the small-error approximation still holds.
- **The 0.5-sample point is outside the small-error regime.** At 125 µs the
  approximation would predict much worse than 12.73 dB; the measured value is
  limited because the sine is only 300 Hz and the phase error wraps. The number
  is a measured result, not a formula evaluation.
- **The feature error rises monotonically but not linearly.** MFCC RMSE goes
  from 1.09 to 8.41 while SNR falls by 34 dB. The first coefficient (log energy)
  and the low-order cepstral coefficients respond differently, and the frame
  window averages some of the jitter away.
- **Feature damage appears before the waveform looks broken.** At 0.05 samples
  the SNR is still 32.7 dB, yet the mean MFCC distance is 3.2 coefficient units.
  A downstream classifier can be affected by timing error that a listening test
  would not flag.
- **The zero-jitter row has no finite SNR.** It is the exact reference and is
  reported as null, not as an infinite measurement.

## Limitations

- **White, independent jitter only.** Real clocks have correlated phase noise,
  spurs and drift; the spectrum of the timing error matters, not just its
  standard deviation.
- No aperture jitter, sample-and-hold nonlinearity, clock feedthrough or ADC
  clock-domain effects.
- The MFCC extractor assumes uniform sampling. A real system with known jitter
  could resample or use a non-uniform transform; that is not attempted here.
- One tone frequency and one feature configuration. The frequency scaling is
  described by theory but not swept.
- The 20-trial mean has sampling uncertainty; no confidence interval is reported.
- Simulation only. No clock, ADC or board was measured.

## References

1. Shinagawa, Akazawa and Wakimoto, *Jitter Analysis of High-Speed Sampling
   Systems*, IEEE Journal of Solid-State Circuits 1990.
2. Kester, *The Data Conversion Handbook*, Analog Devices (aperture jitter and
   SNR).
3. MICA [`src/mica/acquisition.py`](../../../src/mica/acquisition.py)
   (jittered sampling and SNR).
4. MICA [`08-input-preprocessing`](../../../08-input-preprocessing/)
   (MFCC definition used for the feature distance).
