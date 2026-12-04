# ADC Resolution, Noise and Effective Bits

## Objective

Quantify how converter resolution and additive input noise affect the signal-to-
noise ratio of a sampled tone, and convert the result to an effective number of
bits (ENOB). The experiment also reports the voltage size of one LSB at each
resolution so the abstract bit count can be connected to a physical signal.

## Background

An ideal unipolar ADC maps `[0, vref]` to `2^bits` codes. The code width is

```
LSB = vref / (2^bits - 1)
```

For a full-scale sinusoid, ideal quantisation alone gives

```
SNR_ideal = 6.02 · bits + 1.76 dB
```

Real converters do worse because of aperture jitter, thermal noise, reference
noise, INL and DNL. A common summary is ENOB:

```
ENOB = (SNR_measured - 1.76) / 6.02
```

This experiment models one part of that budget: additive Gaussian noise injected
before an ideal quantiser. It deliberately excludes INL, DNL, jitter and
reference drift so the effect of resolution and noise can be separated.

## Method

| Item | Value |
|---|---|
| Converter | ideal unipolar, `[0, 3.3] V`, 6–16 bits |
| Input | 300 Hz sine at 4 kHz, amplitude 0.499·Vref, DC at Vref/2 |
| Length | 4,000 samples (300 coherent cycles) |
| Noise | Gaussian, 0 / 0.5 / 1 / 2 LSB before quantisation |
| SNR | time domain against the analytic sine, DC removed |
| Seed | 2026 |

The frequency is chosen so an integer number of cycles fits the record. That
avoids spectral leakage if the same samples are later analysed with an FFT; the
SNR here is still computed in the time domain. Noise is expressed in LSB units of
the converter under test, so 1 LSB at 16 bits is a much smaller voltage than 1 LSB
at 8 bits.

## How to run

```bash
python -m mica run sensor-acquisition --experiment adc-quantization
```

Runtime is a few seconds. Outputs `results/latest.json`, `results/metrics.csv`
and `results/figures/enob-vs-bits.png`.

## Results

Measured 2026-12-04, run `20261204T110635Z-12d17d1c`, simulated hardware,
Python 3.14.7, NumPy 2.5.5.

### Clean quantiser

| Bits | LSB | Measured SNR | ENOB | Ideal SNR (6.02·bits+1.76) |
|---:|---:|---:|---:|---:|
| 6 | 52.38 mV | 36.61 dB | 5.79 | 37.88 dB |
| 8 | 12.94 mV | 48.24 dB | 7.72 | 49.92 dB |
| 10 | 3.226 mV | 60.23 dB | 9.71 | 61.96 dB |
| 12 | 805.9 µV | 74.37 dB | 12.06 | 74.00 dB |
| 14 | 201.4 µV | 85.08 dB | 13.84 | 86.04 dB |
| 16 | 50.35 µV | 100.40 dB | 16.39 | 98.08 dB |

### 12-bit converter with additive noise

| Noise | SNR | ENOB | Clipped samples |
|---:|---:|---:|---:|
| 0 LSB | 74.37 dB | 12.06 | 0% |
| 0.5 LSB | 68.06 dB | 11.01 | 0% |
| 1 LSB | 62.83 dB | 10.14 | 0% |
| 2 LSB | 57.06 dB | 9.19 | 0.075% |

At 8 bits, 1 LSB of input noise reduces ENOB from 7.72 to 6.15; at 16 bits it
reduces it from 16.39 to 14.19.

Observations:

- **Resolution sets the LSB, but noise sets the usable bits.** At 12 bits one LSB
  of additive noise costs about 1.9 effective bits. The converter still has 12
  output bits; roughly two of them are now noise.
- **The clean 12-bit result is close to the textbook prediction.** Measured SNR
  is 74.37 dB against 74.00 dB predicted. The small positive difference comes
  from the coherent sine and the actual quantisation-error distribution, not from
  a better converter.
- **The 16-bit clean result exceeds 16 ENOB.** 100.40 dB maps to 16.39 bits,
  above the nominal resolution. ENOB is a noise-power ratio, not a claim that the
  converter resolves more than 16 levels of information; for a coherent tone the
  quantisation error can be smaller than the uniform-noise approximation. The
  number should be read as an SNR-derived figure of merit, not as extra
  resolution.
- **The low-bit results sit below the ideal curve.** At 6 and 8 bits the measured
  SNR is 1.3–1.7 dB under the ideal value because the sine amplitude is 0.499 of
  full scale rather than exactly full scale and the quantisation error is
  correlated with the signal at these coarse resolutions.
- **Noise causes clipping as well as random error.** At 6 bits and 2 LSB noise,
  9.7% of samples are pushed outside the rails. Clipping is a second, larger
  error mechanism that a pure SNR number partly hides.
- **Code usage is not resolution.** The 12-bit clean case uses only 22 distinct
  codes because the tone is a pure sine; a noisy or broadband signal spreads
  across more codes without changing the nominal resolution.

## Limitations

- **Ideal transfer function only.** No INL, DNL, missing codes, gain error,
  offset error, reference drift or aperture jitter.
- **Simulation, not a board measurement.** It is labelled `simulated-hardware`
  and says nothing about a specific ADC part.
- Additive white Gaussian noise is a simplification. Real converter noise can be
  correlated with the input and can include 1/f components.
- SNR is measured against a known analytic sine in the time domain. A production
  measurement usually uses a windowed FFT and reports SINAD over a defined
  bandwidth, which also captures harmonic distortion.
- The 4 kHz sample rate and 300 Hz tone are a convenient test signal, not a
  representative sensor bandwidth.
- ENOB from a single tone does not describe performance on a modulated or
  low-frequency signal.

## References

1. IEEE Std 1241, *Terminology and Test Methods for Analog-to-Digital
   Converters*.
2. Kester, *The Data Conversion Handbook*, Analog Devices (quantisation noise,
   SNR and ENOB).
3. MICA [`src/mica/acquisition.py`](../../../src/mica/acquisition.py) (ADC
   model, SNR and ENOB helpers).
4. MICA [`08-input-preprocessing`](../../../08-input-preprocessing/)
   (downstream feature extraction from sampled signals).
