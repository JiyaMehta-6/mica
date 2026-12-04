# Offset and Gain Calibration with Held-Out Validation

## Objective

Fit a linear correction to a sensor with a known gain and offset, evaluate it on
data that was not used for fitting, and measure what storing the coefficients as
Q16.16 fixed-point costs. The experiment separates the error that calibration can
remove from the error that additive noise leaves behind.

## Background

A simple sensor model is

```
v = gain · x + offset + noise
```

where `x` is the physical quantity and `v` is the voltage presented to the ADC.
The inverse correction is

```
x = slope · v + intercept,   slope = 1/gain,  intercept = -offset/gain
```

A two-point calibration estimates `slope` and `intercept`; a least-squares fit
over many points does the same with more data. Calibration removes systematic
gain and offset but cannot remove random noise, nonlinearity or drift. Reporting
only the post-calibration error without the noise floor makes a calibration look
better than it is.

## Method

| Item | Value |
|---|---|
| True gain | 0.8 sensor units per physical unit |
| True offset | 0.2 V |
| Additive noise | 10 mV Gaussian |
| ADC | 12 bit, 0–5 V, LSB 1.22 mV |
| Training points | 64 |
| Validation points | 64, disjoint |
| Physical range | 0.2–4.8 |
| Coefficient format | float64 and signed Q16.16 |
| Seed | 2026 |

The known correction is `slope = 1.25`, `intercept = -0.25`. Fitted coefficients
are compared with those values as well as with the held-out prediction error.
The Q16.16 path stores the slope and intercept as integers scaled by 65,536 and
applies them to the ADC voltage.

## How to run

```bash
python -m mica run sensor-acquisition --experiment calibration-offset
```

Runtime is a few seconds. Outputs `results/latest.json`, `results/metrics.csv`
and `results/figures/calibration-error.png`.

## Results

Measured 2026-12-04, run `20261204T110728Z-6f563222`, simulated hardware,
Python 3.14.7, NumPy 2.5.5.

### Held-out error

| Stage | RMSE | Max absolute error | Mean bias |
|---|---:|---:|---:|
| Uncalibrated | 0.4023 | 0.7335 | -0.3027 |
| Float calibration | 0.01294 | 0.04639 | 0.00159 |
| Q16.16 calibration | 0.01294 | 0.04637 | 0.00161 |

Calibration improves RMSE by **31.1×**. Q16.16 storage changes RMSE by a factor
of 1.00009, about 0.009%.

### Fitted coefficients

| Coefficient | Fitted | True | Error |
|---|---:|---:|---:|
| Slope | 1.2476 | 1.2500 | 0.191% relative |
| Intercept | -0.2432 | -0.2500 | 0.00679 absolute |

Observations:

- **Calibration removes the systematic error, then stops at the noise floor.**
  The residual RMSE is 0.01294 in physical units. With 10 mV of input noise and a
  slope of 1.25, the expected output noise is 0.0125, so almost all of the
  remaining error is irreducible noise rather than fit error.
- **The fitted coefficients are close but not exact.** 64 noisy points give a
  slope 0.19% low and an intercept 6.8 mV high in physical units. More points or
  lower noise would reduce this, but the residual would still be bounded by the
  noise floor.
- **Q16.16 is effectively free here.** The RMSE penalty is 0.009%, far below the
  noise. Q16.16 resolves 1/65,536, which is finer than the 1.22 mV ADC LSB and
  much finer than the sensor noise.
- **The uncalibrated mean bias is negative.** The raw voltage under-reads the
  physical value because the sensor gain is below one; calibration corrects the
  slope and offset together.
- **The max error is much larger than the RMSE.** The worst held-out point is
  0.046 in physical units, about 3.6× the RMSE, which is consistent with a
  Gaussian tail over 64 samples. Reporting only RMSE would hide it.

## Limitations

- **Linear sensor only.** Real sensors have nonlinearity, hysteresis,
  unit-to-unit variation and temperature dependence; a single two-parameter fit
  cannot cover those.
- **No temperature or ageing.** The coefficients are valid for the simulated
  conditions and do not drift.
- **No ADC nonlinearity.** The converter is ideal apart from quantisation and
  clipping, so calibration is not asked to absorb INL or DNL.
- The noise is additive Gaussian and independent of signal level. Real sensor
  noise often scales with the reading.
- The fit uses the ADC-reconstructed voltage, not raw codes. A production
  implementation may calibrate in the code domain to avoid an extra conversion.
- Q16.16 coefficient quantisation is measured, but the multiply-accumulate
  overflow behaviour on a 32-bit MCU is not. The host uses float64 for the
  product.
- One sensor model, one seed and 128 total points.

## References

1. IEEE Std 1451, *Smart Transducer Interface Standards* (sensor metadata and
   calibration).
2. Analog Devices, *Sensor Calibration* application notes (offset and gain
   correction).
3. MICA [`src/mica/acquisition.py`](../../../src/mica/acquisition.py) (linear
   fit and Q16.16 helpers).
4. MICA [`03-quantization`](../../../03-quantization/) (fixed-point formats and
   quantisation error).
