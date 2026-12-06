# Shunt and ADC Uncertainty Budget

## Objective

Estimate how accurately a low-side shunt plus ADC can measure a 10 mA load, and
show which error term dominates. Sweep ADC resolution, averaging depth and shunt
resistance, and compare accuracy with the burden voltage imposed on the supply.

## Background

A current `I` through a shunt `R` produces a voltage `V = I · R`, amplified by
`G` and digitised. Four independent errors dominate a simple budget:

| Term | Model | Reduced by averaging? |
|---|---|---|
| ADC quantisation | uniform, RMS `step / √12` | yes, if errors are independent |
| Amplifier offset | rectangular, RMS `offset / √3` | no, it is systematic |
| Gain error | rectangular, RMS `G_err / √3` | no, it scales with current |
| Additive noise | Gaussian RMS, divided by `√samples` | yes |

They combine in quadrature. A smaller shunt reduces burden voltage but also
reduces signal, so quantisation and offset become larger relative to the
current. A larger shunt improves signal but steals supply headroom.

## Method

| Item | Value |
|---|---|
| True current | 10 mA |
| Shunt (nominal) | 0.1 Ω → 1 mV burden |
| Amplifier gain | 100 V/V |
| Gain error | 1% rectangular |
| Offset | ±0.5 mV output-referred |
| Noise | 0.2 mV RMS output-referred |
| ADC reference | 3.3 V |
| ADC sweep | 8, 10, 12, 16 bits × 1, 4, 16, 64, 256 samples |
| Shunt sweep | 1.0, 0.1, 0.01 Ω at 12 bits, 16 samples |
| Seed | 2026 |

The model is `simulated-hardware`: it is an uncertainty budget for selecting an
instrument, not a calibration and not a measurement.

## How to run

```bash
python -m mica run power-profiling --experiment measurement-budget
```

Runtime is under a second. Outputs `results/latest.json`, `results/metrics.csv`
and two figures.

## Results

Measured 2026-12-06, run `20261206T141703Z-23d2741d`, simulated hardware,
Python 3.14.7, NumPy 2.5.5.

### ADC resolution and averaging at 0.1 Ω

| ADC bits | 1 sample | 64 samples | 256 samples |
|---:|---:|---:|---:|
| 8 | 3.78% | 3.777% | 3.777% |
| 10 | 1.15% | 1.133% | 1.132% |
| 12 | 0.715% | 0.687% | 0.686% |
| 16 | 0.676% | 0.646% | 0.646% |

The one-sigma uncertainty at 12 bits and one sample is **71.5 µA (0.715%)**,
made up of gain **57.7 µA**, offset **28.9 µA**, quantisation **23.3 µA** and
noise **20.0 µA**. Averaging 64 samples improves the total by only **1.04×**,
because the systematic gain and offset terms remain.

### Shunt resistance at 12 bits, 16 samples

| Shunt | Burden at 10 mA | Uncertainty | Relative |
|---:|---:|---:|---:|
| 1.0 Ω | 10 mV | 57.9 µA | 0.579% |
| 0.1 Ω | 1 mV | 68.8 µA | 0.688% |
| 0.01 Ω | 0.1 mV | 378.5 µA | 3.785% |

Observations:

- **Averaging has a hard floor.** 64 samples reduce the noise and quantisation
  terms, but the 1% gain error is a systematic 0.577% floor. Going from 1 to 64
  samples buys only 4%, not 8×.
- **The 1 Ω shunt is the most accurate but costs 10 mV.** That is 0.3% of a
  3.3 V rail; for a 10 mA load on a low-voltage rail it may be acceptable, but a
  1 Ω shunt at 100 mA would drop 100 mV and is usually not.
- **The 0.01 Ω shunt loses 10× accuracy.** Its 0.1 mV signal is below the
  amplifier offset and only 12 ADC codes at 12 bits, so offset and quantisation
  dominate. The 3.78% result is not a solver artefact.
- **More ADC bits help only until the analog terms dominate.** From 8 to 12 bits
  the uncertainty improves 5.3×, but 12 to 16 bits only 1.06× because gain and
  offset are now the limit.
- **The burden voltage and accuracy pull in opposite directions.** Choosing a
  shunt is a system decision involving supply headroom, signal range and
  amplifier performance, not a single-number optimum.

## Limitations

- **No instrument.** This is a first-order analytical budget; no shunt, amplifier
  or ADC was measured.
- Quantisation is treated as independent per sample. Without dither, repeated
  conversions can share the same rounding error, so averaging may help less than
  modelled.
- Gain error, offset and shunt tolerance are single constants. Real parts have
  temperature coefficients, ageing and unit-to-unit spread.
- The model ignores common-mode rejection, ADC nonlinearity, input bias current,
  PCB leakage and parasitic inductance.
- Only a low-side shunt is modelled. High-side sensing adds common-mode range
  and load-dump constraints.
- The 10 mA operating point is fixed. A wide dynamic range needs either a
  logarithmic amplifier or range switching.
- Burden voltage is reported as a DC drop; it does not model the load's
  sensitivity to that drop.
- Uncertainties are one-sigma estimates, not guaranteed limits.

## References

1. Horowitz and Hill, *The Art of Electronics*, 3rd edition, Cambridge
   University Press, 2015 (shunt sensing, offset, noise and ADC budgets).
2. Webster and Eren (editors), *Measurement, Instrumentation, and Sensors
   Handbook*, 2nd edition, CRC Press, 2014 (uncertainty and instrumentation).
3. MICA [`src/mica/power.py`](../../../src/mica/power.py) (shunt, ADC resolution
   and uncertainty helpers).
4. MICA [`13-power-profiling/experiments/energy-model`](../energy-model/)
   (the energy budget this instrument would verify).
