# 13 — Power & Energy Profiling

## Scope

Energy is the real currency of battery-powered inference. This domain builds
transparent energy budgets from documented current, voltage and timing
constants: active and idle power, energy per inference, duty cycling, wake-up
cost and the uncertainty of the instrument that would verify the model.

Every experiment is `simulated-hardware`. No board, cell, shunt or ADC was
measured; all constants are stated and all results are labelled as models.

## Questions

- Where does the energy of one inference actually go?
- What duty cycle is needed to reach a target battery life, and what latency does
  it cost?
- When does the wake-up transient cost more than the computation it enables?
- How accurately could a shunt and ADC measure the current the model assumes,
  and which error term dominates?

## Experiments

| Experiment | Purpose | Kind | Status |
|---|---|---|---|
| [`energy-model`](experiments/energy-model/) | Sleep/sensor/compute/radio state budget, sensitivity and battery life | Simulated hardware | Implemented |
| [`duty-cycle`](experiments/duty-cycle/) | Battery life across periods from 200 ms to 300 s with latency trade-off | Simulated hardware | Implemented |
| [`sleep-wake`](experiments/sleep-wake/) | Wake transient versus compute energy; break-even inference duration | Simulated hardware | Implemented |
| [`measurement-budget`](experiments/measurement-budget/) | ADC, averaging and shunt uncertainty budget with burden voltage | Simulated hardware | Implemented |

## Measured summary

Run on 2026-12-07, Python 3.14.7, NumPy 2.5.5. All values are model output.

**Energy per inference** (`20261207T110911Z-d4cff95d`): a 1 s cycle with 5 µA
deep sleep, 0.9 mA × 5 ms sensing, 8.5 mA × 1.2 ms compute and 18 mA × 12 ms
radio costs **0.77751 mJ**. The radio is **91.68%** of it and compute 4.33%. Mean
current is 0.2356 mA, giving **721.5 h (30.1 days)** on a 200 mAh cell derated
to 0.85; removing the radio raises this to 8,643 h. A 50% change in compute
current or duration changes total energy by 2.16%.

**Duty cycle** (`20261207T110915Z-f280b3ae`): life is 146.8 h at a 200 ms
period, 721.5 h at 1 s, 6,058 h at 10 s and **19,223 h at 60 s**. The 1 s → 60 s
gain is 26.6× for a 60 s worst-case latency. An always-on 1.2 mA idle baseline
lasts only 17.5 h.

**Sleep and wake** (`20261207T110919Z-cfa21340`): with a 3.0 mA × 5 ms wake
ramp, wake energy equals compute energy at **1.76 ms** of compute. At 1 ms
compute the wake transient is 53.6% of active energy and adds 83.3% over ideal
sleep; at 20 ms it is 7.9% and adds 8.3%. A 10 ms wake at 2 ms compute adds
113.2%.

**Measurement budget** (`20261206T141703Z-23d2741d`): measuring 10 mA with a
0.1 Ω shunt, 100 V/V gain and a 12-bit ADC gives **0.715%** one-sigma
uncertainty at one sample and 0.687% at 64 samples. The 1% gain error is a
0.577% systematic floor, so averaging 64× buys only 1.04×. A 1 Ω shunt improves
this to 0.579% but drops 10 mV; a 0.01 Ω shunt is 3.785% accurate with a 0.1 mV
burden.

## What the experiments establish

- On a radio-equipped sensor node, the radio can dominate energy per inference;
  optimising only the model arithmetic can be a rounding error.
- Duty cycling is the largest battery-life lever, and its limit is application
  latency, not the sleep current.
- Wake-up energy is not negligible for sub-millisecond inference. Below roughly
  2 ms of compute, the wake ramp can cost more than the computation.
- Averaging cannot remove systematic gain and offset errors; instrument accuracy
  has a floor set by the analog front end.
- Shunt selection trades accuracy against burden voltage. There is no single
  best shunt without a supply and range requirement.
- A transparent state model makes the assumptions reviewable before hardware
  exists, and gives a concrete target for later measurement.

## Important limits

- **Models, not measurements.** No current, voltage, cell or ADC was measured.
  Battery life is a capacity ÷ mean-current estimate with one 0.85 derating.
- Currents are constant within each state. Real MCU, radio and sensor currents
  vary with workload, supply and temperature.
- The cell has no voltage curve, cutoff, self-discharge, Peukert effect or
  temperature model.
- The wake transient is a single rectangular current above sleep, not a sequence
  of regulator, clock and peripheral phases.
- The energy model assumes one inference and one transmission per cycle; batching
  and event-triggered radio change the shares.
- The measurement budget ignores temperature coefficients, ADC nonlinearity,
  common-mode effects, shunt tolerance and PCB parasitics.
- Uncertainties are one-sigma analytical estimates, not guaranteed limits.
- Nothing here measures sustained thermal behaviour; see Domain 14.

## Status

**Implemented (simulated hardware).** Four experiments with committed results,
figures and regression tests. Physical current measurement, cell discharge tests
and on-device energy profiling remain hardware-phase work.
