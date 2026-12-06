# 14 — Thermal & Frequency Characterization

## Scope

Performance is not constant. Clock frequency, supply voltage and temperature
interact; sustained workloads can throttle. This domain models frequency
scaling, the thermal response of a board and the sustained throughput of a
throttled inference loop.

Every experiment is `simulated-hardware`. No host or board clock was changed and
no temperature was measured; all parameters are documented assumptions.

## Questions

- How much does raising the clock actually speed up a workload with a
  memory-bound fraction?
- What do thermal resistance and heat capacity each control, and when does a
  board cross a throttle threshold?
- How much sustained throughput is lost to throttling, and does better cooling
  recover it?
- How should a benchmark report clock and thermal state?

## Experiments

| Experiment | Purpose | Kind | Status |
|---|---|---|---|
| [`frequency-scaling`](experiments/frequency-scaling/) | Clock-ratio sweep with a non-scaling workload fraction; speed-up ceiling | Simulated hardware | Implemented |
| [`thermal-model`](experiments/thermal-model/) | Single-node RC model; resistance, capacitance and power sweeps; time-to-throttle | Simulated hardware | Implemented |
| [`sustained-performance`](experiments/sustained-performance/) | 30-minute inference loop with 85/80 °C throttle hysteresis; two cooling designs | Simulated hardware | Implemented |

## Measured summary

Run on 2026-12-06, Python 3.14.7, NumPy 2.5.5. All values are model output.

**Frequency scaling** (`20261206T142036Z-218f605b`): doubling the clock from
64 MHz gives a 2.00× speed-up for pure compute, 1.43× when 40% of the work is
non-scaling and only **1.11×** when 80% is non-scaling. The ceiling at 80% is
1.25×; no clock increase can pass it. Halving the clock raises latency from
10 to 20 ms for pure compute but only to 12 ms at 80% fixed work.

**Thermal model** (`20261206T142116Z-b4f60cc6`): with R = 25 °C/W, C = 8 J/°C
(τ = 200 s), ambient 25 °C and 4 W, the steady state is 125 °C and the 85 °C
threshold is crossed at **183.3 s**. Threshold power is 2.4 W. At 3 W the
crossing is 321.9 s. Doubling C from 8 to 16 J/°C doubles the time to 366.5 s
without changing the steady state. An R of 15 °C/W has a steady state of exactly
85 °C, so it approaches the threshold but never crosses it.

**Sustained performance** (`20261206T142059Z-69d30cee`): a 100 MHz loop drawing
3 W reaches 85 °C at **322 s**, then cycles between 85 and 80 °C. It is throttled
39.9% of the 30-minute run, with a mean clock of 84.04 MHz and **84.31
inferences/s** against 100 /s at full speed (ratio 0.843). A 15 °C/W board with
the same workload peaks at 70 °C, never throttles and sustains 100 /s — a 1.19×
throughput gain from cooling alone. A throttled inference is 46.7% slower, but
the average loss is 15.7% because only 40% of the run is throttled.

## What the experiments establish

- Frequency scaling has a hard ceiling set by the non-scaling fraction of the
  workload. Doubling the clock cannot double throughput for memory-bound code.
- Thermal resistance sets the steady-state temperature; heat capacity sets how
  long the board takes to get there.
- A design whose steady state equals the throttle threshold has zero margin and
  will trip on any extra load or warmer ambient.
- Throttling produces hysteresis cycles, not a smooth plateau. Reporting only
  the throttled-state latency overstates the sustained penalty.
- Better cooling can recover more sustained throughput than a faster clock,
  because it avoids the thermal limit entirely.
- Clock and thermal state must be reported with any sustained benchmark; a
  single latency number at an unspecified temperature is not reproducible.

## Important limits

- **Models, not measurements.** No clock was changed, no board was run and no
  temperature was measured. R, C, power and the throttle policy are assumptions.
- The thermal model has one node. No die, case, heatsink, enclosure or airflow
  detail; no hotspot or spatial gradient.
- Constant power per state and no leakage-temperature coupling. Real leakage
  rises with temperature and would worsen throttling.
- The frequency model assumes memory latency is constant in seconds and uses a
  single non-scaling fraction per workload.
- The controller is a two-point hysteresis policy, not a production DVFS
  governor; there are no intermediate frequency or voltage steps.
- Throughput is reciprocal latency, not a queued pipeline; batching and dropped
  inferences are not modelled.
- No energy accounting; throttling saves power but lengthens the task, so the
  energy optimum is not necessarily the throughput optimum.
- Sustained runs use a 1 s timestep and 30-minute window, which may be shorter
  than a real thermal time constant.
- No cross-board variation or statistical confidence.

## Status

**Implemented (simulated hardware).** Three experiments with committed results,
figures and regression tests. Physical frequency scaling, thermal measurement
and sustained board runs remain hardware-phase work.
