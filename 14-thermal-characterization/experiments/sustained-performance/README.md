# Sustained Inference under Thermal Throttling

## Objective

Simulate a 30-minute inference loop that heats a board and throttles when it
gets too hot. Measure time to first throttle, the fraction of time throttled,
sustained latency and throughput, and compare two cooling designs.

## Background

A throttle controller is a feedback loop with hysteresis. This experiment uses:

- full speed at 100 MHz and nominal voltage, drawing 0.1 W static plus 2.9 W
  dynamic;
- throttle at 85 °C to 60 MHz and 0.9× voltage, which cuts dynamic power to
  about 1.41 W;
- recover to full speed only after cooling to 80 °C.

A workload with a 30% non-scaling fraction is used: at 60 MHz its latency is
`10 ms × (0.3 + 0.7 / 0.6) = 14.67 ms`, a 46.7% penalty while throttled.

## Method

| Item | Value |
|---|---|
| Duration | 1,800 s, 1 s steps |
| Full clock | 100 MHz, nominal voltage |
| Throttled clock | 60 MHz, 0.9× voltage |
| Base latency | 10 ms at 100 MHz |
| Non-scaling fraction | 30% |
| Power | 0.1 W static + 2.9 W dynamic at 100 MHz |
| Threshold / recovery | 85 °C / 80 °C |
| Reference cooling | 25 °C/W, 8 J/°C |
| Improved cooling | 15 °C/W, 8 J/°C |
| Ambient | 25 °C |
| Seed | 2026 |

Both boards are models. The experiment is `simulated-hardware`; no board was
run or measured.

## How to run

```bash
python -m mica run thermal-characterization --experiment sustained-performance
```

Runtime is a few hundred milliseconds. Outputs `results/latest.json`,
`results/metrics.csv` and three figures.

## Results

Measured 2026-12-06, run `20261206T142059Z-69d30cee`, simulated hardware,
Python 3.14.7, NumPy 2.5.5.

| Metric | Reference (25 °C/W) | Improved (15 °C/W) |
|---|---:|---:|
| Time constant | 200 s | 120 s |
| First throttle | 322 s | never |
| Throttled fraction | 39.9% | 0% |
| Maximum temperature | 85.07 °C | 70.00 °C |
| Final temperature | 80.45 °C | 70.00 °C |
| Mean clock | 84.04 MHz | 100 MHz |
| Sustained throughput | 84.31 /s | 100.00 /s |
| Throughput ratio | 0.843 | 1.000 |
| Mean latency | 11.86 ms | 10.00 ms |
| Throttled-state latency penalty | 46.7% | — |

Observations:

- **The reference board loses 15.7% sustained throughput.** It runs at full
  speed for 60.1% of the run, then cycles between 85 °C and 80 °C. At full
  power its steady state is 100 °C, so throttling is inevitable.
- **The improved board never throttles.** Reducing thermal resistance from 25
  to 15 °C/W lowers the
  full-power steady state to 70 °C, 15 °C below the trip point. Sustained
  throughput equals the initial 100 /s.
- **The throughput loss is smaller than the throttled latency penalty.** A
  throttled inference is 46.7% slower, but only 39.9% of the run is throttled,
  so the average loss is 15.7%. Reporting only the throttled latency would
  overstate the sustained impact.
- **Hysteresis produces oscillation, not a smooth plateau.** The controller
  heats for about 58 s and cools for about 154 s per cycle. A narrower
  hysteresis band would cycle faster; a wider one would stay throttled longer.
- **A 1.19× sustained throughput gain comes from cooling, not from a faster
  clock.** The improved board uses the same 100 MHz part; it simply avoids the
  thermal limit. This is usually cheaper than more silicon.
- **The model has no leakage feedback.** Real leakage rises with temperature,
  which would make the reference board throttle earlier and stay throttled
  longer.

## Limitations

- **Simulation only.** Thermal parameters, powers and the throttle policy are
  assumptions; no board, clock or temperature was measured.
- One thermal node with constant ambient. No die, case, heatsink or airflow
  detail.
- Constant workload and constant dynamic power per state. Real inference power
  varies with layer, batch and memory activity.
- No leakage-temperature coupling, voltage droop or clock-tree effects.
- The controller is a two-point hysteresis policy, not a production DVFS
  governor. No frequency steps between 60 and 100 MHz.
- The 30-minute run and 1 s step are chosen for a readable trace. A real
  thermal time constant may be much longer, requiring hours to settle.
- Throughput is computed from reciprocal latency, not from a queued pipeline.
  Real systems may batch or drop inferences.
- No energy accounting: throttling saves power but extends the task, so the
  energy optimum is not necessarily the throughput optimum.

## References

1. Incropera, DeWitt, Bergman and Lavine, *Fundamentals of Heat and Mass
   Transfer*, 7th edition, Wiley, 2011.
2. Horowitz, *Computing's Energy Problem (and what we can do about it)*, ISSCC
   2014.
3. MICA [`src/mica/thermal.py`](../../../src/mica/thermal.py) (thermal and
   throttling simulation).
4. MICA [`14-thermal-characterization/experiments/thermal-model`](../thermal-model/)
   (open-loop thermal response).
