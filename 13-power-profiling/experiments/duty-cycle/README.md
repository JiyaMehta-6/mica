# Battery Life versus Inference Period

## Objective

Sweep the interval between fixed-cost inferences and show the trade-off between
battery life and detection latency. The per-inference work does not change, so
the only variable is how long the device sleeps.

## Background

If every inference costs the same `E_inf` and the device sleeps at `I_sleep`
between inferences, the mean current over a period `T` is

```
I_mean = (E_inf + V · I_sleep · (T − t_active)) / (V · T)
```

As `T` grows, the sleep charge grows linearly but is spread over a longer
period, so `I_mean` falls toward `I_sleep`. The limit is the sleep current, and
the cost of approaching it is latency: an event that arrives just after an
inference waits almost a full period.

## Method

| Item | Value |
|---|---|
| Supply | 3.3 V |
| Active per inference | 18.2 ms (5 ms sensor + 1.2 ms compute + 12 ms radio) |
| Active energy | 0.76131 mJ |
| Sleep current | 5 µA |
| Cell | 200 mAh, 0.85 derating |
| Periods | 200 ms … 300 s |
| Comparison | always-on idle at 1.2 mA |
| Seed | 2026 |

Latency is defined as the full period, a worst-case bound. The experiment is
`simulated-hardware`: all currents are assumptions.

## How to run

```bash
python -m mica run power-profiling --experiment duty-cycle
```

Runtime is under a second. Outputs `results/latest.json`, `results/metrics.csv`
and two figures.

## Results

Measured 2026-12-07, run `20261207T110915Z-f280b3ae`, simulated hardware,
Python 3.14.7, NumPy 2.5.5.

| Period | Duty | Mean current | Battery life | Latency |
|---:|---:|---:|---:|---:|
| 200 ms | 9.10% | 1.158 mA | 146.8 h | 200 ms |
| 500 ms | 3.64% | 0.4662 mA | 364.6 h | 500 ms |
| 1 s | 1.82% | 0.2356 mA | 721.5 h | 1 s |
| 2 s | 0.91% | 0.1203 mA | 1,413 h | 2 s |
| 5 s | 0.364% | 0.0511 mA | 3,325 h | 5 s |
| 10 s | 0.182% | 0.0281 mA | 6,058 h | 10 s |
| 30 s | 0.061% | 0.0127 mA | 13,400 h | 30 s |
| 60 s | 0.030% | 0.00884 mA | 19,223 h | 60 s |
| 300 s | 0.0061% | 0.00577 mA | 29,469 h | 300 s |

For comparison, an always-on MCU idling at 1.2 mA plus the same compute lasts
**17.5 h**.

Observations:

- **Duty cycling is the dominant lever.** Moving from 1 s to 60 s extends life
  from 721 h to 19,223 h, a **26.6×** gain. The cost is a 60 s worst-case
  detection latency.
- **Diminishing returns set in.** 1 s → 10 s gives 8.4×, but 10 s → 60 s gives
  only 3.2× more, and 300 s adds just 1.5× over 60 s because the mean current is
  already close to the 5 µA sleep floor.
- **Energy per inference rises with period** (0.761 → 5.711 mJ) because sleep
  charge accumulates. That is not a contradiction: total energy per cycle grows
  while energy per second falls.
- **The always-on baseline is not competitive.** 1.2 mA idle costs 240× the
  5 µA sleep current, so sleeping is essential even though each wake has a cost.
- **Latency is the real constraint.** The 300 s period looks excellent on a
  battery chart but is unusable for an event that must be reported in seconds.
  The period should come from the application's latency requirement, not from
  the battery curve.
- **The curve is model-shaped, not measured.** With constant currents the
  shape is analytic; real sleep current, wake cost and cell behaviour add
  structure.

## Limitations

- **No measurement.** The cell is not discharged and no board current is
  recorded.
- Constant active energy per inference and constant sleep current. Real wake
  transients, radio retries and temperature effects are excluded (the
  `sleep-wake` experiment isolates the wake term).
- The cell model is capacity × derating ÷ current. It has no voltage curve,
  cutoff, self-discharge, Peukert effect or temperature dependence.
- Latency is the full period. A real system might phase-lock sampling to an
  external event or use a wake-on-interrupt sensor, which changes the bound.
- Only one active-energy budget is used. A larger model or a different radio
  changes the absolute numbers, though not the qualitative trade-off.
- No energy-harvesting or recharge model.
- This is a single-node estimate, not a network lifetime calculation.

## References

1. Rakhmatov and Vrudhula, *Energy Management for Battery-Powered Embedded
   Systems*, ACM Transactions on Embedded Computing Systems, 2003.
2. Sinha and Chandrakasan, *Dynamic Power Management in Wireless Sensor
   Networks*, IEEE Design & Test of Computers, 2001.
3. Horowitz and Hill, *The Art of Electronics*, 3rd edition, Cambridge
   University Press, 2015.
4. MICA [`src/mica/power.py`](../../../src/mica/power.py) (duty-cycle and
   battery helpers).
5. MICA [`13-power-profiling/experiments/sleep-wake`](../sleep-wake/) (wake
   transient cost).
