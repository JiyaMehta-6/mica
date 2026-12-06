# Lumped Thermal Model and Time-to-Throttle

## Objective

Model a board as one thermal node and show what thermal resistance and heat
capacity each control. Sweep resistance, capacitance and load power, then report
steady-state temperature, the thermal time constant and the time to cross an
85 °C throttle threshold.

## Background

A single-node model is the smallest useful thermal description. With thermal
resistance `R` (K/W) and heat capacity `C` (J/K):

```
C · dT/dt = P − (T − T_amb) / R
```

The steady state is `T_amb + P · R`, the time constant is `R · C`, and the exact
response is

```
T(t) = T_inf + (T_0 − T_inf) · exp(−t / (R·C))
```

Time-to-threshold follows directly. Resistance sets where the temperature ends
up; capacitance sets how long it takes to get there.

## Method

| Item | Value |
|---|---|
| Ambient | 25 °C |
| Resistance sweep | 15, 25, 40 °C/W |
| Capacitance sweep | 4, 8, 16 J/°C |
| Power sweep | 1, 2, 3, 4 W |
| Default R, C | 25 °C/W, 8 J/°C (τ = 200 s) |
| Throttle threshold | 85 °C |
| Duration | 1,200 s |
| Seed | 2026 |

`R` and `C` are documented assumptions for an unspecified board, not measured
values. The experiment is labelled `simulated-hardware`.

## How to run

```bash
python -m mica run thermal-characterization --experiment thermal-model
```

Runtime is a few hundred milliseconds. Outputs `results/latest.json`,
`results/metrics.csv` and two figures.

## Results

Measured 2026-12-06, run `20261206T142116Z-b4f60cc6`, simulated hardware,
Python 3.14.7, NumPy 2.5.5.

### Resistance at 4 W, C = 8 J/°C

| R (°C/W) | τ (s) | Steady state | Time to 85 °C | Final at 1,200 s |
|---:|---:|---:|---:|---:|
| 15 | 120 | 85.0 °C | never (asymptote) | 84.997 °C |
| 25 | 200 | 125.0 °C | **183.3 s** | 124.75 °C |
| 40 | 320 | 185.0 °C | **150.4 s** | 181.24 °C |

### Capacitance at 4 W, R = 25 °C/W

| C (J/°C) | τ (s) | Steady state | Time to 85 °C |
|---:|---:|---:|---:|
| 4 | 100 | 125.0 °C | 91.6 s |
| 8 | 200 | 125.0 °C | 183.3 s |
| 16 | 400 | 125.0 °C | 366.5 s |

### Power at R = 25 °C/W, C = 8 J/°C

| Power | Steady state | Time to 85 °C |
|---:|---:|---:|
| 1 W | 50.0 °C | never |
| 2 W | 75.0 °C | never |
| 3 W | 100.0 °C | 321.9 s |
| 4 W | 125.0 °C | 183.3 s |

The threshold power for this geometry is `(85 − 25) / 25 = 2.4 W`.

Observations:

- **Resistance sets the steady state, capacitance sets the delay.** Doubling C
  doubles time-to-threshold (91.6 → 183.3 → 366.5 s) while leaving the final
  temperature at 125 °C.
- **Better cooling does not always delay throttling at fixed power.** R = 40
  reaches 85 °C sooner (150 s) than R = 25 (183 s) because its larger steady
  state gives a steeper initial rise. It is still worse overall: 185 °C final
  against 125 °C. A lower R both lowers the final temperature and, in this
  case, delays the crossing.
- **The 15 °C/W board sits exactly at the threshold.** Its steady state is
  85 °C, so it approaches but never crosses. A design with zero margin is
  fragile: any extra watt or warmer ambient crosses it.
- **There is a threshold power.** Below 2.4 W the default board never reaches
  85 °C; at 3 W it takes 322 s and at 4 W 183 s.
- **The response is exponential, not linear.** Early heating is fast, then it
  slows toward the steady state. That is why time-to-threshold shrinks as power
  rises but never reaches zero.
- **This is a model, not a board.** The numbers are only as meaningful as the
  assumed R and C.

## Limitations

- **One node.** No die-to-case, case-to-heatsink or PCB gradient; no hotspot.
- **No measurement.** R and C are assumptions. A real board needs a
  thermocouple or thermal camera and a known power input.
- Constant power from t = 0. No warm-up, load profile, fan curve or airflow
  change.
- No temperature-dependent leakage, clock or voltage. Leakage growth would
  accelerate heating on real silicon.
- No heatsink, enclosure, orientation, altitude or ambient variation.
- The throttle threshold is a single number; real policies have hysteresis and
  multiple trip points.
- The 1,200 s window is arbitrary. A larger C or lower power may need longer to
  show the asymptote.
- No statistical spread across boards.

## References

1. Incropera, DeWitt, Bergman and Lavine, *Fundamentals of Heat and Mass
   Transfer*, 7th edition, Wiley, 2011 (lumped capacitance and time constant).
2. Horowitz, *Computing's Energy Problem (and what we can do about it)*, ISSCC
   2014 (power density and thermal limits).
3. MICA [`src/mica/thermal.py`](../../../src/mica/thermal.py) (thermal model).
4. MICA [`14-thermal-characterization/experiments/sustained-performance`](../sustained-performance/)
   (throttling with a feedback controller).
