# Wake-Up Energy versus Compute Energy

## Objective

Show that waking from deep sleep is not free, and find the inference duration at
which the wake transient stops dominating. A very short inference can spend more
energy getting ready than computing.

## Background

Three strategies are compared at one inference per second:

- **always idle** — the MCU stays awake at 1.2 mA and has no wake cost;
- **deep sleep + wake** — 5 µA sleep plus a modelled wake ramp;
- **ideal sleep** — 5 µA sleep with zero wake cost, a lower bound.

The wake ramp is modelled as an extra 3.0 mA above sleep for 5 ms. That is a
documented assumption, not a vendor number. The experiment sweeps compute
duration with the wake time fixed, then sweeps wake time with compute fixed.

## Method

| Item | Value |
|---|---|
| Supply | 3.3 V |
| Period | 1,000 ms, one inference |
| Sleep current | 5 µA |
| Idle current | 1.2 mA |
| Wake | +3.0 mA for 5 ms |
| Sensor | 0.9 mA for 5 ms |
| Compute | 8.5 mA, swept 0.5–100 ms |
| Wake sweep | 1, 2, 5, 10 ms at 2 ms compute |
| Seed | 2026 |

The break-even compute time is where wake energy equals compute energy:
`5 ms × 3.0 mA / 8.5 mA = 1.76 ms`.

## How to run

```bash
python -m mica run power-profiling --experiment sleep-wake
```

Runtime is under a second. Outputs `results/latest.json`, `results/metrics.csv`
and two figures.

## Results

Measured 2026-12-07, run `20261207T110919Z-cfa21340`, simulated hardware,
Python 3.14.7, NumPy 2.5.5.

### Compute sweep at a fixed 5 ms wake

| Compute | Deep sleep + wake | Ideal sleep | Always idle | Wake share of active | Overhead vs ideal |
|---:|---:|---:|---:|---:|---:|
| 0.5 ms | 0.09470 mJ | 0.04528 mJ | 3.967 mJ | 63.2% | +109.1% |
| 1 ms | 0.10872 mJ | 0.05930 mJ | 3.979 mJ | 53.6% | +83.3% |
| 2 ms | 0.13675 mJ | 0.08733 mJ | 4.003 mJ | 41.1% | +56.6% |
| 5 ms | 0.22085 mJ | 0.17144 mJ | 4.076 mJ | 24.2% | +28.8% |
| 10 ms | 0.36102 mJ | 0.31160 mJ | 4.196 mJ | 14.4% | +15.9% |
| 20 ms | 0.64136 mJ | 0.59194 mJ | 4.437 mJ | 7.9% | +8.3% |
| 50 ms | 1.48236 mJ | 1.43294 mJ | 5.160 mJ | 3.4% | +3.4% |
| 100 ms | 2.88404 mJ | 2.83462 mJ | 6.364 mJ | 1.7% | +1.7% |

### Wake-time sweep at 2 ms compute

| Wake | Wake energy | Overhead vs ideal |
|---:|---:|---:|
| 1 ms | 0.00990 mJ | +11.3% |
| 2 ms | 0.01980 mJ | +22.6% |
| 5 ms | 0.04950 mJ | +56.6% |
| 10 ms | 0.09900 mJ | +113.2% |

Observations:

- **The break-even is 1.76 ms.** Below it, wake energy exceeds compute energy.
  At 0.5 ms compute the wake ramp alone is 63% of the active energy and adds
  109% over ideal sleep.
- **Wake overhead fades quickly.** By 20 ms compute it is 8.3%; by 100 ms it is
  1.7%. If the model already takes tens of milliseconds, wake tuning buys little.
- **Deep sleep still beats staying idle everywhere tested.** At 20 ms compute it
  uses 14.5% of the always-idle energy; at 100 ms, 45.3%. The saving shrinks
  because a fixed sleep baseline becomes a larger share of a longer active
  cycle, not because sleeping stops helping.
- **A 10 ms wake can more than double the cost above ideal sleep** at 2 ms
  compute. Wake time is a first-class energy parameter.
- **Optimising sub-millisecond inference is pointless if wake costs 5 ms.** The
  energy conversation should move to the power state machine, not the kernel.
- **These are model numbers.** The 3.0 mA × 5 ms wake is an assumption; a real
  regulator, oscillator and sensor warm-up would need measurement.

## Limitations

- **No measurement.** Wake current and duration are assumptions.
- Wake is modelled as a rectangular current above sleep. Real wake has several
  phases: regulator settle, clock start, peripheral init and sensor warm-up.
- The always-idle comparison uses a constant 1.2 mA and no wake cost. A real
  always-on MCU may have a different idle current and its own periodic work.
- One period (1 s), one sensor cost and one compute current. Different
  combinations shift the absolute numbers.
- Battery life is not reported here; the experiment focuses on per-cycle energy
  shares. See `duty-cycle` for life estimates.
- No temperature, voltage droop or converter efficiency variation.
- The ideal-sleep lower bound is not implementable; it exists to quantify the
  wake penalty.

## References

1. Sinha and Chandrakasan, *Dynamic Power Management in Wireless Sensor
   Networks*, IEEE Design & Test of Computers, 2001.
2. Horowitz and Hill, *The Art of Electronics*, 3rd edition, Cambridge
   University Press, 2015 (regulator and clock start-up behaviour).
3. MICA [`src/mica/power.py`](../../../src/mica/power.py) (power-state
   accounting).
4. MICA [`13-power-profiling/experiments/energy-model`](../energy-model/)
   (full-cycle state budget).
