# Latency versus Clock Frequency with Non-Scaling Work

## Objective

Show why raising the clock does not speed up a workload proportionally. Sweep
the clock ratio and the fraction of work that does not scale with frequency,
and report latency, throughput and asymptotic speed-up.

## Background

A workload has a part that executes on the core and a part that waits on
memory, a bus or a fixed transaction. Only the first scales with clock:

```
latency(f) = base · (m + (1 − m) · f_ref / f)
```

`m` is the non-scaling fraction. At `m = 0` speed-up is linear in frequency; at
`m = 1` the clock is irrelevant. The asymptotic speed-up at infinite frequency
is `1 / m`, which is a hard ceiling no clock increase can pass.

## Method

| Item | Value |
|---|---|
| Reference clock | 64 MHz |
| Base latency | 10 ms at the reference clock |
| Clock ratios | 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0 |
| Non-scaling fractions | 0, 0.2, 0.4, 0.6, 0.8 |
| Settings | 35 |
| Seed | 2026 |

This is a `simulated-hardware` model. The host clock was not changed; no
physical frequency scaling was measured.

## How to run

```bash
python -m mica run thermal-characterization --experiment frequency-scaling
```

Runtime is under a second. Outputs `results/latest.json`, `results/metrics.csv`
and two figures.

## Results

Measured 2026-12-06, run `20261206T142036Z-218f605b`, simulated hardware,
Python 3.14.7, NumPy 2.5.5.

| Non-scaling share | Latency at 0.5× | Latency at 2× | Speed-up at 2× | Maximum possible |
|---:|---:|---:|---:|---:|
| 0% | 20.0 ms | 5.0 ms | 2.000× | unbounded |
| 20% | 18.0 ms | 6.0 ms | 1.667× | 5.00× |
| 40% | 16.0 ms | 7.0 ms | 1.429× | 2.50× |
| 60% | 14.0 ms | 8.0 ms | 1.250× | 1.67× |
| 80% | 12.0 ms | 9.0 ms | 1.111× | 1.25× |

At the reference clock every case is 10 ms, by construction.

Observations:

- **A 2× clock gives a 2× speed-up only for pure compute.** With 40% fixed work
  the gain is 1.43×; with 80% it is 1.11×, only 11% for doubling the clock.
- **The ceiling is `1/m`.** For 80% fixed work no clock, however high, can beat
  1.25×. This is a structural limit, not a tuning problem.
- **Halving the clock is less painful for memory-bound code.** Latency rises
  2.0× at 0% fixed work but only 1.2× at 80%, because the fixed part is
  unaffected. The same asymmetry caps the upside.
- **Throughput follows latency inversely.** At 2× and 40% fixed work it rises
  from 100 to 142.9 inferences/s, not 200.
- **A frequency sweep is not a throughput benchmark.** The model assumes the
  memory system keeps its latency; if it does not, the real curve is worse.
- **The model is analytic, not measured.** It is useful for choosing where to
  optimise: first reduce the fixed fraction, then raise the clock.

## Limitations

- **No hardware clock was changed.** This is a formula, not a measurement, and
  is labelled simulated hardware.
- A single fixed non-scaling fraction per case. Real kernels have a mix that
  changes with working-set size, cache state and batch size.
- Memory latency is assumed constant in seconds. In reality it is often quoted
  in cycles, so raising the clock can make the *relative* stall worse.
- No cache effects, prefetching, pipelining, instruction-level parallelism or
  voltage/frequency pairs.
- Latency is a single number; no distribution, tail or contention is modelled.
- The base latency is arbitrary. Absolute values matter only as a scale.
- No energy or thermal coupling; the sustained-performance experiment supplies
  that separately.

## References

1. Hennessy and Patterson, *Computer Architecture: A Quantitative Approach*,
   6th edition, Morgan Kaufmann, 2017 (memory walls and frequency scaling).
2. Horowitz, *Computing's Energy Problem (and what we can do about it)*, ISSCC
   2014.
3. MICA [`src/mica/thermal.py`](../../../src/mica/thermal.py) (latency and
   power scaling models).
4. MICA [`14-thermal-characterization/experiments/sustained-performance`](../sustained-performance/)
   (thermal throttling with the same workload model).
