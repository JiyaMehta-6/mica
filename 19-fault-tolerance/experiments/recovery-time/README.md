# Recovery Time after a Fault by Strategy and Model Size

## Objective

After a watchdog reset or a detected fault, the system is down for a while.
This experiment models the recovery path and measures how long it takes to get
back to producing inferences, for three recovery strategies and four model
sizes. It also converts recovery time into missed 20 ms inference slots — the
number a control loop actually cares about.

## Background

"Recovery" means different things depending on what failed and how much state
was lost:

- **Cold boot** — full reset. Boot ROM, bootloader, firmware init, copy the model
  from flash into RAM, verify it, warm up. The model's size directly sets the
  load and verify time.
- **Task restart** — the inference task crashed but the RTOS and RAM survived.
  Restart the task, reinitialise buffers, warm up. The model stays resident.
- **Warm standby** — a second, already-initialised instance takes over. Only a
  switch and a short warm-up.

The interesting quantity is not just the mean. A control loop with a 20 ms
period misses `floor(recovery / 20 ms)` deadlines, so the tail (P95/P99) matters
more than the average.

## Method

| Item | Value |
|---|---|
| Strategies | cold with CRC, cold without CRC, cached task restart, standby |
| Model sizes | 0.1, 1, 4, 16 MB |
| Trials per cell | 400 |
| Stage jitter | lognormal, σ = 0.12, independent per stage |
| Inference period | 20 ms |
| Seed | 2026 |

Stage assumptions:

| Stage | Time |
|---|---:|
| Boot ROM | 4 ms |
| Bootloader | 12 ms |
| Firmware init | 22 ms |
| Flash read bandwidth | 20 MB/s |
| CRC-32 bandwidth | 80 MB/s |
| Warm-up (cold) | 8 ms |
| Task restart | 2 ms |
| Buffer reinit | 3 ms |
| Warm-up (cached) | 7 ms |
| Standby switch | 1.5 ms |

These are documented assumptions, not measurements of a specific board. This is
a `simulated-hardware` experiment.

## How to run

```bash
python -m mica run fault-tolerance --experiment recovery-time
```

Runtime is a few seconds. Outputs `results/latest.json`, `results/metrics.csv`
and two figures.

## Results

Measured 2026-12-06, run `20261206T143511Z-8ec52a8a`, simulated hardware,
Python 3.14.7, NumPy 2.5.5.

P50 / P99 recovery time (ms):

| Model size | Cold + CRC | Cold, no CRC | Cached | Standby |
|---:|---:|---:|---:|---:|
| 0.1 MB | 52.3 / 60.2 | 51.0 / 60.1 | 12.0 / 14.4 | 8.6 / 10.6 |
| 1 MB | 109.2 / 126.5 | 96.4 / 113.8 | 12.0 / 14.4 | 8.5 / 10.8 |
| 4 MB | 295.4 / 363.1 | 248.4 / 319.8 | 12.1 / 14.6 | 8.5 / 10.5 |
| 16 MB | **1036.8** / 1311.8 | 846.9 / 1120.5 | **12.1** / 14.6 | **8.6** / 11.1 |

| Metric | Value |
|---|---:|
| Cold 0.1 MB P50 | 52.26 ms |
| Cold 16 MB P50 | 1036.79 ms |
| Cold 16 MB P99 | 1311.78 ms |
| Cached P50 (any size) | 12.07 ms |
| Standby P50 (any size) | 8.58 ms |
| Cold / cached speed-up at 16 MB | 85.9× |
| CRC overhead at 16 MB | 192.6 ms |
| Lost slots, cold 16 MB (mean) | 51.9 |
| Lost slots, cached (mean) | 0.0 |

Observations:

- **Cold boot scales almost linearly with model size.** The fixed stages sum to
  46 ms; a 16 MB model adds 800 ms of flash load and 200 ms of CRC, for a P50
  just over one second. An 0.1 MB model is 52 ms. The fixed boot cost dominates
  only for small models.
- **The integrity check is expensive at scale.** Verifying 16 MB at 80 MB/s adds
  200 ms, and the measured mean difference is 192.6 ms (jitter explains the gap
  from the nominal 200 ms). It buys the zero-silent-corruption result in the
  fault-injection experiment. The trade-off is explicit: 200 ms of downtime for
  a guaranteed parameter check.
- **Cached recovery does not depend on model size.** The model stays in RAM, so
  restarting the task costs 12 ms at 0.1 MB or 16 MB. That is under one 20 ms
  inference period: no slot is lost in the mean.
- **Standby is the fastest and the least general.** 8.6 ms is below half an
  inference period even at the P99, but it requires a second initialised instance
  and enough RAM for it — often unavailable on a microcontroller.
- **Tail latency matters.** The 16 MB cold P99 is 1.31 s against a 1.04 s P50,
  about 26% longer. A control loop sized on the mean would miss its deadline
  almost every time at the tail.
- **Missed slots expose the real cost.** Cold boot of a 16 MB model loses about
  52 inferences on average; cached and standby lose none. For a 50 Hz loop, a
  one-second stall is 50 missed control updates, not a rounding error.
- **Cached recovery assumes RAM survives.** A watchdog or brown-out reset
  usually clears RAM, so the cached path is only realistic for a task-level
  restart. A chip reset falls back to cold boot.

## Limitations

- **Documented stage times, not measurements.** Real boot ROM, bootloader, flash
  part, RTOS and cache behaviour can differ by an order of magnitude. These
  numbers are a model, labelled simulated hardware.
- Flash read at 20 MB/s and CRC at 80 MB/s are assumptions; neither is measured.
  Real flash has erase-block, page and cache effects, and real CRC throughput
  depends on the implementation.
- Stage jitter is independent lognormal per stage. Real stages are correlated
  (a slow flash read also delays verification) and can have multi-modal stalls.
- No cache warming, prefetch, DMA overlap, parallel verification, compressed
  model or partial reload is modelled.
- Cached and standby are assumed to keep the model resident; RAM pressure and
  the cost of a second instance are not accounted for.
- Lost slots are `floor(recovery / 20 ms)` with no queue carry-over, deadline
  phase or backlog drain.
- Only four sizes and three strategies; no interpolation beyond them.
- No energy cost, wear cost or user-visible outage duration is modelled.
- Simulated hardware only.

## References

1. Tanenbaum and Bos, *Modern Operating Systems*, 4th edition, Pearson, 2014
   (boot, restart and recovery).
2. Koopman, *Embedded Systems Design* (watchdog and reset behaviour).
3. MICA [`src/mica/faults.py`](../../../src/mica/faults.py) (staged recovery
   model and percentile summary).
4. MICA [`19-fault-tolerance/experiments/fault-injection`](../fault-injection/)
   (why the CRC check exists).
