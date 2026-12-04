# Periodic Scheduling and Deadline Misses

## Objective

Simulate three periodic tasks on a single core and measure how deadline misses
and response times change as execution demand grows. The workload is a small
embedded pattern: sample a sensor, run inference, and send telemetry.

## Background

Consider three tasks with fixed periods and bounded execution times:

| Task | Period | Execution | Priority |
|---|---:|---:|---:|
| sensor | 10 ms | 2 ms | 1 (highest) |
| inference | 20 ms | 6 ms | 2 |
| telemetry | 50 ms | 4 ms | 3 (lowest) |

The base utilisation is `2/10 + 6/20 + 4/50 = 0.58`. At 58% load a schedule has
plenty of slack. As execution times scale up, utilisation approaches and passes
1.0. The scheduler here is **non-preemptive fixed priority**: a job runs to
completion once started, and a lower-priority telemetry job can delay a
higher-priority release. Deadlines are implicit: each job must finish before its
next release, i.e. within one period.

This is a deterministic simulation of the scheduling policy. It is not an RTOS,
and it does not model interrupts, context-switch cost, cache or a board.

## Method

| Item | Value |
|---|---|
| Tasks | 3 |
| Duration | 1,000 ms per run |
| Execution scales | 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5 |
| Jitter | seeded uniform ±10% per job |
| Policy | non-preemptive fixed priority |
| Deadline | release + period |
| Seed | 2026 |

The same seeded generator drives every scale in sequence, so the jitter draws
differ between scales. The simulation stops at 1,000 ms without draining the
ready queue. A job released but not completed in the window is counted as
**unfinished**, not as a deadline miss; its deadline may still be in the future.
Miss rate uses released jobs as the denominator.

## How to run

```bash
python -m mica run inference-runtime --experiment scheduling-deadlines
```

Runtime is under a second. Outputs `results/latest.json`, `results/metrics.csv`,
`results/figures/miss-rate-vs-utilisation.png` and
`results/figures/response-time-vs-utilisation.png`.

## Results

Measured 2026-12-04, run `20261204T104844Z-b6e5460d`, simulated, seed 2026.

| Scale | Utilisation | Released | Completed | Unfinished | Misses | Miss rate | Max response |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.50 | 0.290 | 170 | 170 | 0 | 0 | 0.0% | 6.26 ms |
| 0.75 | 0.435 | 170 | 170 | 0 | 0 | 0.0% | 9.49 ms |
| 1.00 | 0.580 | 170 | 170 | 0 | 0 | 0.0% | 12.67 ms |
| 1.25 | 0.725 | 170 | 170 | 0 | 0 | 0.0% | 18.32 ms |
| 1.50 | 0.870 | 170 | 170 | 0 | 0 | 0.0% | 22.00 ms |
| 1.75 | 1.015 | 170 | 168 | 2 | 50 | 29.4% | 143.39 ms |
| 2.00 | 1.160 | 169 | 150 | 19 | 85 | 50.3% | 66.69 ms |
| 2.50 | 1.450 | 169 | 133 | 36 | 98 | 58.0% | 345.16 ms |

Per-task misses at the overloaded points:

| Scale | Sensor | Inference | Telemetry |
|---:|---:|---:|---:|
| 1.75 | 32 | 5 | 13 |
| 2.00 | 48 | 36 | 1 |
| 2.50 | 65 | 33 | 0 |

Observations:

- **There is a cliff, not a gradual slope.** Every scale up to 0.87 utilisation
  has zero misses. At 1.015 the system misses 50 of 170 jobs (29.4%). Once
  demand exceeds capacity, backlog accumulates and late completions compound.
- **The highest-priority task misses first and most.** At scale 1.75 the sensor
  has 32 misses, because it is re-released every 10 ms and cannot catch up once
  a lower-priority job blocks the core. By scale 2.5 the sensor misses 65 jobs.
  Priority only orders the ready queue; it does not preempt a running job.
- **Inference misses lag the sensor.** Inference has a 20 ms period, four times
  the slack per job. It misses 5 jobs at scale 1.75, then 36 at 2.0 as the
  backlog reaches it.
- **Telemetry is starved last but shows the blocking effect.** It has the lowest
  priority and the longest period, so it misses 13 jobs at 1.75 and then only 1
  at 2.0: fewer telemetry jobs complete inside the window at all. The `0` at 2.5
  does not mean telemetry is healthy; it means its jobs mostly never run.
- **Max response is not monotonic** (143.39 ms at 1.75, 66.69 ms at 2.0). The
  simulation stops at 1,000 ms without draining, and the seeded jitter sequence
  differs per scale. A very late job that completes just inside the 1.75 window
  sets a high maximum; at 2.0 more jobs are still queued when the window closes
  (19 unfinished) and are not measured. The maximum response is a property of
  the observed window, not a bound.
- **Miss rate is a lower bound.** Only late *completions* are counted as misses.
  Jobs left in the queue at the end of the window are reported separately as
  unfinished (2, 19 and 36). A production analysis must count those whose
  deadlines have already passed, which would raise the overload miss rates.

## Limitations

- **Simulation only.** No RTOS, interrupt controller, timer, context switch,
  cache or board. Execution times are synthetic constants, not measured.
- Non-preemptive fixed priority is one policy. Preemptive priority, rate
  monotonic, EDF and round robin behave differently.
- Implicit deadlines equal to periods. Firm or soft deadlines with other
  semantics need a different accounting rule.
- Jitter is independent per job and uniform; real releases may be bursty or
  correlated with sensor interrupts.
- The ready queue can grow without bound in overload; memory and queue overflow
  are not modelled.
- The simulation ends at a fixed window. Response-time maxima and unfinished
  counts are sensitive to where that window falls.
- Only three tasks and one core. Shared resources, priority inversion, mutexes
  and interrupt latency are not included.

## References

1. Liu and Layland, *Scheduling Algorithms for Multiprogramming in a Hard
   Real-Time Environment*, JACM 1973.
2. Buttazzo, *Hard Real-Time Computing Systems*, chapters on fixed-priority and
   non-preemptive scheduling.
3. FreeRTOS, *Task scheduling* and *Queue* documentation.
4. MICA [`src/mica/runtime.py`](../../../src/mica/runtime.py) (scheduler).
5. MICA [`12-latency-profiling`](../../../12-latency-profiling/) (measured
   inference latency distributions that would feed the execution times).
