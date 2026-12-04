# 07 — Inference Runtime & Scheduling

## Scope

The runtime around the model: interpreter lifecycle, operator registration,
invocation, periodic scheduling and real-time deadlines. The goal is to make
runtime overhead and scheduling behaviour visible with working code, while
keeping the boundary between host measurement and firmware claim explicit.

The interpreter here is a small, explicit Python runtime for the reference CNN.
The scheduler is a deterministic simulation. Neither is an MCU runtime, and
neither is presented as one.

## Questions

- What happens between `Invoke()` calls, and which costs are one-off versus
  per-inference?
- How much does operator dispatch actually cost on a real graph?
- Can periodic inference meet its deadline under jitter and competing tasks?
- What is safe to do in an interrupt versus a deferred task?

## Experiments

| Experiment | Purpose | Kind | Status |
|---|---|---|---|
| [`interpreter-lifecycle`](experiments/interpreter-lifecycle/) | Explicit 7-node graph, operator registry, prepare/invoke/reset/close costs and failure modes | Desktop | Implemented |
| [`scheduling-deadlines`](experiments/scheduling-deadlines/) | Non-preemptive fixed-priority periodic tasks, utilisation sweep, deadline misses | Simulated-hardware | Implemented |
| `rtos-integration` | FreeRTOS task/queue pattern and priority analysis | Firmware | Planned |
| `interrupt-driven` | ISR-to-task handoff and deferred inference design | Firmware | Planned |

## Measured summary

Run on 2026-12-04, Python 3.14.7, NumPy 2.5.5, desktop, plus one seeded
simulation.

**Interpreter lifecycle** (`20261204T104633Z-1b9e25cf`): the reference CNN is
rebuilt as 7 operations over 5 operator types. Build plus prepare takes
0.0668 ms. Direct `forward` takes 0.673 ms and interpreted `invoke` 0.696 ms, a
dispatch ratio of 1.034×. Logits match exactly (0.0 difference) on five seeded
samples, and `reset()` restores a clean state with identical output. The two
convolutions take 0.254 and 0.260 ms and account for 85% of traced operator
time; the dense layer takes 0.015 ms. Four failure modes — unknown operator,
invoke before prepare, missing input, invoke after close — each raise a specific
exception.

**Scheduling** (`20261204T104844Z-b6e5460d`): three tasks with periods 10, 20 and
50 ms and a base utilisation of 0.58 have zero deadline misses through 0.87
utilisation. At 1.015 utilisation, 50 of 170 jobs miss (29.4%); at 1.16, 85 of
169 (50.3%); at 1.45, 98 of 169 (58.0%). The 10 ms sensor task misses most:
32 jobs at 1.015, 65 at 1.45. Unfinished jobs at the end of the 1 s window are
reported separately (2, 19 and 36) because they are not counted as late
completions.

## What the experiments establish

- Dispatch and validation overhead for a small explicit graph is measurable but
  small at this scale (one-off prepare 0.067 ms; per-invocation overhead 3.4%).
- Convolution time at these spatial sizes is dominated by lowering and library
  call overhead, not by the MAC count, so conv1 and conv2 cost about the same.
- A periodic system can be lightly loaded and still fail once a non-preemptive
  job blocks the core; misses arrive as a cliff above roughly 100% utilisation.
- Priority ordering does not prevent starvation when jobs are non-preemptive,
  and the highest-frequency task can be the first casualty.
- Failure to count never-run jobs makes naive miss rates optimistic; unfinished
  work must be reported alongside misses.

## Important limits

- **No MCU runtime, RTOS or board.** The interpreter measures host Python; the
  scheduler is synthetic. No interrupt latency, context-switch cost, cache or
  memory pressure is included.
- The interpreter is a reference structure, not a performance-competitive
  runtime. Per-operator timers inflate short operators.
- The scheduling simulation uses fixed execution times and seeded jitter, not
  measured inference latency. Feeding real latency distributions into it is the
  next step and is not done here.
- Misses are counted only for jobs that complete late. Jobs still queued at the
  window end are reported as unfinished and are not reclassified by deadline.
- One policy, one core, three tasks, implicit deadlines. Other policies and
  shared-resource effects are out of scope.

## Status

**Implemented (desktop + simulation).** Two experiments with committed results,
figures and regression tests. RTOS integration and interrupt-driven inference
remain firmware-phase work.
