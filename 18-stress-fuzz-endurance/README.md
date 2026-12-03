# 18 — Stress, Fuzz & Endurance Testing

## Scope

Long-running behaviour: continuous inference, soak tests, randomised input
generation, protocol fuzzing, leak detection, resource exhaustion, repeated
initialisation/teardown and failure-rate analysis.

The experiments here run the **reference software path** on a desktop host. They
are short enough for CI and deliberately include controls: a known controlled
leak, a known weight mutation and a known broken candidate elsewhere in the
repository, so a passing or failing signal can be checked against something
whose answer is known.

## Questions

- Does memory use grow over continuous inference?
- Do repeated init/teardown cycles leak buffers or handles?
- How does the system behave when the arena, queue or stack is exhausted?
- What input patterns trigger crashes or invalid outputs?
- What is the observed failure rate, and how is it bounded?

## Experiments

| Experiment | Purpose | Kind | Status |
|---|---|---|---|
| [`input-fuzzing`](experiments/input-fuzzing/) | 4,000 numeric, extreme, non-finite and malformed inputs; failure rates with Wilson intervals | Desktop | Implemented |
| [`resource-exhaustion`](experiments/resource-exhaustion/) | Arena saturation and recovery; drop-oldest/drop-newest/backpressure queue comparison | Desktop (simulation) | Implemented |
| [`reinitialization`](experiments/reinitialization/) | 200 load/forward/destroy cycles; output determinism and Python heap trend | Desktop | Implemented |
| [`soak-test`](experiments/soak-test/) | 800 iterations plus a controlled 3.2 MiB leak to validate leak sensitivity | Desktop | Implemented |
| `failure-analysis` | Aggregate failures by category over longer campaigns with confidence intervals | Desktop | Planned |

## Measured summary

Run on 2026-12-03, Python 3.14.7, NumPy 2.5.5, desktop.

**Input fuzzing** (`20261203T113123Z-530a251d`): 4,000 cases, 250 failures,
rate 0.0625 (Wilson 95% CI 0.0554–0.0704). All failures are inputs near the
float32 maximum (±3e38), which overflow the convolution and produce non-finite
logits in 250/250 cases. NaN and infinity inputs propagate without exceptions.
Both malformed-shape categories were rejected with `ValueError` in 250/250
cases. An empty batch is accepted and returns shape `(0, 3)`.

**Resource exhaustion** (`20261203T113201Z-6303d144`): all ten arena scenarios
fail with exactly one `MemoryError` and recover to one full-capacity free block
after freeing. A 64-byte arena holds four 16-byte blocks; a 1,024-byte arena
holds 64. In the queue simulation, drop-oldest and drop-newest each deliver 600
of 800 offered items and drop 195; backpressure delivers the same 600 but blocks
195 production attempts instead of dropping. All policies reach the capacity of
eight items.

**Re-initialisation** (`20261203T113302Z-0166f1ba`): 200 reload cycles produced
identical logits every time (max difference 0.0); a deliberate `0.5` weight
mutation changed logits by 0.673, and a fresh load restored a zero difference.
The Python heap rose by 27.6 KiB over the run (145 bytes/cycle), far below the
~5.2 KiB model, so there is no evidence of one retained model per cycle. Median
load time was 5.08 ms.

**Soak test** (`20261203T113556Z-fbadd571`): 800 clean iterations produced zero
digest mismatches and zero output drift. The controlled leak retained 3.28 MB
and the trace saw 3.43 MB (1.046× the expected size); the clean run grew by
65.5 KiB, 52× less. Block latency stayed flat. A measurement artifact was found
and fixed: the first `np.median` call allocates ~960 KiB, so block statistics
are now computed after tracing stops.

## What the experiments establish

- Failure behaviour at resource limits can be defined and checked; these
  simulations do it for an arena and a queue.
- The reference CNN has **no overflow guard** on inputs near the float32
  maximum. That is a real limitation of this implementation, not a hypothetical.
- Reload resets state deterministically in this path, and a small residual
  Python heap slope exists without evidence of model retention.
- A leak detector without a positive control is weak; the controlled leak makes
  the clean result interpretable.

## Important limits

- **Desktop software only.** No MCU, RTOS, compiler or hardware endurance run.
  A soak that passes here is evidence over seconds, not hours.
- `tracemalloc` sees Python allocations, not native buffers or process RSS.
- The arena and queue are simulations; the queue is not a thread-safe ring
  buffer and does not model blocking calls or priority inversion.
- The fuzz campaign uses one model, one input shape and simple distributions.
- Failure rates are bounded by the number of cases run; a 4,000-case campaign
  cannot rule out a rare defect.
- A clean soak is not proof that no leak exists.

## Status

**Implemented (desktop).** Four experiments with committed results, figures and
regression tests, including positive controls for leak detection and state
reset. Longer campaigns, protocol-level fuzzing and board endurance runs remain
planned for the hardware phase.
