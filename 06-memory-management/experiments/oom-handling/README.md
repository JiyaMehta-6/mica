# Init/Inference Failure Paths and a Safe-State Policy

## Objective

Show what a fixed-size tensor-arena runtime does when memory runs out, at both
stages of its life:

1. **init failure** — `AllocateTensors` cannot fit the model's persistent
   tensors, so no inference is possible at all;
2. **inference failure** — init succeeded but an invoke exhausts the arena
   mid-schedule, after some tensors were already allocated;
3. **safe-state policy** — on failure the runtime returns an error instead of
   emitting a partial or stale output, walks the chain
   `primary model -> smaller model -> default safe output`, and recovers on the
   next successful inference.

The experiment measures the capacity thresholds that separate these zones, the
cost of falling back, the time to recovery, and the invariant **zero invalid
outputs emitted** under a workload that deliberately overruns the arena. It is
a `desktop` simulation of firmware behaviour; a firmware implementation is a
Phase 3 plan item (see Limitations).

## Background

TensorFlow Lite Micro's `MicroInterpreter` is handed one contiguous tensor
arena at construction. `AllocateTensors()` reserves the persistent tensors
first; if they do not fit, the interpreter reports an arena error and the
device never reaches inference. An `Invoke()` then needs additional scratch
for intermediate activations — that is a *different* failure with a different
recovery path: the model is loaded, but one particular working set does not
fit right now.

Both failures must obey the same output contract: **a failed invoke never
writes a result**. A naive runtime that returns whatever sits in the output
buffer emits a stale result from an earlier input (or uninitialised garbage),
which is worse than no result in safety-relevant loops. The safe-state policy
tested here is:

- roll back every allocation the failed invoke made (the arena returns to its
  pre-invoke state);
- return an error and produce the output from the chain
  `primary -> smaller model -> default safe output`;
- engage the smaller model as the resident stage only after
  `failure_threshold` consecutive primary failures (hysteresis, so one
  transient failure does not trigger a model swap);
- while degraded, probe the primary every `recovery_probe_interval` successful
  fallback inferences; a successful probe swaps the primary back in
  (recovery), a failed probe rolls back without disturbing the fallback.

The arena holds **one model's weights at a time** (weights are assumed
arena-resident, e.g. loaded or decrypted into SRAM), so a switch is a swap:
release the old model's state, place the new one. The default safe output is a
constant zero-score vector — it costs no memory and is valid by construction.

## Method

| Item | Value |
|---|---|
| Primary model | `TinyCNN`, seed 2026, 1,299 parameters, 5,196 weight bytes, 21,619 MACs |
| Fallback model | `TinyMLP` with hidden size 8, seed 2026, 547 parameters, 2,188 weight bytes, 547 MACs |
| Precision / alignment | FP32, 8-byte alignment |
| Arena accounting | init = I/O buffers + arena-resident weights; invoke = sequential-liveness schedule replayed through the allocator |
| Failure policy | rollback on failed invoke; engage fallback after 2 consecutive primary failures; probe primary every 4 successful fallback inferences |
| Capacity sweep | 10 capacities: 2,048 / 2,456 / 2,472 / 4,096 / 5,464 / 5,480 / 6,000 / 7,768 / 7,784 / 8,192 bytes |
| Workload | 20 inferences: 4 at 8,192 B (warmup), 8 at 7,000 B (overrun), 8 at 8,192 B (restored) |
| Overrun mechanism | a co-resident block of 1,192 bytes is reserved inside the same arena, then released |
| Baseline | naive runtime: no rollback, no fallback, output buffer emitted unconditionally |
| Seed | 2026 |

The overrun capacity (7,000 B) sits between the primary's init threshold and
its inference threshold, so init succeeds and *every* primary invoke in that
phase fails part-way through the schedule. Each model's thresholds are
measured twice: once in an effectively unbounded arena (high-water mark after
a successful schedule) and once by replaying the sweep at the listed
capacities.

## How to run

```bash
python -m mica run memory-management --experiment oom-handling
```

Runtime is about two seconds. Outputs `results/latest.json`,
`results/runs/<run-id>.json`, `results/metrics.csv` and
`results/figures/capacity-zones.png`, `results/figures/workload-timeline.png`.

## Results

Measured 2026-12-14, run `20261214T154812Z-89fa25ef`, desktop simulation,
Python 3.14.7, NumPy 2.5.5.

### Capacity thresholds

| Stage | Threshold | Sweep confirmation |
|---|---:|---|
| Primary init fails below | 5,472 B | fails at 5,464, init ok at 5,480 |
| Primary inference fails below | 7,776 B | init ok but invoke fails at 7,768; succeeds at 7,784 |
| Fallback init fails below | 2,464 B | fails at 2,456, init ok at 2,472 |
| Fallback inference fails below | 2,752 B | init ok but invoke fails at 2,472 |

The init threshold is **2,304 bytes below** the inference threshold: there is
a whole capacity band (5,472–7,775 B) where the device boots its model
successfully and then fails on every invoke.

### Capacity sweep (one fresh runtime per capacity)

| Capacity | Primary init | Primary inference | Fallback init | Fallback inference | Stage after init | First inference |
|---:|---|---|---|---|---|---|
| 2,048 | fail | fail | fail | fail | safe-only | safe output |
| 2,456 | fail | fail | fail | fail | safe-only | safe output |
| 2,472 | fail | fail | ok | fail | fallback | safe output (error) |
| 4,096 | fail | fail | ok | ok | fallback | fallback, degraded |
| 5,464 | fail | fail | ok | ok | fallback | fallback, degraded |
| 5,480 | ok | fail | ok | ok | primary | fallback (transient) |
| 6,000 | ok | fail | ok | ok | primary | fallback (transient) |
| 7,768 | ok | fail | ok | ok | primary | fallback (transient) |
| 7,784 | ok | ok | ok | ok | primary | primary, ok |
| 8,192 | ok | ok | ok | ok | primary | primary, ok |

### Safe-state workload

| Index | Phase | Status | Output source | Invoke failed | Rolled back | Arena change |
|---:|---|---|---|---|---:|---:|
| 0–3 | warmup | ok | primary | 0 | 0 | 0 |
| 4 | overrun | transient | fallback | 1 | 1,152 B | +7,392 B (swap out and back) |
| 5 | overrun | fallback-engaged | fallback | 1 | 1,152 B | +2,192 B (fallback placed) |
| 6–8 | overrun | degraded | fallback | 0 | 0 | 0 |
| 9 | overrun | probe-failed | fallback | 1 | 0 | +7,392 B (failed probe rolled back) |
| 10–13 | overrun / restored | degraded | fallback | 0 | 0 | 0 |
| 14 | restored | recovered | primary | 0 | 0 | +5,200 B (primary placed) |
| 15–19 | restored | ok | primary | 0 | 0 | 0 |

### Headline metrics

| Metric | Value |
|---|---:|
| Init-failure threshold (primary) | 5,472 B |
| Inference-failure threshold (primary) | 7,776 B |
| Failed inferences before fallback engages | 2 |
| Fallback switch: extra bytes placed | 2,192 B |
| Fallback switch: net arena change | −3,008 B |
| Fallback latency delta per inference | −21,072 MACs (547 vs 21,619) |
| Time to recovery after capacity restored | 2 inferences |
| Invalid outputs emitted (safe runtime) | **0** |
| Invalid outputs emitted (naive baseline) | 16 of 20 |
| Arena leak after workload (safe) | 0 B |
| Arena leak after workload (naive) | 2,304 B |
| Primary invoke failures (safe runtime) | 3 |
| Recovery probes (failed) | 2 (1) |
| Fallback agreement with primary | 0.50 |

## Observations

- **Init and inference fail at different capacities, and the gap is large.**
  The primary model's init needs 5,472 B but every invoke needs 7,776 B. A
  firmware that only checks `AllocateTensors()` will happily boot into a
  configuration where it can never produce a result — the invoke path needs
  its own capacity check and its own error handling.
- **The chain degrades in steps, and each step is measurable.** Below 2,464 B
  no model fits and the runtime lives on the constant safe output; between
  2,464 and 5,471 B the primary cannot load and the smaller model runs from
  boot; from 5,472 B the primary loads but only completes an invoke above
  7,776 B. The sweep rows show the runtime picking the right stage at each
  capacity without any invalid output.
- **The safe-state invariant holds; the naive baseline fails it.** The safe
  runtime emitted 0 invalid outputs across all 20 inferences (every emitted
  array equals the primary result, fallback result or safe constant for that
  exact input). The naive runtime, which never rolls back and always returns
  the output buffer, emitted 16 invalid outputs — every inference from the
  first overrun onward — and leaked 2,304 bytes of arena, so it never recovered
  even after capacity was restored.
- **Fallback engages after exactly the configured 2 failed inferences** and
  costs 2,192 bytes newly placed (the primary's 5,200-byte state is released,
  net −3,008 B). The degraded stage is 21,072 MACs cheaper per inference; the
  real cost of the safe state is accuracy — it agrees with the primary on only
  half of the workload inputs — plus the swap itself.
- **Recovery took 2 inferences.** The first probe (index 9) happened while the
  arena was still constrained and failed; its allocations were rolled back so
  the fallback kept running. After capacity was restored, the fallback ran two
  more inferences until the next probe (index 14) swapped the primary back in.
  Nothing after that point shows any residue of the failure episode.

## Limitations

- **Simulation, not silicon.** This is a `desktop` measurement: a Python model
  of arena bookkeeping. No MCU, no linker map, no SRAM watermark, no real
  `AllocateTensors`. A firmware implementation of this safe-state policy is a
  Phase 3 plan item; any hardware result must be recorded as `hardware` with
  board, toolchain and method, and must not be inferred from these numbers.
- **Latency is MACs, not time or cycles.** The switch cost is expressed as
  bytes reallocated and MACs per inference; a real swap also costs memcpy,
  tensor planning and possible cache/pipeline effects that are not modelled.
- **Weights are assumed arena-resident.** A flash-resident-weights build needs
  only the I/O buffers at init, which would shrink the init threshold toward
  the I/O size and widen the init/inference gap further.
- **Both models are seed-initialised reference architectures, not trained** on
  the workload, so the 0.50 agreement figure measures architectural
  consistency between a CNN and a tiny MLP, not task accuracy.
- **One seed, one workload, one pressure pattern.** The overrun is a single
  8-inference phase created by a fixed reservation; other burst lengths,
  failure thresholds and probe intervals shift the engagement and recovery
  indices.
- **The naive baseline is a strawman by construction.** It exists to show what
  the output contract forbids, not to represent any particular shipping
  runtime.
- Allocator metadata, stack, DMA buffers and operator workspaces (im2col) are
  excluded, exactly as in the domain's other experiments.

## References

1. TensorFlow Lite Micro documentation, *Interpreter and tensor arena*,
   https://ai.google.dev/edge/lite-micro (MicroInterpreter,
   `AllocateTensors()`, `Invoke()` and arena-too-small errors).
2. TensorFlow Lite Micro source, `tensorflow/lite/micro/micro_allocator.*` —
   persistent vs temporary tensor lifetime in a fixed arena.
3. ARM, *Cortex-M Devices Generic User Guide* — fault exceptions and memory
   fault handlers (escalation to a defined safe state).
4. ARM, *Memory Protection Unit* — detecting out-of-bounds arena access at
   runtime rather than trusting allocation results.
5. IEC 61508 / ISO 26262 practice: a *safe state* is defined per function; in
   inference loops the safe state is typically "no output" or a conservative
   default, never a stale value.
6. MICA [`src/mica/memory.py`](../../../src/mica/memory.py) (arena allocator
   and sequential-liveness schedule used here).
7. MICA [`docs/benchmark-methodology.md`](../../../docs/benchmark-methodology.md).
