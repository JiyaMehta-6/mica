# Short Soak Test with a Controlled Leak

## Objective

Run continuous inference over a rotating input set and check for output drift,
digest changes and Python heap growth. To show that the heap signal is not
vacuous, a second mode deliberately retains a 4 KiB array per iteration; the
clean run's growth is the actual observation.

## Background

A soak test runs the system long enough for slow effects to appear: leaks,
caches that grow, counters that wrap, numerical state that changes, or
throughput that decays. A short soak cannot prove absence of these, but it can
detect a trend and validate the instrumentation.

The controlled leak is essential. A flat heap trace is only meaningful if the
same harness would have caught a known leak. Retaining 4 KiB per iteration for
800 iterations should produce about 3.2 MiB of growth; if the trace does not see
that, it cannot be trusted for the clean run.

## Method

| Item | Value |
|---|---|
| Model | `image-tiny-cnn` |
| Iterations per mode | 800 |
| Inputs | 8 fixed seeded samples, rotated |
| Warm-up | 20 forwards |
| Heap tool | `tracemalloc`, Python allocations only |
| Controlled leak | one 1,024-element float32 array (4 KiB) per iteration |
| Expected leak | 800 × 4,096 = 3,276,800 bytes |
| Seed | 2026 |

Per iteration the model runs one forward pass, the logits are hashed with a
stable array digest, and the digest is compared with the first output for that
input. Drift is the maximum absolute logit difference from that first output.
The heap is sampled every 50 iterations after a collection.

Block latency medians are computed **after** `tracemalloc` stops. The first
NumPy `np.median` call allocates about 960 KiB of internal workspace and retains
it; computing medians inside the traced region made the clean run appear to grow
by about 1 MiB. That was a measurement artifact, not a model leak.

## How to run

```bash
python -m mica run stress-fuzz-endurance --experiment soak-test
```

Runtime is a few seconds. Outputs `results/latest.json`,
`results/metrics.csv`, `results/figures/heap-growth.png` and
`results/figures/block-latency.png`.

## Results

Measured 2026-12-03, run `20261203T113556Z-fbadd571`, desktop, Python 3.14.7.

| Mode | Iterations | Heap growth | Expected leak | Digest mismatches | Max drift | P50 iteration | P99 iteration |
|---|---:|---:|---:|---:|---:|---:|---:|
| clean | 800 | 65,552 B | 0 | 0 | 0.0 | 0.697 ms | 1.509 ms |
| controlled leak | 800 | 3,427,563 B | 3,276,800 B | 0 | 0.0 | 0.694 ms | 1.368 ms |

Observations:

- **The harness detects the known leak.** The controlled mode grew by
  3.43 MB, 1.046× the 3.28 MB of retained arrays. The small excess is the list
  of references and tracing overhead. The clean mode's growth is 52× smaller.
- **The clean run did not drift.** All 800 outputs matched the first digest for
  their input, and the maximum logit difference was exactly zero. The model is
  deterministic on a fixed input in this process.
- **Clean heap growth was 65.5 KiB over 800 iterations (about 82 bytes per
  iteration).** Part of this is the latency sample list itself (800 Python
  floats) and ordinary NumPy bookkeeping. It is far below the controlled leak
  and is not by itself evidence of a model leak.
- **The p50 latency is higher than the domain 12 steady-state result**
  (0.697 ms versus 0.192 ms). The soak pays for `tracemalloc` on every
  allocation, a SHA-256 digest per iteration and `gc.collect()` every 50
  iterations. The number is useful as a **relative** check across blocks, not as
  a replacement for the un-traced latency measurement.
- **The latency trace is flat.** Block medians do not show a warm-up slope or a
  late-run slowdown on this timescale.
- **A controlled leak is a required control.** Without it, a 65 KiB rise over
  800 iterations would be ambiguous. With it, the harness's sensitivity is
  demonstrated on the same run.

## Limitations

- **Seconds, not hours.** The default run is 800 iterations per mode. It cannot
  detect a leak that grows by a few bytes per hour, and it does not exercise
  clock rollover, flash wear or thermal effects.
- **Desktop Python only.** `tracemalloc` does not see native NumPy allocations,
  file mappings or allocator arenas. Process RSS was not measured.
- The controlled leak is a flat array retention, not a realistic model leak.
  It validates sensitivity, not the shape of a real defect.
- Timing includes tracing and hashing overhead and is not comparable to the
  un-instrumented benchmark in domain 12.
- The input set is fixed and small. A real soak should include sensor noise,
  protocol traffic and mode changes.
- A clean run is evidence over the stated duration, not proof that no leak
  exists.

## References

1. Whittaker & Arbon, *How Google Tests Software*, Addison-Wesley, 2012
   (soak and endurance testing).
2. Python documentation, `tracemalloc` (allocation tracing and overhead).
3. MICA [`12-latency-profiling`](../../../12-latency-profiling/) (un-traced
   latency distributions).
4. MICA [`docs/benchmark-methodology.md`](../../../docs/benchmark-methodology.md)
   (measurement labels and limits).
