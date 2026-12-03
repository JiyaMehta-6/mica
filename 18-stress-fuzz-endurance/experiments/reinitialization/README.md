# Repeated Re-initialisation

## Objective

Load, run and destroy the reference model repeatedly, checking two properties:
the output must be identical after every reload, and the Python heap must not
grow as if a model were retained each cycle. A separate state-reset case mutates
a loaded model and verifies that a fresh load restores the baseline.

## Background

Firmware often initialises and tears down a model more than once: wake from
sleep, switch modes, reload a model after an update, or recover from an error.
Two failure modes matter:

- **Stale state.** A global buffer, cached activation or partially initialised
  layer survives teardown and changes the next run's output.
- **Retention.** Each cycle leaves a reference behind, so the heap grows until
  the device resets.

A reload from disk is a strong reset test because it rebuilds every layer and
copies every parameter. The output comparison detects stale state; the heap
trace looks for monotonic growth. Neither alone is sufficient: identical output
does not prove that memory was released, and a flat heap does not prove that the
state was reset.

## Method

| Item | Value |
|---|---|
| Model | `image-tiny-cnn` |
| Cycles | 200 |
| Warm-up cycles | 10 (used for the growth baseline) |
| Heap sampling | every 10 cycles plus the last |
| Heap tool | `tracemalloc`, Python allocations only |
| Input | one fixed 1×1×8×8 float32 sample |
| Seed | 2026 |

Each cycle loads the model from the committed file, runs one forward pass,
compares the logits with the first cycle, then deletes the model and samples the
heap. The model is deleted **before** sampling so every reading excludes a live
model; otherwise the final reading would drop by one model and fake a leak.

The reset case mutates one weight by `0.5`, records the output change, reloads a
fresh model and compares it with the original baseline.

## How to run

```bash
python -m mica run stress-fuzz-endurance --experiment reinitialization
```

Runtime is about 2 seconds. Outputs `results/latest.json`,
`results/metrics.csv`, `results/figures/heap-across-cycles.png` and
`results/figures/load-time-across-cycles.png`.

## Results

Measured 2026-12-03, run `20261203T113302Z-0166f1ba`, desktop, Python 3.14.7.

| Metric | Value |
|---|---:|
| Cycles | 200 |
| Max output difference across cycles | 0.0 |
| Reset difference after reload | 0.0 |
| Effect of the `0.5` weight mutation | 0.673 logit units |
| Python heap growth | 27,645 bytes |
| Growth per cycle | 145 bytes |
| Peak traced heap | 384,433 bytes |
| Median load time | 5.08 ms |
| Maximum load time | 8.90 ms |

Heap samples rose from 2,424 bytes at cycle 0 to 32,242 bytes at cycle 199.
The increase is close to linear at about 145 bytes per cycle.

Observations:

- **Reload is deterministic.** Every one of the 200 cycles produced exactly the
  same logits, and the fresh model after a deliberate mutation also matched the
  baseline exactly. No stale activation or cached state survived teardown.
- **The mutation was large enough to see.** Adding `0.5` to one weight moved the
  logits by 0.673, so the reset comparison is not a no-op test that would pass
  even if the reload were ignored.
- **The heap slope is small but monotonic.** 145 bytes per cycle is far below
  the size of a retained model (the reference CNN has 1,299 float32 parameters,
  about 5.2 KiB), so this is not "one model leaked per cycle". It is consistent
  with interpreter, NumPy and tracing bookkeeping. A longer run with process RSS
  is needed before calling it a leak or clearing it.
- **The load time is stable.** Median 5.08 ms, maximum 8.90 ms. The tail is
  host scheduling noise; loading is not on the inference hot path after
  initialisation.
- **`tracemalloc` is not RSS.** It reports Python allocations. Native NumPy
  buffers and allocator arenas may be invisible, so a flat trace is not a
  complete leak proof.

## Limitations

- **Desktop only.** This is not an MCU init/deinit test, and Python object
  lifetime differs from static or arena allocation in firmware.
- `tracemalloc` excludes native memory and file mappings. Process RSS was not
  measured.
- The heap slope over 200 cycles cannot distinguish a slow leak from allocator
  or interpreter warm-up; an hours-long run is required.
- The model is small. A larger model makes a retained reference easier to see,
  but it also changes allocator behaviour.
- The reset test mutates one weight position. A stale buffer that affects only
  another layer or a different input could escape.
- Load time includes file I/O and is a host measurement, not flash read time.

## References

1. Nethercote & Seward, *Valgrind: A Framework for Heavyweight Dynamic Binary
   Instrumentation*, PLDI 2007 (memory error and leak detection).
2. Python documentation, `tracemalloc` (Python allocation tracing and its
   limits).
3. MICA [`src/mica/reference_models.py`](../../../src/mica/reference_models.py)
   (model loading and manifest).
4. MICA [`docs/benchmark-methodology.md`](../../../docs/benchmark-methodology.md).
