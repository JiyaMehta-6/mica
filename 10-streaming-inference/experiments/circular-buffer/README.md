# Circular Buffer Semantics and Cost

## Objective

Verify a fixed-capacity ring buffer against a reference `deque` on random
streams, then measure the steady-state push cost and the memory footprint of the
backing array.

## Background

A streaming front end needs a buffer with bounded memory and predictable
behaviour when the consumer falls behind. A ring buffer keeps a fixed array plus
a start index and a count:

- **not full**: append at `(start + count) mod capacity`;
- **full**: overwrite the oldest sample, advance start, increment a drop count;
- **read**: copy the newest `n` samples in chronological order, wrapping if
  necessary.

The overwrite policy is a choice. Alternatives are to block the producer, drop
the newest sample, or signal an overrun to the application. This experiment uses
overwrite-oldest because it keeps the most recent window available, which is
usually what a real-time feature extractor wants.

## Method

| Item | Value |
|---|---|
| Capacity | 256 samples |
| Pushes per sequence | 10,000 |
| Sequences | 5 independent random streams |
| Element type | float32 |
| Reference | `collections.deque(maxlen=256)` |
| Timing | steady-state full buffer, 120 samples × 500 inner loops |
| Seed | 2026 |

Correctness compares the final retained samples and the overwrite count. A
separate small buffer is used to probe underrun (`latest` with fewer samples than
capacity) and the wrap point.

## How to run

```bash
python -m mica run streaming-inference --experiment circular-buffer
```

Runtime is a few seconds. Outputs `results/latest.json`, `results/metrics.csv`
and `results/figures/push-latency.png`.

## Results

Measured 2026-12-04, run `20261204T111504Z-a7db87bf`, desktop, Python 3.14.7,
NumPy 2.5.5.

| Metric | Value |
|---|---:|
| Capacity | 256 samples |
| Backing array | 1,024 B (float32) |
| Sequences | 5 |
| Pushes per sequence | 10,000 |
| Expected overwrites | 48,720 |
| Retained-sample mismatches | 0 |
| Underrun read | 5 samples |
| Push P50 | 826.1 ns |
| Push P99 | 2,571 ns |
| Push rate at P50 | 1.21 M pushes/s |

The small-buffer wrap probe retained values `3.0 … 10.0` after eleven pushes
into a capacity-8 buffer, exactly the newest eight values.

Observations:

- **The ring buffer matches `deque(maxlen)` exactly.** All 256 retained samples
  match on every sequence and the drop counter equals 10,000 − 256 = 9,744 per
  sequence. The earlier comparison used a 1e-12 tolerance and reported 256
  mismatches purely because the buffer stores float32 while the reference was
  float64; the committed run compares at float32 precision.
- **Overwrite-oldest is a stable steady state.** Once full, every push discards
  one old sample and retains 256. There is no growth and no unbounded queue.
- **The footprint is tiny and fixed.** A 256-sample float32 buffer is 1 KiB.
  The Python object overhead is not part of that number; on an MCU the array
  would be statically allocated.
- **Push cost is hundreds of nanoseconds in Python.** The measured P50 is 826 ns
  and P99 2,571 ns, about 1.2 M pushes/s. This is a host method-call cost, not an
  embedded cycle count. A C implementation on a Cortex-M would be a handful of
  instructions plus a store.
- **Underrun returns what exists, not an error.** Reading 8 samples from a
  5-sample buffer returns 5. A caller that needs a full window must check
  `is_full` before running the detector.

## Limitations

- **Python/NumPy host implementation.** No interrupt, DMA, ISR-to-thread
  hand-off, lock, memory barrier or real-time scheduler is involved.
- The timing includes Python attribute access and method dispatch. It is not
  comparable to a C ring buffer on an MCU.
- No concurrent producer/consumer. A real ISR-shared buffer needs atomic index
  updates or a critical section.
- Only the overwrite-oldest policy is measured. Blocking, drop-newest and
  overrun-signalling policies are not compared.
- The float32 representation is assumed for the byte count; a 16-bit or int8
  stream would halve or quarter it.
- Correctness is checked on random Gaussian values, not on adversarial NaN,
  Inf or subnormal streams. NaN handling is covered in the missing-samples
  experiment at the window level.

## References

1. Lamport, *Proving the Correctness of Multiprocess Programs*, IEEE TSE 1977
   (bounded queues and concurrency).
2. Linux kernel, *Circular Buffers* documentation (ring buffer variants).
3. MICA [`src/mica/streaming.py`](../../../src/mica/streaming.py)
   (`CircularBuffer`, window helpers).
4. MICA [`10-streaming-inference/experiments/missing-samples`](../missing-samples/)
   (NaN and corruption behaviour at the window level).
