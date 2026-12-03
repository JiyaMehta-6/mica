# Steady-State Latency Distributions

## Objective

Measure the full single-inference latency distribution of three small models on
a desktop host, rather than publishing only a mean. The experiment reports cold
start, P50/P90/P99, spread, throughput and the timer overhead, and commits the
raw per-iteration samples so the percentiles can be recomputed.

## Background

Latency is a distribution, not a scalar. On a general-purpose operating system
the tail is affected by scheduling, interrupts, frequency changes and memory
behaviour. Reporting only the mean hides the tail; reporting only P99 from a
handful of samples invites over-confidence.

Every sample here is a single forward pass after a warm-up sequence. The timing
loop uses `time.perf_counter_ns` and divides out `inner_loops` repeated calls to
reduce timer overhead. The cost of timing an empty callable is measured and
reported so the reader can judge how much of the smallest model's latency is
harness overhead.

**These are desktop host measurements.** They say nothing about Cortex-M cycles,
interrupt latency, flash wait states or worst-case execution time.

## Method

| Item | Value |
|---|---|
| Models | `TinyMLP`, `TinyCNN`, `TinyDepthwiseCNN` |
| Input | One 1×1×8×8 float32 sample |
| Iterations | 400 timed samples per model |
| Warm-up | 50 calls |
| Inner loops | 5 calls per sample, divided out |
| Timer | `time.perf_counter_ns` |
| Seed | 2026 |

The input is random; its values do not affect shape or arithmetic count. The
models are freshly constructed with the seed, so absolute timings reflect this
implementation rather than the committed reference weights.

## How to run

```bash
python -m mica run latency-profiling --experiment steady-state
```

Runtime is about 3–5 seconds. Outputs `results/latest.json`,
`results/metrics.csv`, `results/artifacts/latency-samples.csv` and three
figures.

## Results

Measured 2026-12-03, run `20261203T112042Z-348a9d88`. Environment: Windows 11,
Python 3.14.7, NumPy 2.5.5, Intel64 Family 6 Model 158 Stepping 10. Timer-only
P50 overhead: **0.0002 ms** (200 ns).

| Model | Parameters | MACs | Cold ms | Mean ms | Std ms | CV | P50 ms | P90 ms | P99 ms | Throughput |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MLP | 2,179 | 2,179 | 0.058 | 0.0103 | 0.0025 | 0.242 | 0.0096 | 0.0104 | 0.0228 | 97,121/s |
| CNN | 1,299 | 21,619 | 0.453 | 0.2125 | 0.0462 | 0.217 | 0.1919 | 0.2740 | 0.3954 | 4,706/s |
| Depthwise CNN | 355 | 10,995 | 1.918 | 0.8740 | 0.0775 | 0.089 | 0.8674 | 0.9803 | 1.0432 | 1,144/s |

Observations:

- **The depthwise model is 4.5× slower than the standard CNN on the host**
  despite 49% fewer MACs and 3.7× fewer parameters. Its Python implementation
  loops over channels and executes many small matrix products, so arithmetic
  count does not predict wall-clock time. A vendor depthwise kernel could
  reverse this ranking; the point is that implementation and memory access
  matter.
- **The MLP has the heaviest tail relative to its median** (P99/P50 = 2.37)
  because its total time is close to the timer and scheduling floor. A 200 ns
  timer overhead is about 2% of its 9.6 µs median, while it is negligible for the
  depthwise model.
- **Tail ratios differ by model.** CNN P99/P50 is 2.06 and depthwise is 1.20.
  The absolute tail of the CNN (0.395 ms) is still far below the depthwise
  median (0.867 ms).
- **Cold start is separate from the tail.** The first call is 0.058 ms for the
  MLP and 1.918 ms for the depthwise model; this is initialisation, not
  steady-state behaviour, and is studied separately in `cold-vs-warm`.
- **CV is not comparable across models without the mean.** The depthwise model
  has the lowest CV but the highest absolute latency.

## Limitations

- **Desktop only.** Operating-system scheduling, Python interpreter overhead and
  NumPy kernels dominate. These numbers are not MCU latency, cycles or WCET.
- P99 from 400 samples is estimated from four observations in the tail. It is
  indicative, not a bound.
- The machine was not isolated, frequency-locked or pinned to a core. Run-to-run
  variation between invocations is expected.
- `inner_loops=5` amortises the timer but not the Python call overhead; it does
  not model a batching runtime.
- The input is a single sample with no preprocessing, sensor I/O, logging or
  power-management transitions.
- Results depend on NumPy version and CPU; the committed environment record is
  part of the result.

## References

1. Georges et al., *Statistically Rigorous Java Performance Evaluation*,
   OOPSLA 2007 (why means and single runs mislead).
2. Hoefler & Belli, *Scientific Benchmarking of Parallel Computing Systems*,
   SC15 (measurement methodology).
3. MICA [`docs/benchmark-methodology.md`](../../../docs/benchmark-methodology.md).
4. MICA [`src/mica/benchmarking.py`](../../../src/mica/benchmarking.py).
