# Cold Start versus Warm Latency

## Objective

Quantify the first-inference penalty for the reference CNN and check whether it
is a consistent property or a one-off process effect. A fresh model is loaded
for each trial; the first forward pass is timed, then a warm-up period and 100
steady-state samples follow.

## Background

The first inference after initialisation often costs more than later ones. On a
desktop host the causes include Python object creation, first-touch page faults,
allocator growth and CPU cache warming. On a microcontroller the analogous
effects are flash-cache misses, instruction-cache misses and one-time arena
setup. They are related but not the same, and a desktop ratio must not be
transferred as a firmware number.

A single cold measurement is easily dominated by scheduling noise. Repeating the
whole cold-then-warm sequence over independent trials gives a distribution and
shows whether the penalty persists.

## Method

| Item | Value |
|---|---|
| Model | `image-tiny-cnn` loaded from the committed reference file |
| Trials | 20 independent loads |
| Cold measurement | First forward pass after construction |
| Warm measurement | 20 warm-up calls, then 100 timed calls |
| Input | One 1×1×8×8 float32 sample |
| Seed | 2026 |
| Excluded | Model file load and process start-up |

For each trial the experiment records the cold call, warm P50, warm mean and
warm P99. The cold/warm ratio uses the warm P50, which is less sensitive to
outliers than the mean.

## How to run

```bash
python -m mica run latency-profiling --experiment cold-vs-warm
```

Runtime is under a second. Outputs `results/latest.json`, `results/metrics.csv`
and `results/figures/cold-vs-warm-trials.png`.

## Results

Measured 2026-12-03, run `20261203T112047Z-7d1f9e9c`, desktop, Python 3.14.7,
NumPy 2.5.5.

| Statistic | Value |
|---|---:|
| Trials | 20 |
| Cold median | 0.255 ms |
| Cold maximum | 0.534 ms |
| Warm P50 median | 0.192 ms |
| Cold/warm median ratio | 1.33× |
| Cold/warm maximum ratio | 2.78× |
| Warm P50 spread across trials | 0.006 ms |

Per-trial ratios were mostly between 1.29× and 1.60×, with three trials above
1.6× and a maximum of 2.78× on the first trial. Warm P50 was stable at
0.189–0.196 ms across all 20 trials.

Observations:

- **There is a consistent first-call penalty of about 33%.** The median cold
  call is 0.255 ms versus 0.192 ms warm, and 18 of 20 trials are above 1.29×.
- **The first trial is the worst.** It combines the first model load, first
  NumPy buffer allocations and first call into the convolution path. Later cold
  calls still pay per-model allocation but benefit from a warm process.
- **Cold start is not a stable constant.** The maximum is 2.1× the median. A
  single measurement would have reported anything from 0.25 to 0.53 ms.
- **Warm P50 is stable** (0.006 ms spread, about 3% of the median), which is why
  the ratio varies mostly with the cold call.
- **The ratio is not a WCET multiplier.** It describes host initialisation; it
  cannot be applied to a microcontroller's steady-state execution time.

## Limitations

- **Desktop only.** These effects are Python/OS effects, not flash or
  instruction-cache behaviour on a target.
- The model file is read from disk each trial; the OS page cache makes later
  reads cheap. File I/O is excluded from the timed call but can still affect
  process state.
- Twenty trials are enough to see the distribution shape but not to estimate a
  rare worst case.
- The warm sequence always follows the cold call, so the first warm sample may
  still carry residual initialisation effects. The 20-call warm-up is intended
  to absorb this.
- No CPU pinning or frequency control was used.

## References

1. Mytkowicz et al., *Producing Wrong Data Without Doing Anything Obviously
   Wrong!*, ASPLOS 2009 (process and environment effects).
2. MICA [`docs/benchmark-methodology.md`](../../../docs/benchmark-methodology.md).
3. MICA [`src/mica/benchmarking.py`](../../../src/mica/benchmarking.py).
