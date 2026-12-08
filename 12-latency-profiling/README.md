# 12 — Latency & Throughput Profiling

## Scope

Measuring when inference completes, not just how large the model is: full
distributions, tail percentiles, cold start versus steady state, throughput and
layer-level attribution. Every result in this domain is a **desktop host**
measurement unless explicitly labelled otherwise. Desktop Python timing is not
microcontroller latency, cycles or WCET.

## Questions

- What does the latency distribution look like beyond the mean?
- How large is the first-inference penalty, and is it consistent?
- Which layers dominate inference time on the host?
- How many inferences per second can a simple pipeline sustain?
- What does "meets the deadline" mean empirically, and what is not proven?

## Experiments

| Experiment | Purpose | Kind | Status |
|---|---|---|---|
| [`steady-state`](experiments/steady-state/) | P50/P90/P99, spread, cold start, throughput and raw samples for three models | Desktop | Implemented |
| [`cold-vs-warm`](experiments/cold-vs-warm/) | First-call versus steady-state latency over 20 independent trials | Desktop | Implemented |
| [`layer-profile`](experiments/layer-profile/) | Per-layer latency attribution and comparison with MAC share on the reference CNN | Desktop | Implemented |
| [`measurement-variance`](experiments/measurement-variance/) | Bootstrap P99 intervals versus sample count, session drift, MDE and seed noise | Desktop | Implemented |
| `throughput` | Batch/streaming throughput and preprocessing effects | Desktop | Planned |
| `deadline-analysis` | Periodic inference simulation with jitter and overrun statistics | Desktop (simulation) | Planned |

## Measured summary

From `steady-state` (400 samples per model, 50 warm-up calls, run
`20261203T112042Z-348a9d88`):

| Model | P50 | P90 | P99 | Throughput |
|---|---:|---:|---:|---:|
| MLP | 0.0096 ms | 0.0104 ms | 0.0228 ms | 97,121/s |
| CNN | 0.1919 ms | 0.2740 ms | 0.3954 ms | 4,706/s |
| Depthwise CNN | 0.8674 ms | 0.9803 ms | 1.0432 ms | 1,144/s |

The depthwise model is 4.5× slower than the standard CNN on the host despite
half the MACs, because its Python channel loop has low arithmetic intensity.
This is an implementation result, not evidence that depthwise convolution is
inherently slower.

`cold-vs-warm` finds a median first-call penalty of 1.33× (0.255 ms vs
0.192 ms), with a maximum of 2.78× across 20 trials. `layer-profile` finds that
conv1 and conv2 have nearly equal median latency (0.0715 vs 0.0773 ms) despite
conv2 carrying 86% of the MACs; im2col and memory movement dominate.

`measurement-variance` (`20261207T110553Z-8acaf6b1`) shows how fragile small
benchmarks are. The relative P99 bootstrap width is 0.106 at 25 samples, is still
0.193 at 200, and only falls to **0.029** at 2,000 — a 0.272× reduction, but not
monotonic along the way because one or two outliers represent the tail early on.
Across 8 sessions the P50 CV is 1.54% and the P99 CV 6.16%, with P99 ranges of
0.232 ms versus a within-session P50 interval of 0.010 ms. Two near-identical
inputs have paired P50 and P99 differences of 0.0027 ms and 0.0356 ms whose 95%
intervals both include zero; detecting a real 0.05 ms P50 effect would need 296
samples per group. Six training seeds give accuracy std 0.0091, below the 0.0117
binomial standard error of the 60-sample test set.

## Measurement notes

- Raw per-iteration samples are committed under
  `experiments/steady-state/results/artifacts/latency-samples.csv`.
- Results record CPU, Python and NumPy versions; P99 from a few hundred samples
  is an estimate, not a bound.
- No result is a worst-case execution time. WCET requires target instrumentation
  and a documented analysis method.
- Cold-start ratios describe host initialisation and must not be applied as a
  multiplier to firmware steady-state timings.

## Status

**Implemented (desktop).** Four experiments with committed results, figures and
regression tests. Streaming throughput and deadline/jitter simulation remain
planned; hardware latency measurement is out of scope until a board result can be
recorded as `hardware`. The capstone in Domain 10 contains the first explicit
deadline simulation, and it is labelled `simulated_*`.
