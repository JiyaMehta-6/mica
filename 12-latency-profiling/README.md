# 12 — Latency & Throughput Profiling

## Scope

Measuring when inference completes, not just how large the model is: full
distributions, tail percentiles, cold start versus steady state, throughput,
layer-level attribution and deadline analysis.

## Questions

- What does the latency distribution look like beyond the mean?
- How large is the first-inference penalty, and what causes it?
- Which layers dominate inference time on the host?
- How many inferences per second can a pipeline sustain, and where is the
  bottleneck?
- What does "meets the deadline" mean empirically, and what is not proven?

## Planned experiments

| Experiment | Purpose | Kind |
|---|---|---|
| `steady-state` | Measure P50/P90/P99 with warm-up and plots; report environment | Desktop |
| `cold-vs-warm` | Compare first invocation with steady state | Desktop |
| `layer-profile` | Time forward passes per layer on the reference CNN | Desktop |
| `throughput` | Batch/streaming throughput and the effect of preprocessing | Desktop |
| `deadline-analysis` | Periodic inference simulation with jitter and overrun statistics | Desktop (simulation) |

## Measurement notes

Desktop Python timing is dominated by interpreter overhead and says nothing
about MCU cycles. Raw samples are committed so percentiles can be recomputed.
Measurements record CPU count, Python version and iteration count; no result is
presented as WCET.

## Status

**Planned.** Scope documented; implementation follows the foundation release.
