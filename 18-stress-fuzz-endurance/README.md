# 18 — Stress, Fuzz & Endurance Testing

## Scope

Long-running behaviour: continuous inference, soak tests, randomised input
generation, protocol fuzzing, leak detection, resource exhaustion, repeated
initialisation/teardown and failure-rate analysis.

## Questions

- Does memory use grow over hours of continuous inference?
- Do repeated init/teardown cycles leak buffers or handles?
- How does the system behave when the arena, queue or stack is exhausted?
- What input patterns trigger crashes or invalid outputs?
- What is the observed failure rate, and how is it bounded?

## Planned experiments

| Experiment | Purpose | Kind |
|---|---|---|
| `soak-test` | Short default soak with optional long mode; RSS and output drift tracking | Desktop |
| `input-fuzzing` | Random and adversarial inputs; shape/dtype/range violations; crash and NaN detection | Desktop |
| `resource-exhaustion` | Arena and queue saturation; defined failure behaviour | Desktop (simulation) |
| `reinitialization` | Repeated create/destroy cycles; leak and state-reset checks | Desktop |
| `failure-analysis` | Aggregate failures by category and rate with confidence intervals | Desktop |

## Measurement notes

Default runs complete in minutes; long soaks are marked `slow` and opt-in. A
soak that passes is not a proof of absence of leaks; it is evidence over a
stated duration. Report duration, iteration count and environment.

## Status

**Planned.** Scope documented; implementation follows the foundation release.
