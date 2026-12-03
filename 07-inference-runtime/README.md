# 07 — Inference Runtime & Scheduling

## Scope

The runtime around the model: interpreter lifecycle, operator registration,
memory preparation, invocation scheduling, RTOS integration, interrupt-driven
work and real-time deadlines. The goal is to make runtime overhead and
scheduling behaviour visible.

## Questions

- What happens between `Invoke()` calls, and which costs are one-off versus
  per-inference?
- How does operator registration affect binary size and startup?
- Can periodic inference meet its deadline under jitter and competing tasks?
- What is safe to do in an interrupt versus a deferred task?

## Planned experiments

| Experiment | Purpose | Kind |
|---|---|---|
| `interpreter-lifecycle` | Python model of create/prepare/invoke/teardown with operator registry; measure phase costs | Desktop (simulation) |
| `deadline-scheduling` | Periodic inference simulator with jitter, overruns and deadline-miss statistics | Desktop (simulation) |
| `rtos-integration` | FreeRTOS task/queue pattern and priority analysis | Phase 3 firmware |
| `interrupt-driven` | ISR-to-task handoff and deferred inference design | Phase 3 firmware |

## Measurement notes

The Python lifecycle simulator measures host overhead only; it is used to
reason about structure. Firmware claims require cycle counters or GPIO timing
with the toolchain recorded.

## Status

**Planned.** Scope documented; implementation follows the foundation release.
