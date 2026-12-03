# 06 — Memory Management

## Scope

Memory is usually the binding constraint on a microcontroller. This domain
covers flash and SRAM budgeting, tensor arenas, activation liveness, buffer
reuse, alignment, fragmentation and predictable out-of-memory behaviour.

## Questions

- What is the peak live activation memory of a small CNN, and how does an
  arena allocator exploit liveness?
- How much overhead do alignment and allocator metadata add?
- When does fragmentation make a feasible total budget fail in practice?
- What should firmware do when the arena is too small: fail at init, degrade, or
  recover?

## Planned experiments

| Experiment | Purpose | Kind |
|---|---|---|
| `tensor-arena` | Implement a deterministic arena allocator with liveness-based reuse; compare peak bytes | Desktop (simulation) |
| `peak-activation` | Compute layer-wise activation sizes and peak for the reference CNN | Desktop (estimate) |
| `fragmentation` | First-fit/best-fit simulations with aligned blocks; fragmentation ratios | Desktop (simulation) |
| `oom-handling` | Measure init-failure and inference-failure paths; define a safe-state policy | Desktop + firmware plan |

## Measurement notes

Clearly separate: file size, estimated activation bytes, arena bytes and
measured SRAM watermark. The Python experiments are **estimates and
simulations** unless a board reports actual usage. Alignment and allocator
overhead are explicit parameters.

## Status

**Planned.** Scope documented; implementation follows the foundation release.
