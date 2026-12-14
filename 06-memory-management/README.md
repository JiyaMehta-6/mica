# 06 — Memory Management

## Scope

Memory is usually the binding constraint on a microcontroller. This domain
covers flash and SRAM budgeting, tensor arenas, activation liveness, buffer
reuse, alignment, fragmentation and predictable out-of-memory behaviour.

## Questions

- What is the peak live activation memory of a small CNN, and how does an arena
  allocator exploit liveness?
- How much overhead do alignment and allocator metadata add?
- When does fragmentation make a feasible total budget fail in practice?
- What should firmware do when the arena is too small: fail at init, degrade, or
  recover?

## Experiments

| Experiment | Purpose | Kind | Status |
|---|---|---|---|
| [`peak-activation`](experiments/peak-activation/) | Per-layer activation sizes, sequential-liveness peak, arena high-water and weight bytes for three models at FP32/FP16/INT8 | Desktop (estimate) | Implemented |
| [`fragmentation`](experiments/fragmentation/) | First-fit/best-fit simulation on a deterministic trace plus an adversarial case where policy decides success | Desktop (simulation) | Implemented |
| `oom-handling` | Init-failure and inference-failure paths; safe-state policy | Desktop + firmware plan | Implemented (desktop) |

## Measured summary

FP32 estimates with 8-byte alignment (run `20261203T111723Z-7d8d62a7`):

| Model | Parameters | Weight bytes | Peak live activations | Naive sum | Arena high-water |
|---|---:|---:|---:|---:|---:|
| MLP | 2,179 | 8,716 | 512 | 528 | 512 |
| CNN | 1,299 | 5,196 | 2,304 | 4,432 | 2,560 |
| Depthwise CNN | 355 | 1,420 | 4,608 | 9,296 | 4,864 |

The depthwise model has 3.7× fewer weights than the standard CNN but a 2× larger
FP32 activation peak, because its padded layers keep a 6×6 map at 16 channels.
Weight count and activation memory are independent budgets.

The fragmentation simulation shows that a capacity slightly above the observed
peak live demand (1,856 vs 1,816 bytes) still fails one allocation due to holes.
A 1.25× margin succeeds. In the adversarial trace, first-fit fails and best-fit
succeeds with identical total free memory.

The safe-state simulation (run `20261214T154812Z-89fa25ef`) separates the two
failure stages for a fixed-size tensor-arena runtime: init fails below 5,472 B
while inference fails below 7,776 B for the primary model. Under a deliberate
overrun the safe-state policy emitted zero invalid outputs and zero arena leak,
engaged the smaller fallback after 2 failed inferences, and recovered 2
inferences after capacity was restored; a naive baseline without rollback
emitted 16 invalid outputs and leaked 2,304 bytes.

## Important limits

Everything here is an **estimate or a simulation**. There is no heap watermark,
linker map or measured SRAM usage. Operator workspaces (im2col), allocator
metadata, stack and DMA buffers are excluded. A firmware result must be recorded
as `hardware` with board, toolchain and measurement method, and must not be
inferred from these numbers.

## Status

**Implemented (desktop estimates/simulations).** Three experiments with
committed results, figures, allocator tests and regression tests. The
out-of-memory safe-state policy is simulated on the desktop in
[`oom-handling`](experiments/oom-handling/); its firmware implementation and
hardware watermark measurement remain planned.
