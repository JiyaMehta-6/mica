# 15 — Numerical Correctness & Model Parity

## Scope

The same model can produce different outputs on a desktop, in a quantised
runtime, and on a microcontroller. This domain measures and explains those
differences: absolute and relative error, accumulation order, overflow,
rounding and saturation.

## Questions

- How far do integer outputs drift from float outputs, and is the drift
  acceptable for the task?
- How does accumulation order change a dot product?
- When does int32 accumulation overflow, and how is saturation handled?
- Which layers are most sensitive to quantisation?
- Can a golden reference detect an unintended numerical change?

## Planned experiments

| Experiment | Purpose | Kind |
|---|---|---|
| `float-int-parity` | Compare float and int8 forward passes layer by layer on the reference CNN | Desktop |
| `accumulation-error` | Naive, pairwise and compensated summation; error growth with length | Desktop |
| `rounding-saturation` | Exhaustive/randomised tests of rounding modes and clamp behaviour | Desktop |
| `golden-reference` | Commit known-answer vectors for the reference model | Desktop |

## Measurement notes

Report max absolute error, mean absolute error, relative error where the
denominator is safe, and task-level agreement. Do not claim bit-exactness
between different runtimes; claim it only where verified.

## Status

**Planned.** Scope documented; implementation follows the foundation release.
