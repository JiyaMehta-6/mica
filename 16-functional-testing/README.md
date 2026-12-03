# 16 — Functional & Regression Testing

## Scope

A deployed model is part of a firmware system. This domain covers unit and
integration tests, known-input/known-output cases, boundary conditions, golden
datasets, firmware regression and automated reporting.

## Questions

- What is the smallest test that would catch a broken preprocessing step?
- How are boundary conditions (empty window, full buffer, saturated input)
  exercised?
- How does a golden dataset prevent silent model or kernel drift?
- What should a firmware regression report contain?

## Planned experiments

| Experiment | Purpose | Kind |
|---|---|---|
| `golden-known-answer` | Build and verify a golden dataset for the reference model and preprocessing | Desktop |
| `boundary-tests` | Exhaustive boundary cases for quantisation, windows and shapes | Desktop |
| `regression-runner` | Compare new results against committed baselines with tolerances; emit a report | Desktop |
| `firmware-regression` | Serial-driven regression harness for a board build | Phase 3 hardware |

## Measurement notes

Tests assert behaviour, not exact timings. A regression threshold is documented
per metric and justified; timing regressions use percentiles with tolerance
bands. Golden files include generation metadata.

## Status

**Planned.** Scope documented; implementation follows the foundation release.
