# 16 — Functional & Regression Testing

## Scope

A deployed model is part of a firmware system. This domain covers unit and
integration tests, known-input/known-output cases, boundary conditions, golden
datasets, model regression and automated reporting.

The experiments here test the **reference software path**. They are desktop
runs. Firmware regression on a board requires a serial harness, a target build
and a recorded hardware environment; that part is still planned.

## Questions

- What is the smallest test that would catch a broken preprocessing step?
- How are boundary conditions (empty window, full buffer, saturated input)
  exercised?
- How does a golden dataset prevent silent model or kernel drift?
- What should a regression report contain?
- Which checks catch a change that accuracy does not?
- How much does a passing test suite actually constrain the implementation?

## Experiments

| Experiment | Purpose | Kind | Status |
|---|---|---|---|
| [`golden-known-answer`](experiments/golden-known-answer/) | Record deterministic inputs/outputs with provenance, reload and verify, and measure drift sensitivity | Desktop | Implemented |
| [`boundary-tests`](experiments/boundary-tests/) | Execute 34 edge cases across quantisation, arenas, datasets and model/golden I/O | Desktop | Implemented |
| [`regression-runner`](experiments/regression-runner/) | Score seven real candidates against a baseline with accuracy, agreement, logit and checksum gates; emit Markdown/CSV | Desktop | Implemented |
| [`mutation-testing`](experiments/mutation-testing/) | Inject 13 runtime corruptions and measure which behavioural tests kill them | Desktop | Implemented |
| `firmware-regression` | Serial-driven regression harness for a board build | Phase 3 hardware | Planned |

## Measured summary

Run on 2026-12-03, Python 3.14.7, NumPy 2.5.5, desktop.

**Golden known-answer** (`20261203T112458Z-2a577d88`): 24 samples, exact float32
match on recompute, digest match, tolerance pass at `1e-6`, and tamper
detection. A one-weight perturbation is invisible at `1e-8`, caught by the
digest but not the tolerance at `1e-7`, and caught by both from `1e-6` upward.
No perturbation in the sweep changed a prediction, so accuracy would have
reported "no change" for every row.

**Boundary tests** (`20261203T112547Z-e9ba8dd7`): 34/34 cases pass across
quantisation (11), arena (11), datasets (6) and model/golden I/O (6). The suite
found one real defect: a negative arena request was silently aligned to zero.
`ArenaAllocator.allocate` now raises `ValueError` for `size < 0`.

**Regression runner** (`20261203T112653Z-18ed02c8`): baseline accuracy 0.9583 on
120 samples. Of seven candidates only the baseline passes. `weights-round-3dp`
and `one-weight-1e-3` stay inside the logit tolerance but fail the checksum
gate; `weights-int8` and `input-4bit` exceed the logit tolerance while keeping
accuracy; `zero-conv2` fails every gate. Accuracy alone caught only the
deliberately broken candidate.

**Mutation testing** (`20261207T102828Z-331c9596`): 13 runtime corruptions are
injected one at a time into the CNN, quantiser and arena. A 10-test invariant
suite kills only **8 / 13** (score **0.615**). Five mutants survive: leaky ReLU,
temperature-2 softmax, a convolution that drops every second column, max
pooling instead of mean, and a flipped classifier bias. Adding two exact golden
comparisons (logits within `1e-5`, probabilities within `1e-6`) kills all
**13 / 13** (score **1.000**). Label accuracy is weak protection: the five
survivors all keep every one of 90 predictions correct.

## What a regression report should contain

Based on the measurements above, a useful report includes:

1. The baseline artifact identity (checksum), dataset, seed and sample count.
2. Every gate with its threshold, not just a final pass/fail.
3. Per-candidate accuracy, prediction agreement and numerical deviation.
4. A distinct "artifact changed" reason, separate from "output drifted".
5. The failing rows retained, even when the overall run fails.
6. Provenance that distinguishes desktop, simulation and hardware.

## Important limits

- **No firmware execution.** These are Python reference-path tests. A compiled
  kernel can differ in summation order, rounding and exception behaviour.
- Golden and regression thresholds are specific to the committed float32 path
  and the synthetic fixture. They are not universal acceptance criteria.
- The boundary suite checks documented edges; it is not exhaustive.
- Accuracy on 120 easy synthetic samples is not a generalisation estimate.
- A passing checksum proves identity, not behavioural correctness. A passing
  tolerance proves neither.

## Status

**Implemented (desktop).** Four experiments with committed results, golden
files, reports, figures and regression tests. Board-driven firmware regression
remains planned for the hardware phase.
