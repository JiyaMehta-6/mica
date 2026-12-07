# Mutation Testing of Inference, Quantisation and Arena Behaviour

## Objective

Measure how much a behavioural test suite actually constrains the system under
test. Thirteen small corruptions are injected one at a time into the reference
CNN, the affine quantiser and the tensor-arena simulator. A corruption is
**killed** if any test fails; a **survivor** is behaviour the suite does not
notice.

The experiment compares two suites:

1. **Invariant suite** — shapes, parameter/MAC counts, label accuracy,
   confidence floor, probability simplex, stable softmax, quantisation
   round-trip error, best-fit allocation and coalescing.
2. **Numeric suite** — the invariants plus exact comparisons of logits and
   probabilities against a pristine golden vector.

The difference is the point: label-only assertions can pass while the numbers
underneath them drift.

## Background

A test can pass for the wrong reason. If a suite only checks that an image is
classified correctly, then a flipped bias, a halved convolution width or a
temperature-scaled softmax may all survive as long as the argmax is unchanged.
Mutation testing makes that weakness visible by deliberately changing behaviour
and re-running the suite.

This is **runtime mutation testing**: mutants are applied with context managers
(`unittest.mock.patch` and small state save/restore blocks), not by rewriting
source files. The working tree is never left mutated. It is closer to fault
injection than to a line-coverage tool, and it measures this experiment's fixed
behavioural suite, not the repository's entire pytest suite.

## Method

| Item | Value |
|---|---|
| Model | `image-tiny-cnn`, 1,299 parameters, 21,619 MACs |
| Evaluation data | 90 synthetic 8×8 images, 30 per class, seed 99 |
| Invariant tests | 10 |
| Numeric tests | 12 |
| Mutants | 13 |
| Seeds | 2026 |
| Measurement | desktop |

The golden logits and probabilities are computed once from the pristine model
before any mutant is applied. The numeric tests then require the pipeline to
reproduce them within `1e-5` (logits) and `1e-6` (probabilities).

Mutants cover: leaky and negated ReLU; softmax without the max-shift, with a
temperature of 2, and without normalisation; a convolution that drops every
second column; max pooling instead of global average; a flipped classifier bias;
parameter and MAC counts that omit biases; a halved quantisation scale;
truncation instead of rounding; and best-fit allocation forced to first-fit.

## How to run

```bash
python -m mica run functional-testing --experiment mutation-testing
```

Runtime is about a second. Outputs `results/latest.json`, `results/metrics.csv`
and two figures.

## Results

Measured 2026-12-07, run `20261207T102828Z-331c9596`, desktop, Python 3.14.7,
NumPy 2.5.5.

| Suite | Tests | Mutants killed | Mutation score | Survivors |
|---|---:|---:|---:|---:|
| Invariant only | 10 | 8 / 13 | **0.615** | 5 |
| Invariant + numeric | 12 | 13 / 13 | **1.000** | 0 |

| Mutant | Invariant suite | First killing test |
|---|---|---|
| Leaky ReLU | **survives** | — |
| Negated ReLU | killed | `golden_predictions`, `confidence_floor` |
| Softmax without max-shift | killed | `stable_softmax` |
| Softmax at temperature 2 | **survives** | — |
| Unnormalised softmax | killed | `probability_simplex` |
| Convolution drops every second column | **survives** | — |
| Max instead of average pooling | **survives** | — |
| Flipped classifier bias | **survives** | — |
| Parameter count omits biases | killed | `parameter_count` |
| MAC count loses one operation | killed | `mac_count` |
| Halved quantisation scale | killed | `quantisation_roundtrip` |
| Truncating quantiser | killed | `quantisation_roundtrip` |
| Best-fit forced to first-fit | killed | `best_fit_succeeds` |

Kills by test in the numeric suite:

| Test | Mutants killed |
|---|---:|
| `golden_probabilities` | 7 |
| `golden_logits` | 5 |
| `quantisation_roundtrip` | 2 |
| `parameter_count`, `mac_count`, `probability_simplex`, `golden_predictions`, `confidence_floor`, `stable_softmax`, `best_fit_succeeds` | 1 each |
| `output_shape`, `coalescing` | 0 |

Observations:

- **Label accuracy is weak protection.** Flipping the classifier bias, changing
  pooling, or dropping half the convolution columns left all 90 predictions
  correct. The model is confident and the classes are well separated, so the
  argmax absorbs large numeric changes. The invariant suite scored only 0.615.
- **Numeric golden values close the gap.** Adding exact logit and probability
  comparisons killed all five survivors. The strongest single test was
  `golden_probabilities` with seven kills, because every mutant that changes the
  forward pass also changes the probability vector.
- **Probability tests catch softmax drift that label tests miss.** Temperature
  2.0 survives every label, confidence-floor and simplex assertion, but not an
  exact probability comparison.
- **Two tests killed no mutant.** `output_shape` and `coalescing` are still
  meaningful invariants, but this mutant set contains no shape-breaking or
  coalescing-breaking corruption. A zero kill count means "not targeted here",
  not "useless".
- **Dedicated tests are efficient.** A single quantisation round-trip test kills
  both quantisation mutants; a single adversarial allocation test kills the
  first-fit mutant. Broad output comparisons are powerful but do not replace
  targeted invariant checks.
- **The mutation score is a property of the suite, not the model.** The same
  model and same mutants produce 0.615 or 1.000 depending only on which
  assertions are present.

## Limitations

- Thirteen curated mutants, not an exhaustive or source-level mutation
  operator set.
- The suite is defined inside this experiment, not the repository's pytest
  suite. A passing mutation run does not imply full test coverage.
- Runtime patching can miss mutants that only matter under concurrency, C code
  or a different backend.
- Golden values are tied to the committed model and synthetic evaluation set;
  changing the model requires regenerating them.
- A surviving mutant can be an equivalent mutant or a behaviour the suite is
  not meant to constrain. Survivors are reviewed, not automatically treated as
  defects.
- Desktop NumPy only; no MCU, compiler optimisation or timing behaviour.
- Mutation testing is not a substitute for code review, numerical analysis or
  hardware tests.

## References

1. Hamlet, *Testing Programs with the Aid of a Compiler*, IEEE TSE, 1977.
2. DeMillo, Lipton and Sayward, *Hints on Test Data Selection*, Computer, 1978.
3. Jia and Harman, *An Analysis and Survey of the Development of Mutation
   Testing*, IEEE TSE, 2011.
4. MICA [`src/mica/mutation.py`](../../../src/mica/mutation.py) (runtime mutant
   harness).
5. MICA
   [`16-functional-testing/experiments/golden-known-answer`](../golden-known-answer/)
   (golden-file testing).
