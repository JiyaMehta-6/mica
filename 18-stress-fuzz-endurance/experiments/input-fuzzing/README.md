# Input Fuzzing

## Objective

Send a large number of numeric, extreme, non-finite and malformed inputs through
the reference CNN and measure three things separately: arithmetic failures on
finite inputs, exceptions on non-finite inputs, and silent acceptance of
malformed shapes. The campaign found a real limit: inputs near the float32
maximum overflow the convolution and produce non-finite logits.

## Background

Fuzzing checks the behaviour a normal test set never reaches. For an embedded
inference path the interesting classes are:

- **finite but extreme** values that can overflow a float32 accumulator,
- **NaN and infinity**, which may legitimately propagate but must not crash the
  arithmetic path,
- **malformed shapes and channels**, which must be rejected before they reach a
  kernel,
- **unusual but valid dtypes**, such as float16, integer and boolean inputs.

The oracle is deliberately split by category. Treating a NaN input that produces
a NaN output as a failure would hide real crashes; treating a valid finite input
that produces infinity as acceptable would hide overflow. The experiment states
the expectation per class and counts violations.

## Method

| Item | Value |
|---|---|
| Model | `image-tiny-cnn` |
| Cases per category | 250 |
| Categories | 16 |
| Total cases | 4,000 |
| Batch sizes | 1, 2, 4 (chosen per case) |
| Seed | 2026 |
| Failure oracle | finite → finite `(batch, 3)` logits; non-finite → no exception; malformed → `ValueError`/`TypeError` |
| Interval | Wilson score, 95% |

NumPy `RuntimeWarning`s are suppressed inside the non-finite categories because
NaN arithmetic is intentional there. Every case is counted; warnings are not
silently turned into passes.

## How to run

```bash
python -m mica run stress-fuzz-endurance --experiment input-fuzzing
```

Runtime is a few seconds. Outputs `results/latest.json`,
`results/metrics.csv` and `results/figures/fuzz-results-by-category.png`.

## Results

Measured 2026-12-03, run `20261203T113123Z-530a251d`, desktop, Python 3.14.7.

Overall: **4,000 cases, 250 failures, failure rate 0.0625** (Wilson 95% CI
0.0554–0.0704).

| Category | Kind | Accepted | Rejected | Failures | Non-finite outputs |
|---|---|---:|---:|---:|---:|
| uniform_unit | finite | 250 | 0 | 0 | 0 |
| normal | finite | 250 | 0 | 0 | 0 |
| large_magnitude (σ=1e4) | finite | 250 | 0 | 0 | 0 |
| extreme_magnitude (σ=1e30) | finite | 250 | 0 | 0 | 0 |
| zeros | finite | 250 | 0 | 0 | 0 |
| ones | finite | 250 | 0 | 0 | 0 |
| denormal (1e-40) | finite | 250 | 0 | 0 | 0 |
| near_float32_max (±3e38) | finite | 0 | 0 | **250** | 250 |
| float16 dtype | finite | 250 | 0 | 0 | 0 |
| bool dtype | finite | 250 | 0 | 0 | 0 |
| empty batch | finite | 250 | 0 | 0 | 0 |
| int64 dtype | finite | 250 | 0 | 0 | 0 |
| NaN | non-finite | 250 | 0 | 0 | 250 |
| +infinity | non-finite | 250 | 0 | 0 | 250 |
| wrong rank `(b, 8, 8)` | malformed | 0 | 250 | 0 | — |
| wrong channels `(b, 3, 8, 8)` | malformed | 0 | 250 | 0 | — |

Observations:

- **Float32 overflow is real and unguarded.** Every near-maximum input produced
  non-finite logits. The convolution accumulates products of large activations
  and weights without a range check or saturation step. A deployment that cannot
  bound its input must add validation or use a wider accumulator; the reference
  path does not.
- **Extreme but not near-maximum values survived.** Inputs with σ=1e30 produced
  finite logits on this 8×8 model. The margin is implementation- and
  weight-dependent, not a safe operating range. Extrapolating "1e30 works" to a
  different model would be wrong.
- **Non-finite inputs propagate without raising.** NaN and infinity inputs
  produced NaN logits in all 250 cases each, and no exceptions. That is a
  defensible numerical convention, but a production pipeline still needs a
  policy for rejecting the output.
- **Malformed shapes are rejected loudly.** Both wrong-rank and wrong-channel
  inputs raised `ValueError` in every case, so they do not reach the arithmetic
  unnoticed.
- **Dtype flexibility is incidental.** float16, int64 and bool inputs were
  accepted and produced finite outputs. The experiment records this, but it is
  not a contract; callers should pass float32 and not rely on implicit casting.
- **An empty batch is accepted** and returns shape `(0, 3)`. That is useful for
  a streaming pipeline with an empty work item, provided downstream code handles
  zero rows.
- **The Wilson interval matters.** With 250 failures in 4,000 cases the point
  estimate is 6.25%, but the plausible rate is 5.5–7.0%. Reporting only the
  point estimate would overstate precision.

## Limitations

- **Desktop NumPy path.** A compiled kernel may overflow at different points,
  flush denormals differently, or trap on invalid operations.
- The campaign uses one model, one input shape and one weight set. Overflow
  thresholds depend on all three.
- Random finite inputs are drawn from simple distributions. Structured
  adversarial inputs (for example all-max values in one channel) can be worse
  than Gaussian tails.
- Malformed cases cover shape and channel errors, not every invalid dtype or
  non-contiguous layout.
- The oracle accepts NaN propagation for non-finite inputs. That is a modelling
  choice; a safety-critical pipeline may require rejection instead.
- A 4,000-case campaign bounds the observed failure rate, not the absence of a
  rarer defect.

## References

1. Sutton, Greene & Amini, *Fuzzing: Brute Force Vulnerability Discovery*,
   Addison-Wesley, 2007.
2. NumPy documentation, *Floating point error handling* and `errstate`.
3. IEEE 754-2019, *Standard for Floating-Point Arithmetic* (overflow and NaN
   propagation).
4. MICA [`docs/benchmark-methodology.md`](../../../docs/benchmark-methodology.md)
   (failure rates and intervals).
