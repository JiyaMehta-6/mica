# Accumulation Error versus Summation Order

## Objective

Measure how float32 rounding error grows with the number of terms in a dot
product, and how much three summation orders change it. The reference is a
float64 dot product on exactly the same inputs, so only accumulation order is
under test.

## Background

A dot product accumulates products into a register. If the accumulator is much
larger than a later term, that term can be lost:

```
acc = 1.0e7
acc += 1.0        # no change in float32 at this magnitude
```

The standard remedies are:

- **naive** — add terms in order, one rounding per addition;
- **pairwise** — split the vector in half recursively, halving the depth;
- **Kahan/Neumaier** — carry a compensation term for the bits lost each step.

Error is normalised by `sum(|a_i · b_i|)`, which keeps a near-zero true sum from
inflating the ratio. Two input distributions are used: mixed-sign standard
normal, where cancellation helps, and all-positive absolute normal, where it
cannot.

## Method

| Item | Value |
|---|---|
| Lengths | 16, 64, 256, 1,024, 4,096, 16,384, 65,536 |
| Trials per length | 5 |
| Distributions | mixed-sign, all-positive |
| Arithmetic | float32 with explicit rounding per addition |
| Reference | float64 dot product of the same float32 inputs |
| Seed | 2026 (derived per length and trial) |

## How to run

```bash
python -m mica run numerical-correctness --experiment accumulation-error
```

Runtime is several seconds for 65,536-term loops. Outputs
`results/latest.json`, `results/metrics.csv` and one error-vs-length figure per
distribution.

## Results

Measured 2026-12-06, run `20261206T142518Z-c9df1396`, desktop, Python 3.14.7,
NumPy 2.5.5.

### Mixed-sign inputs

| Length | Naive | Pairwise | Kahan |
|---:|---:|---:|---:|
| 16 | 1.28e-8 | 2.04e-8 | 7.54e-9 |
| 256 | 2.60e-8 | 7.12e-9 | 3.99e-9 |
| 1,024 | 1.47e-8 | 2.57e-9 | 3.18e-9 |
| 16,384 | 3.89e-8 | 1.37e-9 | 4.65e-10 |
| 65,536 | **2.93e-8** | **7.32e-10** | **2.83e-10** |

At 65,536 terms pairwise is 40.0× better than naive and Kahan is 103.3× better.

### All-positive inputs

| Length | Naive | Pairwise | Kahan |
|---:|---:|---:|---:|
| 16 | 4.21e-8 | 2.69e-8 | 2.38e-8 |
| 256 | 2.73e-7 | 2.53e-8 | 2.53e-8 |
| 1,024 | 3.82e-7 | 4.76e-8 | 3.48e-8 |
| 16,384 | 1.05e-6 | 3.82e-8 | 2.25e-8 |
| 65,536 | **4.15e-6** | **3.46e-8** | **3.01e-8** |

At 65,536 terms pairwise is 120.0× better than naive and Kahan is 137.8× better.

| Metric | Mixed | Positive |
|---|---:|---:|
| Naive error at 65,536 | 2.93e-8 | 4.15e-6 |
| Pairwise error at 65,536 | 7.32e-10 | 3.46e-8 |
| Kahan error at 65,536 | 2.83e-10 | 3.01e-8 |
| Pairwise improvement | 40.0× | 120.0× |
| Kahan improvement | 103.3× | 137.8× |
| Naive log2 slope | 0.095 | 0.468 |

Observations:

- **Cancellation hides the problem.** Mixed-sign naive error is nearly flat with
  length (2.93e-8 at 65,536). A true sum near zero can be computed accurately
  because the accumulator never grows large relative to the terms.
- **All-positive accumulation is the real risk.** Naive error rises 100× from
  16 to 65,536 terms and reaches 4.15e-6 relative, 141× worse than the mixed
  case at the same length. The accumulator grows steadily, so later terms are
  increasingly lost.
- **Pairwise is cheap insurance.** It cuts the all-positive error by 120× at
  almost no extra work; the tree has `log2(n)` depth and each term is used once.
- **Kahan is better still but needs extra state.** It adds one compensation
  variable and three extra operations per term and cuts error by 138× here.
  Pairwise captures most of the benefit with simpler control flow.
- **The slope is descriptive.** A fitted log2 slope of 0.468 for positive naive
  is below the 1.0 a strict `n · ε` bound would suggest; five trials and a
  narrow length range make the fit indicative, not asymptotic.
- **Absolute error is still small.** 4.15e-6 relative on a sum of order 10³ is
  about 4e-3 absolute. For logits that is usually harmless; for a long
  reduction with a large mean it is not.
- **Pairwise and Kahan coincide at two lengths.** At 256 and 4,096 positive
  terms they report exactly the same error, because both reach the correctly
  rounded float32 result and the remaining error is the final rounding of the
  true value, not the summation order. They differ at other lengths, so this is
  a coincidence of those inputs rather than a general equivalence.

## Limitations

- **One operation.** Dot products only; no convolution accumulation, matrix
  multiply blocking, vectorised lanes or compiler reassociation.
- **float32 only.** No float16, bfloat16, TF32, double or fixed point. Embedded
  targets may use a different format entirely.
- **Software emulation.** The loop applies `np.float32` after each addition; it
  does not control FMA contraction, extended-precision registers or compiler
  flags, any of which change the last bits.
- **Five trials.** No confidence intervals; the tail of the error distribution
  is not characterised.
- **Normal inputs only.** No denormals, infinities, NaNs, or values spanning a
  very wide dynamic range, where error behaviour is worse.
- **Synthetic data.** Real activations are correlated across terms; independent
  normal inputs may flatter the naive order.
- **No timing.** The error improvement is reported without a cost model. Kahan
  and pairwise both cost more instructions than naive.
- **Desktop, not MCU.** Results are labelled desktop and say nothing about a
  particular microcontroller FPU or library.

## References

1. Higham, *Accuracy and Stability of Numerical Algorithms*, 2nd edition,
   SIAM, 2002 (summation, compensation and error bounds).
2. Goldberg, *What Every Computer Scientist Should Know About Floating-Point
   Arithmetic*, ACM Computing Surveys, 1991.
3. Kahan, *Further remarks on reducing truncation errors*, Communications of
   the ACM, 1965.
4. MICA [`src/mica/numerics.py`](../../../src/mica/numerics.py) (naive,
   pairwise and Kahan dot products).
