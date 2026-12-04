# Q1.15 and Q1.31 Matmul: Error and Overflow

## Objective

Compare a float matmul with Q1.15 and Q1.31 fixed-point implementations on the
same matrices, separate quantization error from output saturation, and count
accumulator overflow. The result shows that a 32-bit accumulator wraps on
surprisingly small inner dimensions once the inputs are near full scale.

## Background

Q1.15 stores a value in an `int16` with a scale of `2^-15`:

```
q = round(x · 32768), clipped to [-32768, 32767]
x ≈ q / 32768
```

A product of two Q1.15 values is a Q2.30 value held in an `int32`. To accumulate
`K` products and return to Q1.15, the sum needs `30 + ceil(log2 K)` bits. A
32-bit accumulator is therefore safe only while the accumulated magnitude stays
below `2^31`. Four full-scale products already reach that boundary.

Q1.31 uses an `int32` with a scale of `2^-31`. Products need 64 bits, and a
64-bit accumulator can still overflow when many near-full-scale products are
summed.

Rounding here is add-half-then-arithmetic-shift. Saturation clips to the
destination range. Both rules are explicit, because the last code and the
overflow behaviour depend on them.

## Method

| Item | Value |
|---|---|
| Sizes (also inner dimension) | 8, 32, 64 |
| Inputs | uniform in `[-1, 1]` |
| Normalised scaling | `1 / (2·√size)` |
| Reference | float64 matmul of unquantized inputs |
| Q1.15 accumulators | int64 (safe) and int32 (wraps) |
| Q1.31 accumulator | int64 |
| Overflow detection | exact per-dot-product comparison |
| Extreme case | four `+1.0` values per side, Q1.15 |
| Seed | 2026 |

Normalised inputs keep the dot products near unit magnitude, so the error
measures quantization and rounding rather than saturation. Full-scale inputs
drive the accumulators and the output range to their limits. Both are reported;
mixing them would blame quantization for saturation.

## How to run

```bash
python -m mica run kernel-optimization --experiment fixed-point-matmul
```

Runtime is a few seconds. Outputs `results/latest.json`, `results/metrics.csv`,
`results/figures/normalised-error.png` and
`results/figures/full-scale-overflow.png`.

## Results

Measured 2026-12-04, run `20261204T103745Z-0050c6fb`, desktop, Python 3.14.7.

### Normalised inputs

| Size | Q1.15 max error | Q1.15 mean error | Q1.15 saturated | Q1.31 max error | Q1.31 saturated |
|---:|---:|---:|---:|---:|---:|
| 8 | 2.04e-5 | 8.08e-6 | 0 | 2.72e-10 | 0 |
| 32 | 2.54e-5 | 8.06e-6 | 0 | 3.95e-10 | 0 |
| 64 | 2.51e-5 | 8.07e-6 | 0 | 3.74e-10 | 0 |

Q1.15 error stays around 2.5e-5 absolute as the inner dimension grows, which is
consistent with the `2^-15` input step rather than accumulation drift. Q1.31 is
about five orders of magnitude more precise. No output saturated in this mode.

### Full-scale inputs

| Size | Q1.15 int32 wrapped | Q1.15 saturated | Q1.31 int64 wrapped | Q1.31 saturated |
|---:|---:|---:|---:|---:|
| 8 | 2 | 17 | 2 | 17 |
| 32 | 269 | 587 | 269 | 497 |
| 64 | 1,819 | 2,851 | 1,819 | 2,018 |

The extreme Q1.15 case — four `+1.0` products per output — wraps the int32
accumulator to `-8` instead of the correct `+32767` (saturated). That is a
visible sign error caused solely by accumulator width.

Observations:

- **A 32-bit accumulator is not safe for general Q1.15 dot products.** Two of
  64 outputs at inner dimension 8 wrapped, and 1,819 of 4,096 at dimension 64.
  The failure grows with `K` because the sum of full-scale products does.
- **The int64 Q1.15 path is correct but still saturates the output.** At
  dimension 64, 2,851 of 4,096 outputs exceeded the Q1.15 range. That is an
  output-range problem, not an accumulation problem, and it is why the
  full-scale error looks large (up to 9.25).
- **Q1.31 and Q1.15 overflow at the same count in this test.** Both formats use
  the full input range, so a product is about `2^30` for Q1.15 and `2^62` for
  Q1.31. Both accumulators therefore exceed their width after roughly the same
  number of terms. The coincidence is a property of full-scale inputs, not a
  general rule.
- **Normalised inputs remove the overflow entirely.** At `1/(2√K)` scaling, no
  Q1.15 int32 or Q1.31 int64 output wrapped. The precision cost of Q1.15 remains
  visible at 2.5e-5.
- **Error alone hides overflow.** The wrapped outputs can be smaller than the
  correct result, so a mean-error metric can look acceptable while individual
  outputs have the wrong sign. Counting wrapped elements is the useful check.

## Limitations

- **Host NumPy implementation.** It models the arithmetic rules; it does not
  measure a DSP instruction, SIMD lane count, CMSIS-NN kernel or cycle count.
- Inputs are uniform. Real activations and weights have different distributions;
  overflow counts depend on both.
- The int32 path wraps silently with `np.errstate(over="ignore")`. Hardware may
  saturate instead, which produces a different wrong answer.
- The Q1.31 overflow check uses exact Python integers and is intentionally
  slower; it is a verification path, not a kernel.
- Only one rounding convention is tested. Truncation or convergent rounding
  would change the last code and the saturation boundary.
- Saturation is counted per output element, not weighted by how much the value
  exceeded the range.

## References

1. Arm, *CMSIS-NN documentation*, fixed-point convolution and requantization.
2. Texas Instruments, *Q15 and Q31 fixed-point arithmetic* application notes.
3. IEEE 754-2019, *Standard for Floating-Point Arithmetic* (contrast with
   fixed-point saturation).
4. MICA [`src/mica/kernels.py`](../../../src/mica/kernels.py) (Q1.15/Q1.31
   implementations and overflow accounting).
