# Rounding, Saturation and Accumulator Overflow

## Objective

Three exact-integer questions that determine whether a quantised kernel is
correct:

1. Do rounding modes disagree on exact ties, and by how much?
2. When an int32 result is narrowed to int8, what does saturation change
   compared with two's-complement wrap?
3. At what dot-product length does a worst-case int8 accumulation overflow
   int32?

## Background

**Rounding.** Two common tie rules are half-away-from-zero and half-to-even.
They agree on non-ties and can differ by one code on `.5` values. Truncation
and floor differ only on negatives.

**Saturation vs wrap.** Narrowing an out-of-range int32 to int8 can clamp to
`[-128, 127]` or keep the low eight bits. Clamping bounds the error at the
endpoint; wrapping can turn a large positive into a large negative.

**Accumulator width.** Two int8 values multiply to at most
`127 × 127 = 16,129`, which fits int16. The sum of many such products does not
fit int16, so kernels accumulate in int32. A 32-bit signed accumulator holds at
most `2,147,483,647`, so the worst-case overflow length is

```
floor((2^31 − 1) / 16,129) + 1 = 133,145 terms
```

## Method

| Item | Value |
|---|---|
| Tie values | −5.5 to 5.5 in steps of 1.0 (12 values) |
| Accumulator values | −300 to 300, including the int8 boundaries |
| Overflow lengths | 100,000 / 133,000 / 133,144 / 133,145 / 200,000 |
| Worst-case term | 127 × 127 = 16,129 |
| Arithmetic | Exact 64-bit integers, then narrow |
| Seed | 2026 |

Every operation is deterministic integer arithmetic. No model, float rounding
or hardware is involved.

## How to run

```bash
python -m mica run numerical-correctness --experiment rounding-saturation
```

Runtime is well under a second. Outputs `results/latest.json`,
`results/metrics.csv` and two figures.

## Results

Measured 2026-12-06, run `20261206T142520Z-61bc3017`, desktop, Python 3.14.7,
NumPy 2.5.5.

### Rounding on ties

| Value | Half-away | Half-even | Truncate | Floor |
|---:|---:|---:|---:|---:|
| −4.5 | −5 | −4 | −4 | −5 |
| −2.5 | −3 | −2 | −2 | −3 |
| −0.5 | −1 | 0 | 0 | −1 |
| 0.5 | 1 | 0 | 0 | 0 |
| 2.5 | 3 | 2 | 2 | 2 |
| 4.5 | 5 | 4 | 4 | 4 |

Half-away and half-even disagree on 6 of 12 values (50%); the maximum
difference is one code. Truncate and floor disagree on 6 of 12 values, all
negative.

### Saturation versus wrap

| Exact | Saturated int8 | Wrapped int8 | Clamp error | Wrap error |
|---:|---:|---:|---:|---:|
| −300 | −128 | −44 | 172 | 256 |
| −200 | −128 | 56 | 72 | 256 |
| −129 | −128 | 127 | 1 | 256 |
| −128 | −128 | −128 | 0 | 0 |
| 127 | 127 | 127 | 0 | 0 |
| 128 | 127 | −128 | 1 | 256 |
| 200 | 127 | −56 | 73 | 256 |
| 300 | 127 | 44 | 173 | 256 |

Saturation and wrap differ on 8 of 14 values. Clamp error peaks at 173;
wrap error reaches 256 on every out-of-range value.

### Accumulator overflow

| Terms | Accumulator | Overflows int32? | Stored int32 |
|---:|---:|:---:|---:|
| 100,000 | 1,612,900,000 | no | 1,612,900,000 |
| 133,000 | 2,145,157,000 | no | 2,145,157,000 |
| 133,144 | 2,147,479,576 | no | 2,147,479,576 |
| 133,145 | 2,147,495,705 | **yes** | 2,147,483,647 |
| 200,000 | 3,225,800,000 | **yes** | 2,147,483,647 |

Observations:

- **Rounding modes only matter on ties.** Half-away and half-even agree exactly
  elsewhere; on exact `.5` values they differ by one. The choice is a spec
  decision, but it must be the same in training, calibration and the kernel.
- **Half-even is the unbiased choice for repeated ties.** It sends half to the
  even neighbour, so a stream of ties does not drift upward the way
  half-away-from-zero does.
- **Truncation is not floor.** They differ by one on every negative value.
  Using `int()` in one place and `floor()` in another silently shifts negative
  activations.
- **Wrap error is bounded by 256, but that bound is useless.** A value of 128
  becomes −128: a sign flip and a 256-code swing. Clamping to 127 is wrong by
  one; clamping to −128 for −129 is also wrong by one. Saturation is the safer
  choice for activations.
- **The int32 limit is 133,145 worst-case terms.** Real trained layers are far
  smaller, so overflow does not appear in the reference model. It becomes real
  for long reductions, huge fully-connected layers or an accumulator reused
  across a batch without clearing.
- **A 64-bit accumulator removes the concern at higher cost.** Some kernels
  accumulate int8 products in int32 by design and require the model to stay
  under the limit; others use int64 or split reductions.
- **These results are exact.** Integers have no rounding or platform variance,
  so the tables reproduce bit for bit on any conforming machine.

## Limitations

- **Synthetic worst case.** The overflow test uses all-127 vectors. Real
  activations and weights have smaller magnitudes and mixed signs, so the
  practical threshold is much higher.
- Only int8 inputs. int4, int16 and mixed-precision accumulators have different
  limits.
- The saturation experiment narrows a single int32 value; it does not test
  saturation inside a requantisation pipeline with shifts and rounding.
- Only two rounding modes plus truncate and floor. No stochastic rounding, no
  round-to-odd, no fused multiply-add rounding.
- No per-channel scale interaction. In a real kernel the shift and scale are
  applied after accumulation and add their own rounding.
- Integer arithmetic is exact, but how a compiler lowers the narrowing (clamp
  instruction vs mask) is not tested.
- No timing or instruction-count comparison between saturation and wrap.

## References

1. Jacob et al., *Quantization and Training of Neural Networks for
   Efficient Integer-Arithmetic-Only Inference*, CVPR 2018 (int32
   accumulation and requantisation).
2. IEEE 754-2019, *Standard for Floating-Point Arithmetic* (round-to-nearest,
   ties-to-even).
3. Muller et al., *Handbook of Floating-Point Arithmetic*, 2nd edition,
   Birkhäuser, 2018.
4. MICA [`src/mica/numerics.py`](../../../src/mica/numerics.py) (rounding,
   saturation, wrap and overflow helpers).
