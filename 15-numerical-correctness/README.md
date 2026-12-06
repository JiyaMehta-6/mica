# 15 — Numerical Correctness & Model Parity

## Scope

A model that is accurate in float can still fail after quantisation, or disagree
with the device because the two implementations accumulate and round
differently. This domain checks numerical behaviour directly instead of
assuming it:

- layer-by-layer float-versus-int8 parity on the reference CNN;
- accumulation error for three summation orders;
- rounding modes, int8 saturation versus wrap, and int32 accumulator overflow.

Everything here is `desktop` unless stated otherwise. The numbers are about
arithmetic, not about a particular MCU's FPU or DSP.

## Questions

- How much error does int8 quantisation add at each layer, and does the argmax
  change?
- Does a genuinely integer dense layer match the float one as well as fake
  quantisation does?
- How does float32 accumulation error grow with length, and does summation
  order matter?
- Where do rounding modes disagree, and what happens when an int32 result is
  narrowed to int8 or overflows int32?

## Experiments

| Experiment | Purpose | Kind | Status |
|---|---|---|---|
| [`float-int-parity`](experiments/float-int-parity/) | Per-layer float vs int8 fake-quantised CNN; integer dense path | Desktop | Implemented |
| [`accumulation-error`](experiments/accumulation-error/) | Naive, pairwise and Kahan float32 dot products from 16 to 65,536 terms | Desktop | Implemented |
| [`rounding-saturation`](experiments/rounding-saturation/) | Tie rounding, int8 clamp vs wrap, int32 overflow length | Desktop | Implemented |

## Measured summary

Run on 2026-12-06, Python 3.14.7, NumPy 2.5.5, all `desktop`.

**Float vs int8 parity** (`20261206T142537Z-d3e314b9`): the 1,299-parameter
CNN keeps 100% accuracy on 450 held-out synthetic images with 100% argmax
agreement. Logit relative RMSE is **1.52%** at **36.36 dB** SNR, and the maximum
absolute logit error is 0.365. Error grows from 0.64% relative RMSE at conv1
to 1.52% at the classifier. A separate integer dense layer, with per-channel
weight scales and int32 accumulation, is *more* accurate: 0.76% relative RMSE
and 42.39 dB.

**Accumulation error** (`20261206T142518Z-c9df1396`): at 65,536 terms with
mixed-sign inputs, naive float32 error is 2.93e-8 against a float64 reference,
pairwise is 7.32e-10 (40.0× better) and Kahan is 2.83e-10 (103.3× better). With
all-positive inputs the naive error rises to **4.15e-6**, 141× the mixed case;
pairwise is 3.46e-8 (120× better) and Kahan 3.01e-8 (138× better). Cancellation,
not length alone, decides whether naive summation is safe.

**Rounding and overflow** (`20261206T142520Z-61bc3017`): half-away and half-even
disagree on 6 of 12 exact ties, always by one code; truncate and floor disagree
on all 6 negative halves. Saturation and wrap differ on 8 of 14 int8 narrowing
cases; clamp error peaks at 173 while wrap error is 256 on every out-of-range
value. The worst-case int8 dot product overflows int32 at **133,145 terms**
(127 × 127 per term). 133,144 terms do not overflow; 133,145 do.

## What the experiments establish

- Quantisation error is small and layer-dependent, but accuracy parity on an
  easy task is not proof of parity on a hard one. The logit margin matters.
- A correct integer path can beat fake quantisation because per-channel weight
  scales and int32 requantisation fit better than a single dequantise step.
- Naive float32 summation is conditionally safe: cancellation can mask error,
  while all-positive reductions expose it. Pairwise summation recovers most of
  the accuracy at low cost.
- Rounding mode is a specification detail that must match across training,
  calibration and kernel; half-even is the unbiased choice for ties.
- Saturation bounds narrowing error at one code; wrap produces a sign flip and
  a 256-code error. Activations should saturate.
- int32 accumulation is sufficient for normal layers but has a hard worst-case
  length of 133,145 int8 products.

## Important limits

- **Arithmetic, not hardware.** The parity and accumulation experiments run on
  a desktop CPU. Compiler flags, FMA contraction and embedded FPUs can change
  the last bits; none of that is measured.
- Fake quantisation keeps float arithmetic. Only the classifier row uses real
  integer accumulation, and only for one layer.
- The reference model is tiny (1,299 parameters) and the task is easy (100%
  accuracy). This exercises the pipeline, not production-scale numerics.
- Calibration and evaluation use the same synthetic generator. Real activation
  ranges would move the scales.
- Accumulation tests use one operation, float32 and independent normal inputs.
  No convolution blocking, vector lanes, denormals or wide dynamic range.
- Overflow tests use synthetic all-127 worst-case vectors; trained layers are
  far smaller and mixed-sign.
- Rounding tests cover two tie rules plus truncate and floor. No stochastic
  rounding, round-to-odd or fused multiply-add rounding.
- No timing or energy comparison between arithmetic options.

## Status

**Implemented (desktop).** Three experiments with committed results, figures
and regression tests. Integer-kernel timing, embedded FPU parity and
production-model parity remain hardware-phase work.
