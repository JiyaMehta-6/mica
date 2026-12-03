# Affine Quantisation from Scratch

## Objective

Implement the affine quantisation equation directly and measure how rounding,
scaling choice and bit width affect reconstruction error on a weight matrix and
an activation vector. This experiment does not call a framework quantiser.

## Background

Affine quantisation maps a real value `x` to an integer `q`:

```text
q = clamp(round_half_away_from_zero(x / s) + z, q_min, q_max)
x_hat = s · (q − z)
```

- `s` is the scale (real units per integer step);
- `z` is the zero point, the integer code representing real zero;
- `[q_min, q_max]` bounds the integer format, for example `[-128, 127]` for
  asymmetric int8 or `[-127, 127]` for symmetric int8.

With symmetric quantisation, `z = 0` and the scale is `max|x| / q_max`. This
simplifies kernels but wastes resolution when the distribution is skewed.
Per-channel quantisation chooses a separate scale for each output channel,
which prevents one outlier channel from degrading all others.

Rounding mode matters for reproducibility. This implementation uses
round-half-away-from-zero, a common embedded convention. NumPy's `rint` uses
banker's rounding, which differs on exact halfway values.

## Method

| Item | Value |
|---|---|
| Weights | 16×8 Gaussian, σ = 0.08 |
| Outlier | position `[0,0]` multiplied by 12 |
| Activations | 512 samples from Gamma(shape=2, scale=1.5), mean-centred |
| Schemes | INT8 symmetric/asymmetric per-tensor, INT8 per-channel, INT4 per-channel, activation INT8/INT4 |
| Seed | 2026 |

Weights use axis 0 (output channels) for per-channel scaling. The recorded
`half_scale_bound_satisfied` checks that the maximum absolute reconstruction
error does not exceed half the largest scale, plus a tiny numerical tolerance.

## How to run

```bash
python -m mica run quantization --experiment affine-quantization
```

Outputs `results/latest.json`, `results/metrics.csv`,
`results/figures/int8-weight-error-histogram.png` and
`results/figures/snr-by-scheme.png`.

## Results

Measured 2026-12-03, run `20261203T110621Z-87c3765d`, desktop, Python 3.14.7,
NumPy 2.5.5.

| Scheme | MAE | Max abs | SNR (dB) | Scale count | Half-scale bound |
|---|---:|---:|---:|---:|---|
| INT8 symmetric, per-tensor | 0.001381 | 0.002977 | 36.33 | 1 | satisfied |
| INT8 asymmetric, per-tensor | 0.001009 | 0.001985 | 39.13 | 1 | satisfied |
| INT8 symmetric, per-channel | 0.000299 | 0.002894 | 46.68 | 16 | satisfied |
| INT4 symmetric, per-channel | 0.005777 | 0.051064 | 21.14 | 16 | satisfied |
| INT8 activation, asymmetric | 0.013330 | 0.026693 | 42.48 | 1 | satisfied |
| INT4 activation, symmetric | 0.380212 | 0.764761 | 13.33 | 1 | satisfied |

Observations:

- Asymmetric per-tensor weights outperform symmetric by about 27% in MAE
  (0.001009 vs 0.001381) because the asymmetric range uses the full 256 codes
  and the zero point absorbs the distribution offset.
- Per-channel scaling reduces weight MAE by **78.4%** relative to per-tensor
  symmetric scaling. This is the effect of isolating the 12× outlier.
- INT4 weights are still usable for this tensor by SNR (21 dB) but are about
  19× worse in MAE than INT8 per-channel. The activation distribution suffers
  much more: INT4 SNR is 13.3 dB, and the maximum error is large in absolute
  terms. INT4 activations need careful range handling.
- All schemes satisfy the half-scale round-trip bound. This is a property of
  correct clipping and rounding, not evidence that the error is acceptable for
  a model.

## Limitations

- The synthetic distribution and outlier are illustrative. Real weight
  distributions differ by layer and architecture.
- Only reconstruction error is measured here. Task accuracy is measured in
  [`int8-ptq`](../int8-ptq/).
- INT4 storage packing is not implemented in this experiment; only numerical
  error is reported.
- The half-scale bound applies to values inside the calibrated range. Values
  outside it saturate, and the saturated error can exceed half a scale.
- Per-channel activation quantisation would require different kernels and is
  not evaluated.

## References

1. Jacob et al., *Quantization and Training of Neural Networks for Efficient
   Integer-Arithmetic-Only Inference*, arXiv:1712.05877.
2. Krishnamoorthi, *Quantizing deep convolutional networks for efficient
   inference: A whitepaper*, arXiv:1806.08342.
3. Nagel et al., *A White Paper on Neural Network Quantization*,
   arXiv:2106.08295.
