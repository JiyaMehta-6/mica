# Activation-Range Calibration for INT8 Post-Training Quantisation

## Objective

Choose the activation clipping threshold deliberately instead of always using
the observed maximum. Weights are quantised per channel in every row, so the
only difference between schemes is how the per-tensor activation range is set.

Three methods are compared at three calibration-set sizes:

1. **Min-max** — scale to the largest absolute activation.
2. **Percentile-99.9** — clip the extreme tail and scale to the 99.9th
   percentile.
3. **MSE-optimal** — search clipping fractions between 0.5× and 1.0× of the
   maximum and choose the one that minimises activation reconstruction MSE.

The experiment reports task accuracy, logit drift from FP32, activation MSE and
the fraction of activations clipped.

## Background

Activation quantisation maps a float tensor into INT8 with

```text
q = clamp(round(x / s), -127, 127)
x_hat = s q
```

The scale `s` is set from a calibration range. Using the full min/max preserves
outliers but wastes resolution on the common case. Clipping the tail can reduce
quantisation error for most values at the cost of a few large errors.

A common assumption is that minimising local activation MSE improves the final
model. It does not have to: an error in an early layer is propagated through
every later layer, and the end-to-end objective is the task loss, not the
per-layer reconstruction loss. This experiment tests that assumption on the
reference CNN.

## Method

| Item | Value |
|---|---|
| Model | `image-tiny-cnn`, 1,299 parameters |
| Data | 240 synthetic 8×8 images, 75/25 split, seed 2026 |
| Weight scheme | Per-channel symmetric INT8 |
| Activation scheme | Per-tensor symmetric INT8, zero point 0 |
| Calibration sizes | 16, 40, 80 training samples |
| Percentile | 99.9 |
| MSE search | 101 fractions from 0.5 to 1.0 |
| Evaluation | 60 held-out samples |
| Measurement | desktop |

Calibration uses the first N training samples, not a shuffled subset, and never
uses test data. Quantisation is fake: values are quantised and dequantised
before float arithmetic, so no speed-up is claimed.

## How to run

```bash
python -m mica run quantization --experiment activation-calibration
```

Runtime is about a second. Outputs `results/latest.json`, `results/metrics.csv`
and two figures.

## Results

Measured 2026-12-07, run `20261207T103038Z-ff3aa1cf`, desktop, Python 3.14.7,
NumPy 2.5.5.

### At 40 calibration samples

| Method | Accuracy | Logit MAE | Mean activation MSE | Max clipping fraction | Clipped layers |
|---|---:|---:|---:|---:|---:|
| Min-max | 1.000 | **0.0592** | 0.0003733 | 0.000 | 0 / 6 |
| Percentile-99.9 | 1.000 | 0.0664 | 0.0003843 | 0.00156 | 5 / 6 |
| MSE-optimal | 1.000 | 0.0822 | **0.0003645** | 0.00052 | 4 / 6 |

### Across calibration sizes (logit MAE)

| Method | 16 samples | 40 samples | 80 samples |
|---|---:|---:|---:|
| Min-max | 0.0600 | **0.0592** | 0.0601 |
| Percentile-99.9 | 0.0620 | 0.0664 | 0.0604 |
| MSE-optimal | 0.0719 | 0.0822 | 0.0780 |

FP32 accuracy is 1.000 and every quantised row also stays at 1.000.

Observations:

- **Accuracy hides all of the difference.** Every method and every calibration
  size keeps 100% accuracy on the controlled task. Only the logit error shows
  that the schemes are not equivalent. On an easy task, accuracy is a weak
  quantisation metric.
- **Min-max has the lowest end-to-end logit error.** It never clips an
  activation and is best at all three calibration sizes. On this model, outlier
  preservation matters more than reducing average quantisation error.
- **Local MSE and end-to-end error disagree.** MSE-optimal lowers mean
  activation MSE (0.0003645 versus 0.0003733) but raises logit MAE by **38.8%**
  at 40 samples. Minimising per-layer reconstruction error is not the same as
  minimising task error.
- **Percentile clipping is not automatically better.** It cuts up to 0.16% of
  activations and is slightly worse than min-max at 16 and 40 samples. At 80
  samples it nearly matches min-max, which suggests the tail estimate needs
  enough calibration data.
- **Min-max is stable; MSE is sample-sensitive.** Min-max logit MAE stays within
  0.0592–0.0601 across 16–80 samples. MSE-optimal moves between 0.0719 and
  0.0822 because the selected clipping threshold changes with the calibration
  sample.
- **Clipping does not help this tiny model.** The activations are already
  well-scaled, outliers are informative, and there is no accuracy headroom to
  recover. A larger model with heavy-tailed activations could show the opposite
  ordering.

## Limitations

- **One tiny model on synthetic data.** The ordering may reverse on a real
  network with heavy-tailed activations and a harder task.
- Fake quantisation only: float arithmetic after quantise/dequantise. No
  integer kernels, latency, memory or energy measurement.
- Symmetric per-tensor activations; asymmetric or per-channel activation
  quantisation is not tested.
- The MSE search is a coarse 101-point grid over 0.5×–1.0× of the maximum. A
  wider search or a different objective could choose another threshold.
- Only activation ranges vary. Weight quantisation, bias handling and
  requantisation are fixed.
- Logit MAE weights all logits equally; task-specific costs may prefer a
  different metric.
- Desktop only.

## References

1. Jacob et al., *Quantization and Training of Neural Networks for Efficient
   Integer-Arithmetic-Only Inference*, CVPR, 2018.
2. Krishnamoorthi, *Quantizing Deep Convolutional Networks for Efficient
   Inference: A Whitepaper*, arXiv:1806.08342, 2018.
3. Nagel et al., *A White Paper on Neural Network Quantization*,
   arXiv:2106.08295, 2021.
4. MICA [`src/mica/quantization.py`](../../../src/mica/quantization.py)
   (`collect_layer_inputs`, `activation_params`).
5. MICA [`03-quantization/experiments/int8-ptq`](../int8-ptq/) (per-channel
   weights and activation quantisation interaction).
