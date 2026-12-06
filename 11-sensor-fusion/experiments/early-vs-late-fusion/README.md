# Early versus Late Fusion at Equal Parameter Budget

## Objective

Compare early fusion (one model on concatenated sensor features) with late
fusion (one model per sensor plus probability averaging) on a two-sensor
classification task, at exactly the same total parameter count. Then stress one
sensor with noise and measure how each strategy degrades.

## Background

Fusion architecture determines where sensor information is combined:

- **Early fusion** concatenates the raw or lightly processed features and trains
  one model. The model can learn cross-sensor interactions, but it has no
  explicit way to notice that one sensor has failed.
- **Late fusion** trains a model per sensor and combines their outputs, often by
  averaging probabilities. It keeps sensor-specific preprocessing and can fall
  back to a single sensor, but it cannot learn cross-sensor features directly.

Both sensors here observe the same 3-D latent class vector with independent
Gaussian noise. Sensor A has noise 0.8; sensor B has noise 2.0. The task is a
4-class tabular problem. It is a controlled surrogate for multimodal fusion, not
an image/audio benchmark.

## Method

| Item | Value |
|---|---|
| Classes | 4 |
| Features per sensor | 3 |
| Sensor A noise | 0.8 |
| Sensor B noise | 2.0 |
| Class separation | 2.5 |
| Training | 2,400 samples (600/class) |
| Validation | 600 samples (150/class) |
| Test | 1,000 samples (250/class) |
| Early model | 6 → 12 → 4, 136 parameters |
| Late models | two × (3 → 8 → 4), 136 parameters total |
| Training | Adam, 60 epochs, batch 32, lr 0.01 |
| Corruption test | sensor B replaced by matching noise |
| Seed | 2026 |

The parameter counts match exactly: early has `6·12 + 12 + 12·4 + 4 = 136`;
late has two models of `3·8 + 8 + 8·4 + 4 = 68` each. Late fusion averages the
two softmax probability vectors, not the logits.

## How to run

```bash
python -m mica run sensor-fusion --experiment early-vs-late-fusion
```

Runtime is a few seconds. Outputs `results/latest.json`, `results/metrics.csv`,
`results/figures/test-accuracy.png` and
`results/figures/corrupted-sensor.png`.

## Results

Measured 2026-12-06, run `20261206T141144Z-d68375e1`, desktop, Python 3.14.7,
NumPy 2.5.5.

### Clean test set

| Model | Parameters | Test accuracy | Train accuracy | Validation accuracy |
|---|---:|---:|---:|---:|
| Early fusion | 136 | 0.997 | 1.000 | 0.998 |
| Late fusion | 136 | **1.000** | — | — |
| Sensor A only | 68 | 0.999 | 0.998 | 0.997 |
| Sensor B only | 68 | 0.847 | 0.832 | 0.848 |

The best-sensor baseline is 0.999, so late fusion adds 0.1 percentage point and
early fusion is 0.2 points below it. The clean-set gap between early and late is
three samples out of 1,000.

### Sensor B replaced by noise

| Model | Accuracy | Retained fraction |
|---|---:|---:|
| Early fusion | 0.925 | 0.928 |
| Late fusion | 0.992 | 0.992 |
| Sensor A only | 0.999 | 1.000 |

Observations:

- **Both architectures saturate on the clean task.** Sensor A alone is already
  99.9% accurate, so there is almost no headroom for fusion to demonstrate a
  gain. The clean-set comparison is dominated by a ceiling, not by a meaningful
  difference between 0.997 and 1.000.
- **Late fusion is much more robust to losing a sensor.** Replacing B with
  noise drops early fusion from 0.997 to 0.925, while late fusion falls only to
  0.992. The single-sensor A model stays at 0.999. Late fusion degrades
  gracefully because half of its probability average still comes from a model
  that never sees B.
- **Early fusion cannot ignore a corrupted input.** Its first layer has learned
  weights on all six inputs, and the noisy B features still enter the
  concatenation. There is no gating or reliability estimate.
- **Late fusion is not free.** It needs two training runs, two model artefacts
  and a probability-combination step. On an MCU that can mean more flash and a
  second inference pass, even though the total parameter count is matched here.
- **The parameter budget is matched, not the compute.** Early fusion runs one
  6-input model; late fusion runs two 3-input models and averages. The MAC count
  and activation memory differ even when the parameter counts are equal.
- **A single corrupted-sensor test is not a reliability benchmark.** No sensor
  dropout during training, no learned gating and no repeated noise draws were
  used.

## Limitations

- **Tabular surrogate, not multimodal perception.** The 3-D features are
  synthetic Gaussian observations; there is no image, audio, IMU or time
  structure.
- Both sensors see the same latent vector. Real modalities carry complementary,
  not redundant, information.
- The clean task is too easy: sensor A alone reaches 0.999, so the fusion gain
  is within noise of zero. The corruption test is the informative comparison.
- Class centres are fixed by `mean_seed`; only the noise and split seeds change.
- One architecture size, one learning rate and one training length. A different
  capacity or regularisation could change the early/late ordering.
- Late fusion uses a fixed 50/50 average, not validation-weighted or
  uncertainty-weighted fusion.
- Only one corruption type (B replaced by noise). Missing samples, bias,
  calibration error and adversarial inputs are not tested.
- No latency, energy, flash or RAM measurement for either architecture.

## References

1. Baltrušaitis, Ahuja and Morency, *Multimodal Machine Learning: A Survey and
   Taxonomy*, IEEE TPAMI 2019 (early versus late fusion).
2. Hall and Llinas, *An Introduction to Multisensor Data Fusion*, Proceedings of
   the IEEE 1997.
3. MICA [`src/mica/fusion.py`](../../../src/mica/fusion.py) (synthetic
   multi-sensor dataset).
4. MICA [`src/mica/nn`](../../../src/mica/nn/) (NumPy MLP and Adam training).
