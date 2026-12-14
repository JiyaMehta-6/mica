# Reference Models

Small models shared by more than one domain: an image classifier, a sensor
window classifier and an audio classifier. Keeping one definition per model
family makes cross-domain comparisons meaningful (quantisation, pruning, latency
and numerical parity use the same weights and input shapes).

## Catalogue

| Name | Input | Task | Target domains | Status |
|---|---|---|---|---|
| `image-tiny-cnn` | 1×1×8×8 float32 image | 3-class synthetic image classification | 01, 03, 04, 06, 12, 15, 16, 18 | Implemented |
| `sensor-mlp` | 18 per-channel statistics (6 × 3 axes) | Normal vs anomaly detection | 09, 10, 11, 17, 18 | Implemented |
| `audio-mfcc-mlp` | 25 frames × 20 MFCC coefficients | 3-class tone classification | 08, 10, 15 | Implemented |

Target domains are the domains each model is intended for; only
`image-tiny-cnn` is consumed by committed experiments today. Every model is
loadable through `mica.reference_models.load_reference_model`.

All three are trained on deterministic synthetic data, so the accuracies below
are **controlled-task** results, not general capability claims.

## `image-tiny-cnn`

- Trained by [`train_reference_models.py`](train_reference_models.py) with seed
  2026 on 240 deterministic synthetic 8×8 images.
- Architecture: conv 3×3 (1→8) → ReLU → conv 3×3 (8→16) → ReLU → global
  average pool → dense 3.
- 1,299 parameters, 21,619 MACs per inference (bias additions counted).
- 100% test accuracy on the synthetic split; the generator is intentionally
  easy.
- Model file, architecture metadata and SHA-256 are recorded in
  [`manifest.json`](manifest.json). The model binary is committed because it is
  small and downstream results must reference identical weights.

## `sensor-mlp`

- Input: six statistics per axis of a 64×3 window — maximum, minimum, mean,
  standard deviation, peak-to-peak range and largest sample-to-sample change —
  produced by `mica.preprocessing.sensor_window_features` in a fixed order.
  That is 18 float32 values, computed with a few additions and comparisons per
  sample and no transcendentals.
- Architecture: dense 18→16 → ReLU → dense 16→2. 338 parameters, 338 MACs.
- Trained on 800 balanced synthetic windows (400 normal, 400 anomalous) from
  `mica.datasets.make_sensor_windows`; 99.5% test accuracy.
- The statistics vector is used instead of the flattened window on purpose: a
  dense layer over raw samples has to learn a position-invariant detector,
  which it does not do well, whereas the statistics expose the defects the
  generator injects directly.

## `audio-mfcc-mlp`

- Input: 25 frames × 20 MFCC coefficients from a 1 s synthetic tone clip at
  4 kHz, framed with 40 ms non-overlapping frames
  (`mica.preprocessing.mfcc`, `MFCCConfig(frame_length=160, hop_length=160,
  n_mfcc=20)`). The frame count is exact by construction, so the model input
  shape is fixed.
- Architecture: dense 500→16 → ReLU → dense 16→3. 8,067 parameters, 8,067 MACs.
- Trained on 180 synthetic tone clips (60 per class); 100% test accuracy on the
  held-out split. The task is deliberately easy — it exercises framing, MFCC
  extraction and a fixed-shape classifier, not speech recognition.

Load any of them with:

```python
from mica.reference_models import load_reference_model

model, metadata = load_reference_model("sensor-mlp")
```

## Rules

- A reference model must be defined by code, not by an opaque binary check-in.
- Training is deterministic given a seed; the training script and config are
  committed.
- The model file may be regenerated and is verified by digest in results.
- Accuracy on synthetic data is labelled as such and never presented as a
  general capability claim.
- Changing a reference model requires re-running affected experiments; the
  model version and digest are part of the result config.

## Regenerating

```bash
python shared/reference-models/train_reference_models.py
```

Training takes a few seconds on a laptop CPU. Regeneration is idempotent: a
model file is rewritten only when the trained weights differ from the
committed ones, so already-published digests and downstream results stay
stable when nothing has changed. When a file does change, its SHA-256 in
`manifest.json` must be updated deliberately, affected experiments re-run, and
the change noted in the commit.
