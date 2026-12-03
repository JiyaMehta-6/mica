# Reference Models

Small models shared by more than one domain: a compact image classifier, a
sensor window classifier and an audio classifier. Keeping one definition per
model family makes cross-domain comparisons meaningful (quantisation, pruning,
latency and numerical parity use the same weights and input shapes).

## Catalogue

| Name | Input | Task | Used by | Status |
|---|---|---|---|---|
| `image-tiny-cnn` | 1×1×8×8 float32 | 3-class synthetic image classification | 01, 03, 04, 06, 12, 15, 16, 18 | Implemented |
| `sensor-mlp` | 64×3 window, flattened | Normal/anomaly detection | 09, 10, 11, 17, 18 | Planned |
| `audio-mfcc-mlp` | 20 MFCC coefficients over 25 frames | 3-class tone classification | 08, 10, 15 | Planned |

## `image-tiny-cnn`

- Trained by [`train_reference_models.py`](train_reference_models.py) with seed
  2026 on 240 deterministic synthetic 8×8 images.
- Architecture: conv 3×3 (1→8) → ReLU → conv 3×3 (8→16) → ReLU → global
  average pool → dense 3.
- 1,299 parameters, 21,619 MACs per inference (bias additions counted).
- 100% test accuracy on the synthetic split. This is a **controlled-task**
  result, not a general vision claim; the generator is intentionally easy.
- Model file, architecture metadata and SHA-256 are recorded in
  [`manifest.json`](manifest.json). The model binary is committed because it is
  small and downstream results must reference identical weights.

Load it with:

```python
from mica.reference_models import load_reference_model

model, metadata = load_reference_model("image-tiny-cnn")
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

Training takes a few seconds on a laptop CPU. Re-running must produce the same
metric values for the same dependency versions; the serialised file digest may
change if NumPy's compression output changes, in which case update the manifest
deliberately and note it in the commit.
