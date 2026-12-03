# Reference Models

Small models shared by more than one domain: a compact image classifier, a
sensor window classifier and an audio classifier. Keeping one definition per
model family makes cross-domain comparisons meaningful (quantisation, pruning,
latency and numerical parity use the same weights and input shapes).

## Catalogue

| Name | Input | Task | Used by | Status |
|---|---|---|---|---|
| `image-tiny-cnn` | 1×8×8×1 float32 / int8 | 3-class synthetic image classification | 01, 03, 04, 06, 12, 15 | Planned |
| `sensor-mlp` | 64×3 window, flattened | Normal/anomaly detection | 09, 10, 11, 17, 18 | Planned |
| `audio-mfcc-mlp` | 20 MFCC coefficients over 25 frames | 3-class tone classification | 08, 10, 15 | Planned |

## Rules

- A reference model must be defined by code, not by an opaque binary check-in.
- Training is deterministic given a seed; the training script and config are
  committed.
- The model file may be regenerated and is verified by digest in results.
- Accuracy on synthetic data is labelled as such and never presented as a
  general capability claim.
- Changing a reference model requires re-running affected experiments; the
  model version is part of the result config.

## Status

The Python package currently provides the data generators and experiment
foundation. Model definitions are added with the first architecture and
quantisation experiments. This file is updated with concrete paths and digests
at that point.
