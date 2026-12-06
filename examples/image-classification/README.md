# Image Classification Example

An end-to-end run of the committed `image-tiny-cnn` reference model on synthetic
8×8 patterns. It is the shortest path from raw input to a measured confusion
matrix and exists to show that the shared model, data generator and metrics work
together.

## Pipeline

```text
make_synthetic_images (8x8, 3 classes, 450 samples)
  -> channel dimension (450, 1, 8, 8)
  -> image-tiny-cnn forward pass
  -> softmax
  -> argmax
  -> accuracy, macro F1, per-class accuracy, confusion matrix
```

The model is loaded from `shared/reference-models/image-tiny-cnn.npz` with its
recorded digest; nothing is trained or downloaded here.

## Run

```bash
python examples/image-classification/run.py
```

Writes `results.json` next to the script and prints the summary. Runtime is under
a second.

## Result

Measured 2026-12-06, desktop, Python 3.14.7.

| Metric | Value |
|---|---:|
| Samples | 450 |
| Accuracy | 1.000 |
| Macro F1 | 1.000 |
| Mean confidence | 0.99998 |
| Minimum confidence | 0.99917 |

Confusion matrix (rows = true, columns = predicted):

```text
              horizontal  vertical  diagonal
horizontal         150         0         0
vertical             0       150         0
diagonal             0         0       150
```

## What this shows

- The committed model file loads with the recorded SHA-256 and produces the
  expected class for all 450 synthetic samples.
- The data generator, channel handling, forward pass and metric code agree with
  one another.

## What this does not show

- **Perfect accuracy is expected here.** The three synthetic classes are
  well-separated patterns with modest noise, so 1.000 is a pipeline check, not a
  generalisation result. It says nothing about real images.
- No quantisation, pruning, latency, memory or energy measurement is performed.
- No microcontroller is involved. The row is `desktop`.
