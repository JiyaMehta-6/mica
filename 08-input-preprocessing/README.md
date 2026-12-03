# 08 — Input Pipeline & Preprocessing

## Scope

Models see preprocessed tensors. This domain implements normalisation, image
transforms, FFT/MFCC features and integer-friendly preprocessing, then checks
that training-time and deployment-time pipelines agree.

## Questions

- What is the numerical difference between float and integer normalisation?
- Does an MFCC implementation from scratch match a trusted reference?
- How much does resizing or quantising the input before the model change
  accuracy?
- Where do training/deployment preprocessing mismatches originate, and how are
  they detected?

## Planned experiments

| Experiment | Purpose | Kind |
|---|---|---|
| `mfcc-from-scratch` | Implement framing, windowing, mel filterbank, log and DCT; validate against an independent reference | Desktop |
| `normalization-parity` | Float vs fixed-point normalisation error and its effect on logits | Desktop |
| `image-preprocessing` | Resize/normalise/quantise pipeline parity and accuracy impact | Desktop |
| `streaming-features` | Frame-wise feature extraction with state carried across windows | Desktop |

## Measurement notes

Feature extraction cost is reported separately from model cost. The MFCC
experiment validates against a documented reference implementation, not against
itself. Synthetic tones are a controlled probe, not a speech benchmark.

## Status

**Planned.** Scope documented; implementation follows the foundation release.
