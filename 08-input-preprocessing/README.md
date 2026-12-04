# 08 — Input Pipeline & Preprocessing

## Scope

Models see preprocessed tensors, not raw sensors. This domain implements
normalisation, image resizing, MFCC feature extraction and streaming feature
state, then measures numerical parity and the effect of pipeline choices on a
fixed reference model.

The experiments use synthetic images and tones from the committed sample set.
They establish methodology and controlled-task behaviour, not field accuracy on
real cameras or speech.

## Questions

- What is the numerical difference between float and fixed-point normalisation?
- Does a from-scratch MFCC implementation agree with direct transforms, and do
  its features separate controlled inputs?
- How much does resizing or quantising the input before the model change
  accuracy?
- Where do training/deployment preprocessing mismatches originate, and how are
  they detected?
- What breaks when features are extracted per chunk instead of on a full signal?

## Experiments

| Experiment | Purpose | Kind | Status |
|---|---|---|---|
| [`mfcc-from-scratch`](experiments/mfcc-from-scratch/) | Framing, FFT, mel bank, log and DCT validated against direct transforms | Desktop | Implemented |
| [`normalization-parity`](experiments/normalization-parity/) | Float z-score vs Q1.15 and int8 input pipelines; error, logits and accuracy | Desktop | Implemented |
| [`image-preprocessing`](experiments/image-preprocessing/) | Bilinear, nearest, crop and int8 pipelines from 32×32 capture to 8×8 input | Desktop | Implemented |
| [`streaming-features`](experiments/streaming-features/) | Frame-overlap state across chunks; batch parity and naive frame loss | Desktop | Implemented |

## Measured summary

Run on 2026-12-04, Python 3.14.7, NumPy 2.5.5, desktop.

**MFCC** (`20261204T105636Z-397ced9e`): a 24-clip tone set at 4 kHz yields 7
frames of 13 coefficients per clip. The vectorised FFT/mel/DCT path agrees with
an explicit direct DFT and cosine-sum DCT to 3.59e-13. The mel filters match
exactly. Nearest-centroid accuracy on mean MFCC is 1.000; the minimum
between-class centroid distance is 15.59 against a mean within-class distance of
0.688, a separation ratio of 22.6.

**Normalisation** (`20261204T105856Z-bc410c91`): raw pixels give 1.000 accuracy.
Float z-score drops to 0.817 because the model was trained on raw `[0, 1]`
pixels. A Q1.15 output range clips 32.9% of z-scores and falls to 0.667 with a
7.45 logit drift. Widening to `value_scale=2` restores 0.817 with 0.0097 logit
drift and 3.54e-4 input error. Per-tensor int8 gives 0.817 with 0.0531 drift and
100% prediction agreement.

**Image pipeline** (`20261204T105941Z-dc0a7d2d`): upsampling 8×8 to 32×32 and
resizing back does not recover the native image; bilinear leaves 0.0757 input
RMSE and 4.75 logit drift, but accuracy stays 1.000. Nearest is slightly worse
(0.0877 RMSE) with the same accuracy. A centred 8×8 crop drops accuracy to 0.425
with 23.30 logit drift, because it discards most of the field of view. int8 input
quantisation adds almost no error on top of bilinear.

**Streaming** (`20261204T110034Z-0abbb077`): all chunk sizes from 64 to 1,000
samples produce 168 frames, 7 per clip, with a maximum batch difference of
4.44e-15. Naive per-chunk extraction at 100 samples produces zero frames; at 500
it retains 57.1%. Streaming costs 3.91× batch time at chunk 100 and 1.13× at
chunk 1,000 on the host.

## What the experiments establish

- Transform code can be validated against direct implementations to machine
  precision; a shared band layout must be stated rather than assumed.
- Fixed-point range selection dominates rounding: a Q1.15 output that cannot hold
  a 1.41 z-score loses far more accuracy than Q15 arithmetic itself.
- Pipeline parity is not pipeline correctness. A numerically exact z-score
  pipeline still lost accuracy because it did not match training preprocessing.
- Field-of-view errors are more damaging than interpolation or 8-bit input
  quantisation in the image probe.
- Streaming features require explicit overlap state; naive chunking silently
  loses frames, and small chunks trade latency for host overhead.

## Important limits

- **Desktop only.** No camera, microphone, DMA, ISP, codec, RTOS, CMSIS-DSP,
  fixed-point MFCC or MCU was used.
- Synthetic images and tones are controlled probes, not real datasets. Accuracy
  numbers are not field accuracy.
- Model inference is float32 NumPy in every experiment. Only the input
  representation is quantised; no integer network is measured.
- MFCC validation uses a direct implementation with the same framing and mel
  geometry. It does not claim parity with librosa, Kaldi, HTK or a vendor library.
- Normalisation and image results use one small model and three classes.
- Streaming timing is Python/NumPy and excludes sample acquisition.
- No training-time preprocessing code is shipped, so the mismatch is measured
  but not fixed by retraining.

## Status

**Implemented (desktop).** Four experiments with committed results, figures and
regression tests. Hardware capture and vendor feature libraries remain
firmware-phase work.
