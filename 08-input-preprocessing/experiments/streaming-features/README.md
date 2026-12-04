# Streaming MFCC Parity Across Chunk Sizes

## Objective

Push the same tone clip through an MFCC extractor in fixed-size chunks and verify
that the concatenated features equal the batch result at every chunk size. Then
quantify what a naive per-chunk extractor loses and what the stateful path costs
in host time.

## Background

An audio front end on a device receives samples from a microphone or DMA in
chunks that do not line up with analysis frames. If each chunk is processed
independently:

- frames shorter than `frame_length` are dropped or padded incorrectly,
- frames that straddle a chunk boundary are never seen,
- the overlap between adjacent frames is lost.

The fix is to keep the last `frame_length − hop_length` samples between pushes.
The next frame then starts inside the retained overlap, exactly as it would in a
batch. This experiment implements that state explicitly and compares it with both
the batch path and the naive path.

## Method

| Item | Value |
|---|---|
| Data | Committed `tone-clips`, 24 clips |
| Sample rate | 4,000 Hz |
| Frame / hop | 256 / 128 samples |
| FFT / mel / MFCC | 256 / 26 / 13 |
| Chunk sizes | 64, 100, 137, 250, 500, 1,000 |
| Final frame | zero-padded (`pad_end`) |
| Timing | 40 samples, 5 warm-up, P50 |
| Seed | 2026 |

The batch path is `mfcc(clip, config, pad_end=True)`. The streaming path calls
`StreamingMFCC.push()` for each chunk and `flush()` at the end. The naive path
calls `mfcc(chunk, config, pad_end=False)` for each chunk and concatenates,
with no state.

## How to run

```bash
python -m mica run input-preprocessing --experiment streaming-features
```

Runtime is a few seconds. Outputs `results/latest.json`, `results/metrics.csv`
and `results/figures/extraction-time.png`.

## Results

Measured 2026-12-04, run `20261204T110034Z-0abbb077`, desktop, Python 3.14.7,
NumPy 2.5.5.

### Frame parity

| Chunk size | Total frames | Frames/clip | Max difference vs batch |
|---:|---:|---:|---:|
| 64 | 168 | 7.0 | 4.44e-15 |
| 100 | 168 | 7.0 | 4.44e-15 |
| 137 | 168 | 7.0 | 4.44e-15 |
| 250 | 168 | 7.0 | 1.78e-15 |
| 500 | 168 | 7.0 | 1.78e-15 |
| 1,000 | 168 | 7.0 | 1.78e-15 |

Every chunk size produces 7 frames per clip, 168 frames in total, matching batch.
The maximum difference is 4.44e-15, which is float64 summation-order noise.

### Naive extraction

| Chunk size | Total frames | Retention |
|---:|---:|---:|
| 100 | 0 | 0.0% |
| 500 | 96 | 57.1% |

### Host time

| Path | P50 |
|---|---:|
| batch | 0.938 ms |
| chunk 64 | 3.760 ms |
| chunk 100 | 3.666 ms |
| chunk 137 | 1.915 ms |
| chunk 250 | 1.456 ms |
| chunk 500 | 1.271 ms |
| chunk 1,000 | 1.061 ms |

The streaming path is 3.91× the batch time at chunk 100 and 1.13× at chunk 1,000.

Observations:

- **State carry gives exact parity, not approximate parity.** The overlap buffer
  makes streaming produce the same frames as batch. The 1e-15 residual is the
  same arithmetic in a different concatenation order.
- **Naive chunking at 100 samples produces no features at all.** A 100-sample
  chunk is shorter than the 256-sample frame, so `pad_end=False` returns no
  complete frame. On a real device this would look like a silent front end even
  though audio is arriving.
- **Even 500-sample chunks lose 43% of frames.** Each 500-sample chunk yields
  two frames, but the frames that cross chunk boundaries are never computed.
  Four frames per clip survive instead of seven. The lost frames are not
  recoverable downstream.
- **Small chunks cost host time.** Ten pushes per 1,000-sample clip at chunk 100
  cost 3.9× the batch time. The feature arithmetic is the same; the overhead is
  Python call, concatenation and allocation per push. Chunk 1,000 is close to
  batch because there is only one push.
- **There is a latency/overhead trade-off.** Small chunks reduce the delay before
  the first feature but increase per-push overhead. The right size depends on the
  sample rate, frame hop and how often the application consumes features.

## Limitations

- **Host Python/NumPy only.** No MCU, DMA, ring buffer, interrupt or audio codec
  is modelled. The 3.9× overhead is a Python-level result, not an embedded one.
- The clips are synthetic 250 ms tones. No real microphone stream, clock drift,
  packet loss or variable chunk size is included.
- The naive path is a deliberately broken baseline, not a tuned alternative.
- Only one frame/hop configuration. Different overlap ratios change the amount
  of state and the frame count.
- The timing includes the per-push loop and Python allocation; it excludes the
  cost of acquiring samples.
- `flush()` emits one zero-padded final frame. Applications that need a fixed
  number of frames must account for that padding.

## References

1. Allen and Rabiner, *A Unified Approach to Short-Time Fourier Analysis and
   Synthesis*, Proceedings of the IEEE 1977.
2. TensorFlow Lite for Microcontrollers, *Audio preprocessing* example and
   streaming feature documentation.
3. Arm, *CMSIS-DSP documentation*, framing and MFCC functions.
4. MICA [`src/mica/preprocessing.py`](../../../src/mica/preprocessing.py)
   (`StreamingMFCC` and `stream_mfcc`).
5. MICA [`08-input-preprocessing/experiments/mfcc-from-scratch`](../mfcc-from-scratch/)
   (batch feature definition and validation).
