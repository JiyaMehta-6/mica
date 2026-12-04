# Detection under Dropped, Duplicated and Delayed Samples

## Objective

Corrupt a known event stream with missing, repeated or shifted samples and score
the same fixed RMS detector. The experiment reports missed events, false
positives, latency and the filled-signal error so the failure mode of each
corruption is visible.

## Background

A real stream is not a clean array. Samples can be:

- **dropped** because a bus transaction failed, a FIFO overflowed or a sensor
  missed its conversion slot;
- **duplicated** because a read was retried or a sample was consumed twice;
- **delayed** because timestamps are misaligned or a buffer was drained late.

How the consumer fills a gap matters. Holding the previous value preserves the
signal level and is a common default for slow sensors. Filling with zero is
common when a missing sample is treated as "no signal", but it injects a
broadband discontinuity. Both are measured for drop corruption.

## Method

| Item | Value |
|---|---|
| Stream | 20,000 samples, 1 kHz |
| Events | 5 bursts of 80 samples, amplitude 0.6 |
| Noise | 0.03 Gaussian |
| Window / hop | 128 / 32 samples |
| Detector | window RMS > 0.2 |
| Drop rates | 0, 1, 5, 10, 20% |
| Fill | hold previous, zero |
| Duplicate rates | 1, 5, 10% |
| Delays | 10, 50, 100 samples |
| Seed | 2026 |

Missing samples are marked NaN, then filled before windowing. Window RMS ignores
NaN when it is not filled, but the experiment fills explicitly so the two
policies can be compared. Truth is taken from the uncorrupted stream, so latency
is measured against the real event positions.

## How to run

```bash
python -m mica run streaming-inference --experiment missing-samples
```

Runtime is a few seconds. Outputs `results/latest.json`, `results/metrics.csv`,
`results/figures/drop-detection.png` and `results/figures/drop-error.png`.

## Results

Measured 2026-12-04, run `20261204T111716Z-e850f773`, simulated hardware,
Python 3.14.7, NumPy 2.5.5.

### Dropped samples

| Drop rate | Fill | Detected | Median latency | Filled RMSE |
|---:|---|---:|---:|---:|
| 0% | hold | 5/5 | 76 | 0.0 |
| 1% | hold | 5/5 | 76 | 0.00396 |
| 5% | hold | 5/5 | 76 | 0.00995 |
| 10% | hold | 5/5 | 76 | 0.01393 |
| 20% | hold | 4/5 | 78 | 0.01973 |
| 0% | zero | 5/5 | 76 | 0.0 |
| 1% | zero | 5/5 | 76 | 0.00299 |
| 5% | zero | 2/5 | 76 | 0.01126 |
| 10% | zero | 1/5 | 64 | 0.01456 |
| 20% | zero | 0/5 | — | 0.02092 |

### Duplicated samples

| Rate | Detected | Median latency | Changed samples | RMSE |
|---:|---:|---:|---:|---:|
| 1% | 5/5 | 76 | 221 | 0.00390 |
| 5% | 5/5 | 64 | 983 | 0.00939 |
| 10% | 4/5 | 70 | 1,969 | 0.01363 |

### Delayed samples

| Delay | Detected | Median latency | False positives | RMSE |
|---:|---:|---:|---:|---:|
| 10 | 5/5 | 88 | 0 | 0.0833 |
| 50 | 5/5 | 120 | 0 | 0.0684 |
| 100 | 5/5 | 172 | 7 | 0.0673 |

No drop or duplicate setting produced a false-positive window.

Observations:

- **Hold-last is far more robust than zero-fill for dropped samples.** At 10%
  loss, hold still detects all five events with the same 76-sample latency;
  zero-fill detects one. Zero-fill removes energy from the window and lowers its
  RMS below the threshold. Holding the last value preserves the local level, at
  the cost of a flat segment.
- **The filled-signal RMSE grows roughly with the loss rate.** Hold RMSE goes
  from 0.0040 at 1% to 0.0197 at 20%. The detector tolerates this because it
  measures window energy, not pointwise accuracy.
- **Duplicates are nearly harmless until they dominate.** 1% and 5% duplication
  still detect all events; 10% misses one. Repeating the previous sample is a
  low-pass distortion, and the 80-sample burst still has enough distinct energy.
- **Delay preserves detection but destroys timing.** A 50-sample shift still
  detects all five events, but the measured latency rises to 120 samples. At
  100 samples, detection is reported for all five yet there are 7 false-positive
  windows, because the burst no longer overlaps its own truth interval and the
  windows that do overlap truth see only the shifted edge. Detection is not the
  same as correct alignment.
- **Latency can appear to improve under zero-fill.** The 10% zero-fill row shows
  a 64-sample median latency on its one detection, and duplicates at 5% show 64.
  These are not improvements: only the easiest events survive, so the median is
  taken over a biased subset.
- **A single threshold is not an error-tolerant detector.** No setting adapts
  the gate to the missing-sample rate. A production system would monitor the
  loss rate and either raise the sensitivity or declare the stream degraded.

## Limitations

- **Simulation only.** No bus, DMA, FIFO, sensor clock, driver or real-time
  scheduler is modelled.
- Drop positions are independent and uniformly random. Real losses are often
  bursty during a bus fault or an overload, which is more damaging to a window.
- Duplicate corruption replaces a value with the previous one; it does not model
  inserted extra samples that change the stream length and timing.
- Delay is a whole-stream integer shift. No fractional delay, clock drift or
  per-sample timestamp jitter.
- Only two fill policies for drop. Interpolation, model-based imputation and
  retransmission are not compared.
- One event shape, amplitude, threshold and window. No adaptive detector.
- Truth is known from the simulation, which is not available in deployment.

## References

1. IEEE 802.1, *Frame loss and duplication* concepts (stream integrity).
2. TensorFlow Lite for Microcontrollers, *Streaming audio* documentation
   (fixed windows and missing input).
3. MICA [`src/mica/streaming.py`](../../../src/mica/streaming.py) (corruption,
   hold-last fill and window scoring).
4. MICA [`10-streaming-inference/experiments/window-strategies`](../window-strategies/)
   (uncorrupted baseline).
