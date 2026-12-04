# Window Length Trade-off: Detection Delay versus Misses and Cost

## Objective

Sweep the analysis window from 32 to 512 samples at a fixed 25% hop and measure
how detection, delay, false positives and evaluation rate change. The event is
80 samples long, so the sweep spans windows shorter than, comparable to and much
longer than the event.

## Background

Window length controls a three-way trade-off:

- **too short**: the window sees only part of the event, so its energy estimate
  is noisy and may not cross the threshold;
- **comparable to the event**: good energy concentration, with delay set by the
  window length;
- **too long**: the event is diluted by baseline noise, and the detector has to
  wait longer before it can decide.

Holding the hop at 25% of the window keeps the overlap fraction constant at 75%,
so the comparison isolates window length rather than changing both parameters at
once.

## Method

| Item | Value |
|---|---|
| Stream | 20,000 samples, 1 kHz |
| Events | 5 bursts of 80 samples, amplitude 0.6 |
| Noise | 0.03 Gaussian |
| Windows | 32, 64, 128, 256, 512 samples |
| Hop | 25% of window (8, 16, 32, 64, 128) |
| Detector | window RMS > 0.2 |
| Seed | 2026 |

A false positive is a detecting window that does not overlap any event sample.
Latency is stream samples from event start to the end of the first detecting
window.

## How to run

```bash
python -m mica run streaming-inference --experiment window-size-tradeoff
```

Runtime is a few seconds. Outputs `results/latest.json`, `results/metrics.csv`,
`results/figures/latency-vs-window.png` and
`results/figures/detection-vs-window.png`.

## Results

Measured 2026-12-04, run `20261204T111633Z-ffce7d8e`, desktop, Python 3.14.7,
NumPy 2.5.5.

| Window | Hop | Windows | Detected | Median latency | Max latency | Evaluations/s | RMS peak |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 8 | 2,497 | 5/5 | 40 | 40 | 124.85 | 0.389 |
| 64 | 16 | 1,247 | 5/5 | 48 | 48 | 62.35 | 0.297 |
| 128 | 32 | 622 | 5/5 | 76 | 88 | 31.10 | 0.212 |
| 256 | 64 | 309 | 0/5 | — | — | 15.45 | 0.152 |
| 512 | 128 | 153 | 0/5 | — | — | 7.65 | 0.109 |

No setting produced a false-positive window at this threshold.

Observations:

- **Short windows detect fastest here.** The 32-sample window detects all five
  events with a 40-sample median delay and a 0.389 RMS peak, well above the 0.2
  threshold. The burst is 80 samples long, so even a quarter of it carries
  enough energy.
- **Latency grows with window length.** 40 → 48 → 76 samples as the window goes
  32 → 64 → 128. This is the window-fill cost: a longer window has to collect
  more samples before it can decide.
- **Long windows fail by dilution.** At 256 and 512 samples the peak RMS falls
  to 0.152 and 0.109, below the 0.2 threshold. The event energy is spread over
  many more baseline samples, so the RMS no longer clears the fixed gate. All
  five events are missed.
- **There is no free lunch in the other direction.** The 32-sample window costs
  124.85 evaluations/s and 2,497 windows, 8× more than the 512-sample window.
  It wins on latency but spends much more compute.
- **The best window is task-specific.** An 80-sample event favours a window
  comparable to or shorter than the event at this threshold. For a slower event
  or a lower SNR, a longer window would be needed to accumulate energy; the
  optimum would move.
- **The fixed threshold drives the cliff.** The 256-sample case is not
  marginally noisy; its peak is 24% below the gate. A lower threshold would
  recover it but would also change the false-positive behaviour, which is why
  the threshold is held fixed across the sweep.

## Limitations

- **One event length and amplitude.** The 80-sample event is the scale that
  makes 32–128 samples attractive. A different event duration would shift the
  optimum.
- **One noise level and one threshold.** No receiver-operating-characteristic
  curve or threshold sweep is reported.
- **Detector is RMS only.** A matched filter, spectral detector or learned model
  would have different window-length sensitivity.
- **Host timing.** The RMS cost is a Python/NumPy batch measurement, not an MCU
  cycle count.
- Events are well separated and identical. No overlapping events, varying
  amplitudes or non-stationary noise.
- Latency is algorithmic and excludes acquisition, transfer and scheduling.

## References

1. Oppenheim and Schafer, *Discrete-Time Signal Processing*, windowed analysis
   and time-frequency resolution.
2. TensorFlow Lite for Microcontrollers, *Streaming audio* documentation.
3. MICA [`src/mica/streaming.py`](../../../src/mica/streaming.py) (window
   slicing, RMS and event stream).
4. MICA [`10-streaming-inference/experiments/window-strategies`](../window-strategies/)
   (hop comparison at a fixed window).
