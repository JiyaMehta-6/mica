# Sliding versus Tumbling Windows: Latency, Misses and Compute

## Objective

Score a fixed RMS detector on a synthetic event stream under four sliding hops
and a tumbling baseline. Report detection latency in samples, missed events,
false-positive windows and detector evaluations per second.

## Background

A streaming detector does not see isolated samples; it sees windows. Two
parameters dominate the behaviour:

- **window length** — how much evidence the detector gets,
- **hop** — how often the detector runs.

Sliding windows overlap, so an event can be caught soon after it starts but the
detector runs often. Tumbling windows do not overlap, so they are cheap but an
event that straddles a boundary is split between two windows. The overlap
fraction is `1 − hop/window`; a hop of 16 with a 128-sample window is 87.5%
overlap.

Latency here is **algorithmic**: the number of stream samples from the event
start to the end of the first detecting window. It is not wall-clock inference
time. A real system adds sensor delay, bus transfer, scheduling jitter and model
execution on top.

## Method

| Item | Value |
|---|---|
| Stream | 20,000 samples, 1 kHz (20 s) |
| Events | 5 bursts at 2,000 / 5,000 / 8,500 / 12,000 / 16,000 |
| Event shape | 80-sample Hann-windowed 50 Hz burst |
| Event amplitude | 0.6 |
| Baseline noise | 0.03 Gaussian |
| Window | 128 samples |
| Hops | 16, 32, 64, 128, tumbling (128) |
| Detector | window RMS > 0.2 |
| Seed | 2026 |

The threshold is fixed across strategies so the comparison is about window
placement, not threshold tuning. A false positive is a detecting window that
does not overlap any event sample.

## How to run

```bash
python -m mica run streaming-inference --experiment window-strategies
```

Runtime is a few seconds. Outputs `results/latest.json`, `results/metrics.csv`,
`results/figures/latency-vs-hop.png` and
`results/figures/evaluations-vs-hop.png`.

## Results

Measured 2026-12-04, run `20261204T111559Z-968aa813`, desktop, Python 3.14.7,
NumPy 2.5.5.

| Strategy | Windows | Evaluations/s | Detected | Missed | Median latency | Max latency |
|---|---:|---:|---:|---:|---:|---:|
| sliding hop 16 | 1,243 | 62.15 | 5/5 | 0 | 64 | 72 |
| sliding hop 32 | 622 | 31.10 | 5/5 | 0 | 76 | 88 |
| sliding hop 64 | 311 | 15.55 | 5/5 | 0 | 96 | 120 |
| sliding hop 128 | 156 | 7.80 | 3/5 | 2 | 120 | 128 |
| tumbling 128 | 156 | 7.80 | 3/5 | 2 | 120 | 128 |

No strategy produced a false-positive window at this threshold.

Observations:

- **Smaller hops buy latency, not sensitivity, until the hop reaches the window
  length.** Hop 16 detects every event with a 64-sample median delay; hop 64
  still detects every event but delays to 96 samples. Evaluations per second
  fall by 4.0× from hop 16 to hop 64.
- **A hop equal to the window length behaves like tumbling and misses events.**
  Both detect only 3 of 5 events. An 80-sample event that straddles the 128-
  sample boundary is split into two windows, each with less than the threshold
  energy. Overlap is what keeps the event intact in at least one window.
- **Latency is bounded by the hop once the energy is sufficient.** A window
  ending `k` samples after the event start contains `k` event samples. With hop
  16 the first such window ends at most 16 samples after the start, but the
  measured median is 64 because 16 samples of the 0.6-amplitude burst do not
  clear the 0.2 RMS gate while 64 do. With hop 128 the grid phase can leave the
  first qualifying window end nearly a full hop later.
- **Compute scales with the number of windows, not the stream length alone.**
  The hop-16 strategy evaluates 1,243 windows for a 20 s stream, 62 per second.
  Halving the hop doubles the evaluations; doubling it halves them.
- **A fixed threshold plus a fixed event amplitude makes the miss result
  specific.** A lower threshold would catch the split tumbling events but would
  eventually admit noise. The point is the interaction, not an absolute best
  configuration.

## Limitations

- **The detector is RMS, not a model.** No learned classifier, feature extractor
  or temporal model is involved. A real detector's failure modes differ.
- **One event shape, amplitude and noise level.** The 80-sample burst and 0.2
  threshold were not swept here; the window-length experiment does part of that.
- **Latency is algorithmic.** It excludes sensor acquisition, bus transfer,
  scheduling and model execution. No wall-clock end-to-end latency is claimed.
- **Host timing only.** The RMS cost is a Python/NumPy batch measurement, not an
  MCU cycle count.
- Events are independent and well separated. No overlapping events, varying
  amplitudes or background non-stationarity.
- False positives are counted per window, not per event or per second, so a
  strategy with more windows has more opportunities to produce one.

## References

1. Allen and Rabiner, *A Unified Approach to Short-Time Fourier Analysis and
   Synthesis*, Proceedings of the IEEE 1977 (windowed analysis).
2. TensorFlow Lite for Microcontrollers, *Streaming audio* documentation.
3. MICA [`src/mica/streaming.py`](../../../src/mica/streaming.py) (window
   slicing, RMS and synthetic event stream).
4. MICA [`10-streaming-inference/experiments/window-size-tradeoff`](../window-size-tradeoff/)
   (window-length sweep).
