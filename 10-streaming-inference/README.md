# 10 — Streaming Inference

## Scope

Continuous data arrives as a stream, not a batch. This domain implements a
fixed-capacity ring buffer, sliding and tumbling windows, a deterministic event
stream with known ground truth, sample-loss corruption and a simple RMS
detector. It measures the trade-off between window size, hop, detection latency,
missed events and compute.

All experiments are host simulations. Latency is **algorithmic** (stream samples
from event start to the detecting window end) unless explicitly labelled as
wall-clock; the detector cost is a desktop Python/NumPy measurement.

## Questions

- How much overlap is needed for reliable event detection, and what does it cost
  per second?
- How do sliding and tumbling windows differ in latency and compute?
- What happens to detection when samples are dropped, duplicated or delayed?
- How is buffer state maintained without dynamic allocation?

## Experiments

| Experiment | Purpose | Kind | Status |
|---|---|---|---|
| [`circular-buffer`](experiments/circular-buffer/) | Fixed-capacity ring buffer semantics, footprint and push cost | Desktop | Implemented |
| [`window-strategies`](experiments/window-strategies/) | Sliding hops versus tumbling; latency, misses and evaluations/s | Desktop | Implemented |
| [`window-size-tradeoff`](experiments/window-size-tradeoff/) | 32–512 sample window sweep at fixed 25% hop | Desktop | Implemented |
| [`missing-samples`](experiments/missing-samples/) | Drop/duplicate/delay corruption; hold-last versus zero-fill | Simulated hardware | Implemented |

## Measured summary

Run on 2026-12-04, Python 3.14.7, NumPy 2.5.5.

**Circular buffer** (`20261204T111504Z-a7db87bf`): a 256-sample float32 buffer
uses 1,024 B and matches `deque(maxlen=256)` on 5 × 10,000 random pushes with 0
retained-sample mismatches and 9,744 overwrites per sequence. Steady-state push
P50 is 826 ns and P99 2,571 ns (1.21 M pushes/s) on the host.

**Window strategies** (`20261204T111559Z-968aa813`): with a 128-sample window and
an 80-sample event, hop 16 detects 5/5 at a 64-sample median latency for 62.15
evaluations/s; hop 32 detects 5/5 at 76 samples for 31.10/s; hop 64 detects 5/5
at 96 samples for 15.55/s. Hop 128 and tumbling both detect only 3/5, because an
event straddling the boundary is split. No false positives at threshold 0.2.

**Window size** (`20261204T111633Z-ffce7d8e`): at a fixed 25% hop, 32, 64 and
128-sample windows detect 5/5 with 40, 48 and 76-sample median latency and
124.85, 62.35 and 31.10 evaluations/s. At 256 and 512 samples the peak RMS falls
to 0.152 and 0.109, below the 0.2 gate, so all events are missed.

**Missing samples** (`20261204T111716Z-e850f773`): hold-last filling at 10% drop
still detects 5/5 at the clean 76-sample latency (RMSE 0.0139); zero-fill detects
1/5. At 20% drop, hold detects 4/5 and zero-fill 0/5. Duplication at 10% detects
4/5. A 50-sample delay still detects 5/5 but latency rises to 120 samples; a
100-sample delay shows 7 false-positive windows because the burst no longer
overlaps its truth interval.

## What the experiments establish

- A ring buffer gives bounded memory and exact overwrite-oldest semantics with no
  allocation per push. The host cost is small but is not an MCU cycle count.
- Overlap is what prevents boundary-split misses: a hop equal to the window
  length is as fragile as tumbling.
- Window length is a first-class detector parameter. Too long dilutes the event
  below a fixed threshold; too short increases compute and can become
  noise-sensitive.
- Detection latency and correct alignment are different. A delay can preserve
  event detection while shifting every timestamp and creating false positives.
- Missing-sample policy dominates loss tolerance in this detector. Holding the
  last value preserves window energy; zero-fill erases it.

## Important limits

- **Host simulation.** No MCU, interrupt, DMA, FIFO, bus, RTOS or real-time
  deadline is modelled. No wall-clock end-to-end latency is claimed.
- The detector is an RMS threshold, not a learned model. Different detectors have
  different window and corruption sensitivity.
- Events are synthetic, identical, well separated and known exactly.
- One event length (80 samples), one amplitude, one noise level and one threshold
  in the strategy experiments; the window-size sweep changes only the window.
- Latency is measured in stream samples. It excludes acquisition, transfer,
  scheduling and inference execution.
- The circular-buffer timing is a Python method call, not an embedded cycle
  count, and no concurrent producer/consumer is tested.
- Missing samples are independent and uniform, not bursty. Delay is integer and
  whole-stream, not fractional drift.

## Status

**Implemented (desktop / simulated hardware).** Four experiments with committed
results, figures and regression tests. ISR-driven buffers, DMA, real-time
scheduling and on-device streaming remain firmware-phase work.
