# 10 — Streaming Inference

## Scope

Continuous data arrives as a stream, not a batch. This domain implements
sliding and tumbling windows, circular buffers, segmentation and continuous
inference, and quantifies the trade-off between window size and detection
latency.

## Questions

- How much overlap is needed for reliable event detection, and what does it cost
  per second?
- How do sliding and tumbling windows differ in latency and compute?
- What happens to detection when samples are late, missing or duplicated?
- How is buffer state maintained without dynamic allocation?

## Planned experiments

| Experiment | Purpose | Kind |
|---|---|---|
| `circular-buffer` | Fixed-capacity ring buffer with overwrite/underrun semantics and tests | Desktop |
| `window-strategies` | Sliding vs tumbling windows on anomaly windows; detection latency and inference rate | Desktop |
| `window-size-tradeoff` | Window length sweep: detection delay, false positives, compute | Desktop |
| `missing-samples` | Drop/delay/duplicate samples; measure detection degradation and recovery | Desktop |

## Measurement notes

Every latency result states whether it is algorithmic (window delay) or
wall-clock inference time. The two are different. Compute per second is derived
from window overlap and model cost, and is labelled as a model-based estimate.

## Status

**Planned.** Scope documented; implementation follows the foundation release.
