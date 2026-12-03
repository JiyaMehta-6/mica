# 01 — Model Architecture & Design

## Scope

How architectural choices change the cost of inference on a microcontroller:
parameter count, multiply-accumulates, activation memory, and the accuracy
obtained for that budget. The domain focuses on small convolutional networks,
depthwise separable convolutions and MCU-aware selection rather than large
vision models.

## Questions

- How do standard convolution, depthwise convolution and pointwise convolution
  differ in parameters and MACs for the same spatial resolution?
- At what width and depth does a small CNN stop fitting a stated SRAM/flash
  budget?
- Does the accuracy advantage of a larger model survive quantisation and
  pruning (tested in Domains 03 and 04)?

## Experiments

| Experiment | Purpose | Kind | Status |
|---|---|---|---|
| [`parameter-mac-accounting`](experiments/parameter-mac-accounting/) | Exact parameter/MAC formulas for Conv2D, depthwise, dense, pooling, verified by independent loop counters | Desktop | Implemented |
| [`mlp-vs-depthwise-cnn`](experiments/mlp-vs-depthwise-cnn/) | Train MLP, standard CNN and depthwise CNN on 8×8 synthetic images; compare accuracy, parameters, MACs, bytes and host latency | Desktop | Implemented |

## Measured summary

From `mlp-vs-depthwise-cnn` (seed 2026, synthetic 8×8, 60 epochs):

| Model | Test accuracy | Parameters | MACs | FP32 weights | Host P50 (desktop) |
|---|---:|---:|---:|---:|---:|
| MLP | 0.983 | 2,179 | 2,179 | 8,716 B | 0.0094 ms |
| Standard CNN | 1.000 | 1,299 | 21,619 | 5,196 B | 0.187 ms |
| Depthwise CNN | 1.000 | 355 | 10,995 | 1,420 B | 0.805 ms |

The important result is not the saturated accuracy. It is that the depthwise
model cuts parameters and MACs but is **slower on the host**, because the
Python depthwise kernel has low arithmetic intensity. Arithmetic cost is not
latency. A microcontroller result would require an optimised vendor kernel and
a physical measurement.

## Measurement notes

Accuracy is measured on a held-out split of the deterministic synthetic
generator. Model cost is exact arithmetic (parameters, MACs), not timing.
Timing belongs to Domain 12; memory estimation to Domain 06. Every result here
is labelled `desktop` or `estimated_*`.

## Status

**Implemented (desktop).** Two experiments, committed results, plots and
regression tests. Hardware validation remains open and would be recorded as a
new measurement class, not as a replacement for these results.
