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

## Planned experiments

| Experiment | Purpose | Kind |
|---|---|---|
| `parameter-mac-accounting` | Exact parameter/MAC formulas for Conv2D, depthwise, dense, pooling, with brute-force verification | Desktop |
| `mlp-vs-depthwise-cnn` | Train an MLP and a depthwise-separable CNN on 8×8 synthetic images; compare accuracy, parameters, MACs and model bytes | Desktop |
| `width-depth-sweep` | Sweep width/depth under parameter and estimated activation budgets | Desktop |

## Measurement notes

Accuracy is measured on a held-out split of the same deterministic synthetic
generator. Model cost is exact arithmetic (parameters, MACs), not timing.
Timing belongs to Domain 12; memory estimation to Domain 06.

## Status

**Planned.** Directory contains scope only. Implementation follows the
foundation release; results will be added with environment and seed recorded.
