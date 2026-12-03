# 05 — Operator & Kernel Optimization

## Scope

What happens below the model graph: how convolution and matrix multiplication
are lowered, how fixed-point arithmetic behaves, how operator fusion changes
memory traffic, and how vendor kernels such as CMSIS-NN and ESP-NN map onto the
same operations.

## Questions

- How much does im2col lowering cost in memory, and when is it worthwhile?
- How do reference loop implementations compare with vectorised NumPy on the
  host?
- What are the rounding, saturation and overflow rules of Q15/Q31 arithmetic,
  and how do they change results?
- What does fusion remove: compute, memory traffic, or both?
- Which vendor kernel implements a given operator, and under what constraints?

## Planned experiments

| Experiment | Purpose | Kind |
|---|---|---|
| `conv-im2col` | Naive convolution vs im2col/GEMM; verify equality and measure host cost | Desktop |
| `fixed-point-matmul` | Q15/Q31 multiply-accumulate with saturation; error and overflow analysis | Desktop |
| `operator-fusion` | Model the memory traffic saved by Conv+ReLU fusion | Simulated/desktop |
| `vendor-kernel-mapping` | Document CMSIS-NN/ESP-NN support and constraints; compile where a toolchain exists | Documentation + optional hardware |

## Measurement notes

Host NumPy timing measures the host, not the MCU. Vendor-kernel claims require a
board run with compiler flags and cycle source. Fixed-point results are
bit-exact and can be validated on the host.

## Status

**Planned.** Scope documented; implementation follows the foundation release.
