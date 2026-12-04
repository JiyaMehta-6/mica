# 05 — Operator & Kernel Optimization

## Scope

What happens below the model graph: how convolution is lowered, how fixed-point
arithmetic behaves, and what operator fusion removes. The experiments use small,
inspectable reference kernels so the arithmetic and memory effects are visible;
they do not claim microcontroller performance.

Vendor kernels (CMSIS-NN, ESP-NN) are documented as a mapping and deployment
target, but no vendor library or board toolchain was run in this phase.

## Questions

- How much does im2col lowering cost in workspace, and when is it worthwhile?
- What are the rounding, saturation and overflow rules of Q1.15/Q1.31
  arithmetic, and when does a 32-bit accumulator fail?
- What does Conv+ReLU fusion remove: compute, memory traffic, or both?
- Which vendor kernel implements a given operator, and under what constraints?

## Experiments

| Experiment | Purpose | Kind | Status |
|---|---|---|---|
| [`conv-im2col`](experiments/conv-im2col/) | Direct loop convolution vs im2col+GEMM; equality, host time and workspace | Desktop | Implemented |
| [`fixed-point-matmul`](experiments/fixed-point-matmul/) | Q1.15/Q1.31 matmul error, saturation and accumulator overflow | Desktop | Implemented |
| [`operator-fusion`](experiments/operator-fusion/) | Conv+ReLU traffic and live-allocation comparison | Desktop | Implemented |
| `vendor-kernel-mapping` | CMSIS-NN/ESP-NN operator constraints and optional board build | Documentation + hardware | Planned |

## Measured summary

Run on 2026-12-04, Python 3.14.7, NumPy 2.5.5, desktop.

**im2col** (`20261204T103613Z-d38c23b4`): both paths agree within 3.58e-7. The
direct loop takes 3.16 ms at 8×8, 13.95 ms at 16×16 and 57.69 ms at 32×32; the
im2col path takes 0.123 ms, 0.118 ms and 0.191 ms. The speedups are 25.7×,
117.8× and 301.7×, but the im2col time barely moves while MACs grow 16×, so this
is a host BLAS and overhead effect, not a compute roofline. Workspace is 3.375×
the output in every case: 6,912 B, 27,648 B and 110,592 B.

**Fixed point** (`20261204T103745Z-0050c6fb`): with inputs normalised by
`1/(2√K)`, Q1.15 max error stays near 2.5e-5 and Q1.31 near 4e-10, with no
saturation. With full-scale inputs, a Q1.15 int32 accumulator wraps on 2 of 64
outputs at inner dimension 8, 269 of 1,024 at 32 and 1,819 of 4,096 at 64. The
extreme four-term case wraps to `-8` instead of saturating to `+32767`. Q1.31
int64 wraps at the same counts because full-scale products are also near the
64-bit boundary after the same number of terms. Q1.15 int64 avoids the wrap but
still saturates the output range (2,851 of 4,096 at dimension 64).

**Fusion** (`20261204T103904Z-5adf0999`): fused and unfused outputs are
bit-identical. The traffic model removes 4,096 B, 16,384 B and 65,536 B at 8×8,
16×16 and 32×32. Retained allocation after the call drops from 8,201 to 6,153 B,
20,489 to 12,201 B, and 69,641 to 36,777 B (1.33×, 1.68× and 1.89×). No host
speedup was measured: the fused path is 0.89–0.98× the unfused time.

## What the experiments establish

- im2col can be much faster on a host, but its workspace is a hard deployment
  constraint: 108 KiB for one 32×32 layer.
- Q1.15 with a 32-bit accumulator is not safe for general dot products; the
  overflow count grows with inner dimension and is invisible in mean error.
- Q1.31 needs 64-bit accumulation, and even that can overflow at full scale.
- Conv+ReLU fusion removes an intermediate buffer and two of three activation
  passes; the benefit is memory, not measured host time.

## Important limits

- **Desktop only.** No MCU, DSP, SIMD, CMSIS-NN, ESP-NN or board run. The
  speedups and timings are host results.
- The direct convolution is a Python reference, not a tuned C kernel.
- Fixed-point experiments model arithmetic in NumPy; they do not measure a
  hardware multiplier, pipeline or cycle count.
- The fusion implementation is in-place NumPy, not a register-level fused
  kernel.
- `tracemalloc` does not fully represent native NumPy allocations.
- One convolution shape family, one kernel size, uniform random inputs.
- Vendor-kernel mapping remains planned; no support claim is made without a
  pinned version and a build.

## Status

**Implemented (desktop).** Three experiments with committed results, figures and
regression tests. Vendor kernel builds and board measurements belong to the
embedded phase.
