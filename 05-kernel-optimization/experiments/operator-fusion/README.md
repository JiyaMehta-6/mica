# Conv+ReLU Fusion: Traffic and Allocation

## Objective

Compare an unfused convolution-plus-ReLU with a fused variant that applies the
activation in the output buffer. The experiment separates three things that are
often conflated: arithmetic, memory traffic and live allocation. It also records
the measured host time, which does **not** improve here.

## Background

An unfused graph treats Conv and ReLU as two operators:

```
conv_out = conv(x, W) + b     # write A bytes
relu_out = max(conv_out, 0)   # read A, write A
```

A fused kernel applies the activation before storing the result:

```
out = max(conv(x, W) + b, 0)  # write A once
```

The arithmetic is identical. The difference is that the intermediate activation
is never materialised, so the traffic drops from three passes over the tensor to
one, and one buffer is removed. On a microcontroller both effects matter: SRAM is
scarce and memory traffic costs cycles and energy.

The experiment uses NumPy's in-place `np.maximum(conv, 0, out=conv)` to model the
allocation saving. It does not model a register-level fused kernel that avoids
the intermediate store entirely, so the measured time is not the full fusion
benefit.

## Method

| Item | Value |
|---|---|
| Batch | 1 |
| Input / output channels | 3 → 8 |
| Kernel | 3×3, padding 1 |
| Spatial sizes | 8×8, 16×16, 32×32 |
| Iterations | 30, plus 5 warm-up |
| Equality check | max absolute difference |
| Allocation | `tracemalloc` current and peak per call |
| Seed | 2026 |

The traffic model counts only the output activation passes. Input and weight
reads are common to both variants and are excluded. For an activation of `A`
bytes:

| Variant | Writes | Reads | Traffic |
|---|---:|---:|---:|
| unfused | 2 | 1 | 3A |
| fused | 1 | 0 | A |

## How to run

```bash
python -m mica run kernel-optimization --experiment operator-fusion
```

Runtime is a few seconds. Outputs `results/latest.json`, `results/metrics.csv`
and `results/figures/peak-allocation.png`.

## Results

Measured 2026-12-04, run `20261204T103904Z-5adf0999`, desktop, Python 3.14.7,
NumPy 2.5.5.

| Spatial | Activation | Fused traffic | Unfused traffic | Saved | Retained fused | Retained unfused | Retained ratio |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8×8 | 2,048 B | 2,048 B | 6,144 B | 4,096 B | 6,153 B | 8,201 B | 1.33× |
| 16×16 | 8,192 B | 8,192 B | 24,576 B | 16,384 B | 12,201 B | 20,489 B | 1.68× |
| 32×32 | 32,768 B | 32,768 B | 98,304 B | 65,536 B | 36,777 B | 69,641 B | 1.89× |

| Spatial | Fused P50 | Unfused P50 | Speedup |
|---:|---:|---:|---:|
| 8×8 | 0.136 ms | 0.123 ms | 0.91× |
| 16×16 | 0.163 ms | 0.145 ms | 0.89× |
| 32×32 | 0.228 ms | 0.224 ms | 0.98× |

The outputs are bit-identical (max absolute difference 0.0).

Observations:

- **The retained-bytes difference is exactly the activation buffer.** At 8×8 the
  unfused path keeps 2,048 extra bytes; at 16×16 it keeps 8,288 (8,192 plus
  tuple overhead); at 32×32 it keeps 32,864. This is the intermediate that fusion
  removes.
- **Peak allocation is the wrong metric here.** Peak is dominated by the im2col
  patch matrix, which is larger than the output and is freed before the ReLU
  step. Both variants hit the same peak, so the peak ratio is 1.0. The retained
  bytes after the call expose the difference.
- **No host speedup was measured.** The fused NumPy path is 0.89–0.98× the
  unfused time, i.e. slightly slower. The in-place maximum still reads and writes
  the buffer, and the extra function call is not free. The case for fusion here
  is memory, not host time.
- **The traffic saving is two-thirds of the activation passes.** At 32×32,
  65,536 bytes of output traffic are removed. A real fused kernel would also
  avoid one store of the intermediate, which this NumPy model does not.
- **The relative benefit grows with tensor size.** The saved buffer is a larger
  fraction of the live set as the activation grows: 1.33× at 8×8, 1.89× at
  32×32. Small layers are dominated by weights and workspace.

## Limitations

- **Desktop NumPy only.** No C kernel, DSP, SIMD or MCU was used. The timing is
  not a microcontroller result.
- The in-place variant is not a true register-fused kernel. It models the
  allocation saving and the traffic formula, not the instruction-level effect.
- `tracemalloc` sees Python-visible allocations. NumPy's native allocator and
  the im2col workspace may not be fully represented.
- The traffic model excludes input, weight and patch-matrix traffic. It is a
  comparison of activation passes, not total bytes moved.
- One layer and one activation function. Fusing pooling, batch norm or a residual
  add has different constraints.
- The timing difference is small and within run-to-run noise on a shared host;
  the direction (no speedup) is consistent across the three sizes but should not
  be over-interpreted.

## References

1. TensorFlow Lite for Microcontrollers, *Operator fusion* and
   *Memory planning* documentation.
2. Arm, *CMSIS-NN documentation*, fused activation in convolution kernels.
3. MICA [`src/mica/kernels.py`](../../../src/mica/kernels.py) (both variants).
4. MICA [`06-memory-management`](../../../06-memory-management/) (peak
   activation and buffer reuse).
