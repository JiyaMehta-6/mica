# Direct Convolution versus im2col

## Objective

Compute the same convolution two ways — an explicit output-position loop and an
im2col patch matrix followed by GEMM — verify that the outputs agree, and measure
the host time and workspace each needs. The workspace is the point: im2col buys
speed by materialising a much larger intermediate.

## Background

A direct convolution nests loops over batch, output channel, output row, output
column, input channel and kernel position. It needs no extra storage beyond the
output, but the inner loop is short and hard to vectorise.

im2col lowers the input into a matrix whose rows are output positions and whose
columns are `input_channel × kernel_height × kernel_width` values. The
convolution becomes a single matrix multiply:

```
columns  shape: (N · OH · OW, C · KH · KW)
weights  shape: (O, C · KH · KW)
output   = columns @ weights.T + bias
```

This is attractive on a host with a tuned BLAS, and it is also how many embedded
kernels think about the problem. The cost is the patch matrix: it repeats input
values once per kernel position and can be several times the output size. On a
microcontroller that workspace may not fit at all.

## Method

| Item | Value |
|---|---|
| Batch | 1 |
| Input channels | 3 |
| Output channels | 8 |
| Kernel | 3×3, padding 1, stride 1 |
| Spatial sizes | 8×8, 16×16, 32×32 |
| Iterations | 25, plus 5 warm-up |
| Equality check | max absolute difference on the outputs |
| Timing | `perf_counter`, median and P99 |
| Seed | 2026 |

The direct implementation uses a NumPy reduction for each output position. It is
a reference loop nest, not a hand-tuned C kernel. The im2col implementation uses
the repository's strided patch extraction and a float32 matrix multiply.

## How to run

```bash
python -m mica run kernel-optimization --experiment conv-im2col
```

Runtime is a few seconds. Outputs `results/latest.json`, `results/metrics.csv`
and `results/figures/conv-time-by-size.png`.

## Results

Measured 2026-12-04, run `20261204T103613Z-d38c23b4`, desktop, Python 3.14.7,
NumPy 2.5.5.

| Spatial | MACs | Direct P50 | im2col P50 | Speedup | Workspace | Output | Workspace/output |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8×8 | 13,824 | 3.159 ms | 0.123 ms | 25.7× | 6,912 B | 2,048 B | 3.375 |
| 16×16 | 55,296 | 13.950 ms | 0.118 ms | 117.8× | 27,648 B | 8,192 B | 3.375 |
| 32×32 | 221,184 | 57.687 ms | 0.191 ms | 301.7× | 110,592 B | 32,768 B | 3.375 |

The maximum absolute difference is 3.58e-7, so the two paths compute the same
function within float32 rounding.

Observations:

- **The speedup is real but it is a host effect.** The direct path spends its
  time in Python loop overhead; the im2col path hands a large multiply to
  BLAS. A C loop nest would close much of the gap.
- **The im2col time barely moves from 8×8 to 16×16.** Both are 0.12 ms, and
  32×32 is only 0.19 ms, while MACs grow 16× across the range. At this size the
  call and allocation overhead dominates the arithmetic. The timing is not a
  compute roofline.
- **Workspace scales exactly with output positions.** The ratio is 3.375 in all
  three cases: each output position stores nine patch values per input channel
  (27 float32 values), versus eight output values. The workspace is 3.375× the
  output tensor, every time.
- **110,592 bytes of workspace at 32×32 is the deployment problem.** That is
  108 KiB for one convolution layer on a device that may have 64–256 KiB of
  SRAM. The output itself is only 32 KiB.
- **Equality does not imply equal precision.** Both paths accumulate float32,
  but the summation order differs, hence the 3.58e-7 difference. It is below the
  1e-5 equivalence threshold used here.

## Limitations

- **Desktop only.** No MCU, DSP, SIMD or fixed-point kernel was run. The
  speedup is not a microcontroller result.
- The direct kernel is deliberately naive Python. It is a correctness reference,
  not a competitive implementation.
- One layer, one kernel size, one channel configuration. Depthwise and 1×1
  convolutions have different workspace behaviour.
- The timing includes Python call overhead and allocator behaviour; it is not a
  cycle count.
- im2col workspace is measured as one contiguous patch matrix. A streaming or
  blocked kernel can reduce it at the cost of more complex code.
- The equality threshold is absolute. A larger activation range would need a
  relative tolerance.

## References

1. Chetlur et al., *cuDNN: Efficient Primitives for Deep Learning*, 2014
   (im2col/GEMM convolution).
2. Arm, *CMSIS-NN documentation*, convolution kernels and workspace handling.
3. MICA [`src/mica/kernels.py`](../../../src/mica/kernels.py) (both
   implementations).
4. MICA [`06-memory-management`](../../../06-memory-management/) (arena and
   activation budgeting).
