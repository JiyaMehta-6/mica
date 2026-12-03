# Peak Activation and Weight Memory Estimates

## Objective

Quantify the two memory pools that dominate a small inference deployment:
weights and activations. For three architectures and three precisions the
experiment reports per-layer activation sizes, the peak live activation under a
sequential schedule, the high-water mark of a best-fit arena allocator, and the
weight storage. All results are **analytic estimates**, not measured SRAM or
flash usage.

## Background

A naive memory plan sums every activation tensor, as if all intermediates were
live at once. Sequential inference does not need that: after a layer consumes
its input, the input can be released. The peak live set is therefore the maximum
over layers of `input_bytes + output_bytes`, not the sum over all layers.

An arena allocator turns that schedule into offsets. Reuse can reduce the
high-water mark below the sum of tensor sizes, but alignment, allocation order
and fragmentation can push it above the liveness peak. The estimate in this
experiment uses a best-fit allocator with 8-byte alignment and excludes
allocator metadata and operator workspaces such as im2col buffers.

Weight storage is a separate pool. On many microcontrollers weights are read
from flash while activations live in SRAM; on a unified-memory part both share
one budget. The experiment reports both the combined figure and the separate
activation and parameter figures so neither interpretation is hidden.

## Method

| Item | Value |
|---|---|
| Models | `TinyMLP` (64→32→3), `TinyCNN`, `TinyDepthwiseCNN` |
| Precisions | FP32, FP16, INT8 |
| Alignment | 8 bytes |
| Budgets | 2,048, 8,192 and 32,768 bytes |
| Peak model | sequential liveness, input released after consumption |
| Arena | best-fit, coalescing free list |
| Seed | 2026 (architecture initialisation only) |

Per-layer sizes are `product(shape) × bytes_per_element`, rounded up to the
alignment. The input tensor is included in the liveness calculation.

## How to run

```bash
python -m mica run memory-management --experiment peak-activation
```

Runtime is under a second. Outputs `results/latest.json`, `results/metrics.csv`,
`results/figures/peak-activation-vs-precision.png` and
`results/figures/int8-total-bytes.png`.

## Results

Measured 2026-12-03, run `20261203T111723Z-7d8d62a7`, desktop, Python 3.14.7.
All byte values are estimates with 8-byte alignment.

| Model | Precision | Parameters | Weight bytes | Peak live activations | Naive activation sum | Arena high-water | Combined bytes |
|---|---|---:|---:|---:|---:|---:|---:|
| MLP | FP32 | 2,179 | 8,716 | 512 | 528 | 512 | 9,228 |
| MLP | FP16 | 2,179 | 4,358 | 256 | 264 | 256 | 4,614 |
| MLP | INT8 | 2,179 | 2,179 | 128 | 136 | 128 | 2,307 |
| CNN | FP32 | 1,299 | 5,196 | 2,304 | 4,432 | 2,560 | 7,756 |
| CNN | FP16 | 1,299 | 2,598 | 1,152 | 2,216 | 1,280 | 3,878 |
| CNN | INT8 | 1,299 | 1,299 | 576 | 1,112 | 640 | 1,939 |
| Depthwise | FP32 | 355 | 1,420 | 4,608 | 9,296 | 4,864 | 6,284 |
| Depthwise | FP16 | 355 | 710 | 2,304 | 4,648 | 2,432 | 3,142 |
| Depthwise | INT8 | 355 | 355 | 1,152 | 2,328 | 1,216 | 1,571 |

Observations:

- **The depthwise model has the most parameters savings and the largest
  activation peak.** Its padded depthwise layer keeps a 6×6 map and the pointwise
  layer expands to 16 channels at that resolution, so its FP32 activation peak
  is 4,608 bytes versus 2,304 for the standard CNN. Weight count and activation
  memory are independent budgets and can move in opposite directions.
- **Liveness reuse matters most for the CNN and depthwise models.** The peak is
  48–50% below the naive sum because early tensors are released as the network
  progresses. The MLP gains only 3% because it has few tensors and a small
  activation footprint.
- **Arena high-water exceeds the liveness peak** because of allocation order
  and 8-byte alignment: 2,560 vs 2,304 bytes for the CNN, 4,864 vs 4,608 for the
  depthwise model. The liveness number is a lower bound for an allocator, not a
  guarantee.
- **INT8 reduces both pools by roughly 4× relative to FP32**, but precision
  affects accuracy separately (Domain 03).
- **Budget fit is model- and precision-specific.** At INT8, the CNN's combined
  1,939 bytes fits a 2 KB model, while the MLP's 2,307 bytes does not. At FP32,
  none of the three fits 2 KB; the MLP exceeds 8 KB, while the CNN and depthwise
  models fit 8 KB. These are combined (weights + activations) budgets, not SRAM
  budgets; use the separate columns when weights live in flash.

## Limitations

- **No measurement.** There is no heap watermark, linker map, stack usage or
  allocator metadata here. A real firmware build will use more than these
  estimates.
- Operator workspaces are excluded. The NumPy convolution uses an im2col
  buffer roughly the size of the patch matrix, which a microcontroller kernel
  may avoid or may allocate.
- The arena is a model with 8-byte alignment. Real allocators use different
  alignment, metadata and allocation orders.
- Weight bytes ignore scale factors, headers, alignment and flash page
  granularity.
- The model assumes a single inference at a time and no concurrent producer
  (for example an audio or sensor DMA buffer).
- Architecture initialisation does not affect shapes, but a different model
  would produce different numbers; these are not universal constants.

## References

1. Lai et al., *CMSIS-NN: Efficient Neural Network Kernels for Arm Cortex-M
   CPUs*, arXiv:1801.06601 (tensor arena and workspace considerations).
2. Arm, *CMSIS-NN documentation*, tensor allocation API.
3. MICA [`docs/benchmark-methodology.md`](../../../docs/benchmark-methodology.md)
   (estimate versus measurement).
4. MICA [`src/mica/memory.py`](../../../src/mica/memory.py) (implementation).
