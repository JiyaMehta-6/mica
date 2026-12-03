# Glossary

Terms are defined as they are used in MICA. Where a term has a broader meaning
elsewhere, the embedded-ML interpretation is given.

## A

**Activation** — The output tensor of an operator (or the function producing
it). "Peak activation memory" is the maximum simultaneous live activation
storage, not the sum of all tensors.

**Affine quantisation** — Mapping a real value to an integer with a scale and
zero point: `q = clamp(round(x/s) + z)`, `x̂ = s(q − z)`. Also called
asymmetric quantisation when `z ≠ 0`.

**Arena (tensor arena)** — A contiguous memory region reserved by a runtime for
intermediate tensors. TFLM uses an application-provided arena; its size is a
deployment decision.

**AWGN** — Additive white Gaussian noise. A convenient synthetic perturbation,
not a complete model of sensor noise.

## C

**Calibration dataset** — A small, representative input sample used to collect
activation ranges for post-training quantisation. It should reflect deployment
data, not the test set.

**CMSIS-NN** — Arm's optimised neural-network kernel library for Cortex-M
processors, distributed under Apache-2.0.

**Cold start** — The first inference after initialisation, including allocation,
code loading and cache warming. Reported separately from steady state.

**Convolution (depthwise separable)** — A depthwise convolution (one filter per
input channel) followed by a 1×1 pointwise convolution. Reduces multiply-
accumulates relative to a standard convolution at similar channel widths.

## D

**Depthwise convolution** — Spatial convolution applied independently to each
input channel. Parameter count is `k_h · k_w · C`, without a channel-mixing term.

**Dynamic-range quantisation** — Quantisation that computes activation scales at
runtime from observed ranges; weights are typically quantised ahead of time.

## E

**Energy per inference** — Integral of supply power over the inference window,
in millijoules. Depends on clock, voltage, memory access and the measurement
window.

**ESP-NN** — Espressif's optimised kernel library for ESP32-family processors,
Apache-2.0.

## F

**FLOPs vs MACs** — A multiply-accumulate is one multiply and one add. Counting
"FLOPs" as 2×MACs is common; MICA states which convention is used. Neither
equals latency.

**FP16 / FP32** — IEEE 754 binary16 and binary32 formats. FP16 halves storage
but has much less range/precision; not all MCUs implement it in hardware.

**Full-integer quantisation** — Weights and activations are int8 (or another
integer type), with input/output conversion at the model boundary.

## G

**Golden dataset / vector** — A committed input and expected output used to
detect unintended behaviour changes. Generated once from verified code, then
treated as a regression oracle.

## H

**Huffman coding** — Lossless entropy coding of weights or indices, often after
clustering. Reduces storage, complicates random access.

## I

**im2col** — Lowering a convolution to a matrix multiply by materialising
patches as columns. Fast on CPUs with good GEMM, at the cost of extra memory.

**INT4 / INT8** — Signed 4-bit and 8-bit integer formats. INT4 reduces storage
and bandwidth further but needs careful scale selection and often mixed kernels.

## K

**Kalman filter** — Recursive linear-Gaussian state estimator with predict and
update steps. The extended Kalman filter linearises a nonlinear model.

## L

**Latency** — Time from input availability to output availability. Must specify
what is included (preprocessing, inference, postprocessing).

**LiteRT / TFLite Micro** — Google's runtime family for on-device inference.
TFLM targets microcontrollers and requires a static tensor arena.

**Low-rank factorisation** — Approximating a weight matrix `W` as `U V` with
inner dimension `r < min(m, n)`, reducing parameters and compute.

## M

**MAC** — Multiply-accumulate. The dominant cost unit for dense and convolution
layers.

**MFCC** — Mel-frequency cepstral coefficients. A compact spectral feature
computed from a mel filterbank and the discrete cosine transform.

**Model size** — Storage occupied by weights and metadata. Not the same as RAM
required to execute the model.

## O

**ONNX** — Open Neural Network Exchange, a portable graph format with an
operator specification and shape inference.

**OOD (out-of-distribution)** — Inputs drawn from a distribution different from
training. Relevant to drift and confidence degradation.

**Operator fusion** — Combining adjacent operators (for example convolution +
bias + activation) to avoid intermediate storage and launch overhead.

## P

**P50 / P90 / P99** — Latency percentiles. P99 is the value below which 99% of
observations fall. Tail estimates need enough samples to be meaningful.

**Per-channel quantisation** — One scale (and zero point) per output channel.
Usually more accurate than per-tensor for weights; requires per-channel kernels.

**Per-tensor quantisation** — One scale for an entire tensor. Simpler and
cheaper, but sensitive to outliers.

**Post-training quantisation (PTQ)** — Quantising a trained float model, often
with a calibration pass. No retraining required.

**Pruning** — Removing weights or structures. Unstructured pruning produces
sparsity; structured pruning removes channels/filters and can reduce dense
compute.

## Q

**Quantisation-aware training (QAT)** — Training with simulated quantisation
so the model adapts to low-precision arithmetic.

## R

**Roofline** — Performance model bounded by memory bandwidth and compute peak.
Useful for reasoning about kernel bottlenecks.

**RTOS** — Real-time operating system. Relevant to scheduling, priorities,
jitter and watchdog integration.

## S

**SRAM / flash** — Volatile working memory and non-volatile code/weight storage
on an MCU. Flash reads are typically slower and higher-energy than SRAM.

**Structured pruning** — Removing entire filters, channels, heads or layers so
that dense tensor shapes shrink. Hardware-friendly compared with random sparsity.

**Symmetric quantisation** — Affine quantisation with zero point fixed at 0,
common for weights.

## T

**Tensor** — A multidimensional array with a shape and dtype. In embedded
runtimes, layout (NHWC/NCHW) and alignment matter.

**Throughput** — Completed inferences per unit time. Related to but distinct
from latency, especially with batching or pipelining.

**TinyML** — Machine learning on microcontroller-class devices, typically
kilobytes of RAM and milliwatt power budgets.

## W

**WCET** — Worst-case execution time. A formal bound, usually obtained by static
analysis; empirical maxima from a test run are not WCET.

**Watchdog** — A timer that resets the system if software fails to service it
within a deadline. Useful for recovering from hangs, but not a substitute for
correct scheduling.

**Weight sharing** — Storing a small codebook and indices instead of unique
weights, reducing model size at the cost of indirection.

## Z

**Zero point** — The integer value that represents real zero in affine
quantisation. It lets integer arithmetic represent asymmetric ranges.
