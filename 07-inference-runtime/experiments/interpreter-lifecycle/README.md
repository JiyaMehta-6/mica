# Interpreter Lifecycle and Dispatch Overhead

## Objective

Rebuild the reference CNN as an explicit operation graph and measure what the
runtime around a model costs: building and validating the graph, invoking it,
resetting it and closing it. The experiment compares a direct `forward` call
with interpreted invocation and checks that the interpreter produces identical
logits.

## Background

A model file is not a runtime. Between `load` and the first prediction a runtime
must:

1. parse the graph and resolve every operator type in a registry,
2. check that every input tensor is available before it is read,
3. bind constant tensors (weights, biases) once,
4. allocate or plan activation storage,
5. then dispatch each node in order on every invocation.

A reference implementation makes these steps explicit. The interpreter here
stores an ordered list of `Operation` records, a registry of operator callables,
and a constant table. `prepare()` performs the validation; `invoke()` walks the
list and calls the registry. Each node is timed with `perf_counter_ns`, so the
published operator times include instrumentation overhead and are an upper
bound for this Python implementation.

## Method

| Item | Value |
|---|---|
| Model | `image-tiny-cnn` (1,299 parameters) |
| Graph | 7 operations, 5 operator types |
| Operator types | `conv2d`, `relu`, `global_average_pool`, `flatten`, `dense` |
| Inputs per check | 5 seeded samples |
| Prepare samples | 50 fresh interpreters |
| Timed invocations | 100, plus 10 warm-up |
| Per-operator samples | 30 invocations, median |
| Seed | 2026 |

The direct path calls `model.forward(x, cache=False)`, which uses the same
convolution and dense arithmetic. The interpreted path runs the graph through
the registry. Both are float32 and use the same weights, so the logits should be
identical except for operation order.

## How to run

```bash
python -m mica run inference-runtime --experiment interpreter-lifecycle
```

Runtime is a few seconds. Outputs `results/latest.json`, `results/metrics.csv`
and `results/figures/per-operator-time.png`.

## Results

Measured 2026-12-04, run `20261204T104633Z-1b9e25cf`, desktop, Python 3.14.7,
NumPy 2.5.5.

| Phase | P50 |
|---|---:|
| Build + prepare (fresh interpreter) | 0.0668 ms |
| Direct `forward` | 0.673 ms |
| Interpreted `invoke` | 0.696 ms |
| Dispatch overhead ratio | 1.034× |

| Operator | Type | Median time | Share of traced total |
|---|---|---:|---:|
| conv1 | conv2d | 0.2542 ms | 42.0% |
| conv2 | conv2d | 0.2599 ms | 43.0% |
| global_average_pool | global_average_pool | 0.0416 ms | 6.9% |
| relu1 | relu | 0.0156 ms | 2.6% |
| relu2 | relu | 0.0150 ms | 2.5% |
| classifier | dense | 0.0150 ms | 2.5% |
| flatten | flatten | 0.0034 ms | 0.6% |
| **Sum** | | **0.6046 ms** | 100% |

Output difference against the direct model is **0.0** on all five samples. After
`reset()` the next invocation has count 1 and its logits differ by **0.0** from
the first invocation.

All four failure modes were detected with a specific exception:

| Case | Exception |
|---|---|
| Unregistered operator at `prepare()` | `KeyError` |
| `invoke()` before `prepare()` | `RuntimeError` |
| Missing input tensor | `ValueError` |
| `invoke()` after `close()` | `RuntimeError` |

Observations:

- **Dispatch overhead is small at this scale: 3.4%.** A direct call is 0.673 ms
  and an interpreted call is 0.696 ms, a difference of 0.023 ms across seven
  nodes: about 3.3 µs per node. That is Python dictionary and call overhead, not
  a hardware dispatch cost.
- **The two convolutions dominate; their relative cost does not follow MACs.**
  Both take about 0.26 ms even though conv2 has far more multiply-accumulates
  than conv1. The im2col allocation and BLAS call overhead dominate at this small
  spatial size, the same effect measured in Domain 05 and Domain 12.
- **The traced operator total is less than the interpreted P50** (0.6046 vs
  0.6961 ms). The remaining ~0.09 ms is the interpreter loop itself plus the
  instrumentation calls that are outside the per-operator timers. The two
  numbers are not additive in a strict sense because the timers add their own
  overhead.
- **Prepare is cheap here but grows with the graph, not the input.** Building
  and validating seven nodes takes 0.067 ms. It is paid once, so at 100
  invocations it is under 0.1% amortised. A firmware runtime would do the same
  work in C at load time, not per inference.
- **Reset is state, not reallocation.** `reset()` clears the invocation count
  and timing records without touching weights or buffers. The output after reset
  is identical, which is the property a long-running device needs.
- **Errors are specific and early.** The unknown operator is rejected during
  prepare, before any inference; missing inputs are rejected before the first
  node runs. A runtime that fails midway through a graph leaves partial state
  and is much harder to recover.

## Limitations

- **Python reference runtime, desktop only.** No MCU interpreter, RTOS, thread,
  cache or instruction-cache model was involved.
- Per-operator timing uses `perf_counter_ns` around each call. The instrumentation
  inflates short operators and makes the sum an upper bound.
- The direct `forward` path and the interpreter share the same NumPy kernels, so
  this isolates dispatch structure, not kernel quality.
- Timings come from a shared desktop host and vary run to run; the ratio is more
  meaningful than any single microsecond value.
- The graph is a fixed chain. A real runtime also handles branches, multiple
  outputs, dynamic shapes, memory reuse and tensor lifetime.
- The registry is a Python dict keyed by string. A firmware registry would be a
  static table and would have different code-size and lookup costs.
- `close()` only marks the interpreter unusable; it does not model releasing
  device memory or unloading code.

## References

1. TensorFlow Lite for Microcontrollers, *MicroInterpreter* lifecycle
   (`AllocateTensors`, `Invoke`, `Reset`) and operator resolver documentation.
2. Arm, *CMSIS-NN documentation*, operator interfaces used by an inference
   runtime.
3. MICA [`src/mica/runtime.py`](../../../src/mica/runtime.py) (interpreter and
   registry).
4. MICA [`02-model-graphs`](../../../02-model-graphs/) (operator inventory and
   compatibility).
