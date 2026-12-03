# Boundary Tests

## Objective

Execute the documented edges of four subsystems — affine quantisation, the
tensor-arena simulator, synthetic dataset generators and model/golden-file I/O —
and record the observed behaviour for each. The suite is a real run, not a
description: every row invokes the function, catches the exception or inspects
the value, and compares it with the stated expectation.

## Background

Most defects in embedded ML pipelines appear at boundaries: a zero-length
window, an empty tensor, a saturated quantisation range, an exact-fit
allocation, a duplicate buffer name, a missing state-dict key. These cases are
cheap to test and expensive to discover on a board.

Boundary value analysis tests the edges of each input class rather than the
middle:

- the smallest and largest representable value,
- one below and one above a limit,
- equal-size and zero-size requests,
- missing, duplicate and out-of-range identifiers.

The suite also checks that invalid input **fails loudly**. Silent acceptance of
a negative allocation or a bad quantisation parameter is worse than an
exception, because the corruption propagates into later arithmetic.

## Method

| Item | Value |
|---|---|
| Categories | quantisation, arena, datasets, model/golden |
| Cases | 34 |
| Arena alignment | 8 bytes |
| Model | `image-tiny-cnn` |
| Seed | 2026 |
| Measurement | desktop software behaviour |

Each case is one of three kinds:

1. **Expected exception** — call the function and check the exception type.
2. **Exact value** — compare the returned value with a literal.
3. **Invariant** — check a bound or a boolean property such as probability rows
   summing to one.

Failure rows are preserved in `results/latest.json` rather than aborting the
run, so a changed error path is visible even if the pass rate stays high.

## How to run

```bash
python -m mica run functional-testing --experiment boundary-tests
```

Runtime is under a second. Outputs `results/latest.json`,
`results/metrics.csv`, `results/golden/boundary-roundtrip.npz` and
`results/figures/boundary-cases-by-category.png`.

## Results

Measured 2026-12-03, run `20261203T112547Z-e9ba8dd7`, desktop, Python 3.14.7.

| Category | Passed | Failed |
|---|---:|---:|
| Quantisation | 11 | 0 |
| Arena | 11 | 0 |
| Datasets | 6 | 0 |
| Model and golden files | 6 | 0 |
| **Total** | **34** | **0** |

### Case detail

| Category | Case | Expected | Observed |
|---|---|---|---|
| quantization | qmin_not_below_qmax | raises ValueError | ValueError |
| quantization | zero_scale_rejected | raises ValueError | ValueError |
| quantization | zero_point_out_of_range | raises ValueError | ValueError |
| quantization | symmetric_needs_zero_point | raises ValueError | ValueError |
| quantization | clip_positive_saturation | 127 | 127 |
| quantization | clip_negative_saturation | -128 | -128 |
| quantization | constant_tensor_scale | 1.0 | 1.0 |
| quantization | all_zero_symmetric_scale | 1.0 | 1.0 |
| quantization | per_channel_axis_out_of_range | raises ValueError | ValueError |
| quantization | roundtrip_within_half_scale | True | True |
| quantization | wide_range_uses_int32 | int32 | int32 |
| arena | capacity_zero | raises ValueError | ValueError |
| arena | alignment_zero | raises ValueError | ValueError |
| arena | unknown_strategy | raises ValueError | ValueError |
| arena | negative_size | raises ValueError | ValueError |
| arena | exact_fit_offset | 0 | 0 |
| arena | over_capacity | raises MemoryError | MemoryError |
| arena | duplicate_name | raises ValueError | ValueError |
| arena | free_unknown | raises KeyError | KeyError |
| arena | alignment_rounds_size | 8 | 8 |
| arena | coalescing_restores_capacity | True | True |
| arena | zero_size_allowed_live_bytes | 0 | 0 |
| datasets | zero_samples_per_class | raises ValueError | ValueError |
| datasets | image_too_small | raises ValueError | ValueError |
| datasets | sensor_window_too_small | raises ValueError | ValueError |
| datasets | split_fraction_zero | raises ValueError | ValueError |
| datasets | split_mismatched_lengths | raises ValueError | ValueError |
| datasets | single_class_labels | [0] | [0] |
| model-golden | state_dict_missing_key | raises ValueError | ValueError |
| model-golden | state_dict_wrong_shape | raises ValueError | ValueError |
| model-golden | probabilities_sum_to_one | True | True |
| model-golden | large_input_finite_probabilities | True | True |
| model-golden | digest_independent_of_insertion_order | True | True |
| model-golden | golden_roundtrip_exact | True | True |

Observations:

- **One real defect was found and fixed.** Before this suite, a negative arena
  request was aligned up to zero and silently accepted. `ArenaAllocator.allocate`
  now rejects `size < 0` with `ValueError`, and the case is part of the
  regression set.
- **Zero-size allocation remains legal** and consumes zero live bytes. That is
  a defensible convention for an empty tensor, but it means callers must not use
  a zero-size request as a substitute for "no buffer".
- **Saturation is exact at both ends.** Values beyond the representable range
  clip to `127` and `-128`, and a wider `qmin`/`qmax` pair selects `int32`
  storage rather than overflowing an `int8` container.
- **The arena rejects duplicate names and unknown frees.** Both are programming
  errors, not recoverable memory conditions; the exception types are distinct
  (`ValueError` versus `KeyError`) so callers can tell them apart.
- **Coalescing returns the arena to one free block** after adjacent frees, which
  is the property that prevents permanent fragmentation in a simple trace.
- **Large model inputs do not produce NaNs in `predict_proba`.** The softmax
  subtracts the row maximum before exponentiation, so a 1e6 input remains
  finite and the probabilities sum to one.
- **All 34 cases pass, but that is a coverage statement, not a proof.** The
  suite checks documented edges only; it does not prove the layers are
  numerically correct for all shapes or that a compiled kernel matches.

## Limitations

- **Desktop Python behaviour.** Exception classes, dtype promotion and NumPy
  edge semantics can differ from a C firmware implementation.
- The suite covers selected edges, not the full input space. Combinations of
  simultaneous boundary conditions are not enumerated.
- No timing, memory-consumption or hardware-fault cases are included. Those
  belong to the latency and hardware domains.
- Passing cases assert current documented behaviour; they do not independently
  derive the correct answer from a specification.
- The model/golden cases use one reference architecture and one input shape.

## References

1. ISO/IEC/IEEE 29119-4, *Software Testing — Test Techniques* (boundary value
   analysis and equivalence partitioning).
2. Jorgensen, *Software Testing: A Craftsman's Approach*, 4th edition.
3. MICA [`src/mica/quantization.py`](../../../src/mica/quantization.py) and
   [`src/mica/memory.py`](../../../src/mica/memory.py) (subjects under test).
4. MICA [`tests/test_domain_16.py`](../../../tests/test_domain_16.py)
   (regression wrapper around these results).
