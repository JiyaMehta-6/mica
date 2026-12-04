"""Compare float matmul with Q1.15 and Q1.31 fixed-point implementations.

Q1.15 stores a value in an int16 with a scale of 2^-15. Products need 32 bits
and sums need more; a 32-bit accumulator can wrap on surprisingly small inner
dimensions. This experiment runs the same random matrices through:

- a float64 reference,
- Q1.15 with an int64 accumulator (safe reference),
- Q1.15 with an int32 accumulator (wraps; overflow is counted),
- Q1.31 with an int64 accumulator.

Two input scalings separate two effects. **Normalised** inputs keep the dot
products inside the representable range, so the error shows quantization and
rounding. **Full-scale** inputs drive the accumulators to their limits, so the
error is dominated by saturation and the overflow counters become meaningful.
Reporting only the second would blame quantization for saturation.
"""

from __future__ import annotations

import math

import numpy as np

from mica.experiment import ExperimentSpec, RunOutput, main
from mica.kernels import (
    dequantize_q15,
    dequantize_q31,
    matmul_q15,
    matmul_q31,
    quantize_q15,
    quantize_q31,
)
from mica.plotting import plot_bars, plot_series

SPEC = ExperimentSpec(
    domain="05-kernel-optimization",
    slug="fixed-point-matmul",
    title="Q1.15 and Q1.31 matmul error and overflow",
    description=(
        "Compare fixed-point matrix multiplication with a float reference at "
        "normalised and full-scale inputs; count accumulator overflow and saturation."
    ),
    kind="desktop",
    default_seed=2026,
)


def _int64_overflow_count_q31(left: np.ndarray, right: np.ndarray) -> int:
    """Count dot products whose true sum does not fit in a signed int64."""
    limit = (1 << 63) - 1
    overflows = 0
    for row in range(left.shape[0]):
        for column in range(right.shape[1]):
            total = 0
            for index in range(left.shape[1]):
                total += int(left[row, index]) * int(right[index, column])
            if total > limit or total < -(limit + 1):
                overflows += 1
    return overflows


def run(context):
    config = context.config
    sizes = [int(value) for value in config.get("sizes", [8, 32, 64])]
    rng = context.rng

    rows = []
    for size in sizes:
        scalings = [
            ("normalised", 1.0 / (2.0 * math.sqrt(size))),
            ("full_scale", 1.0),
        ]
        for scaling, scale in scalings:
            left = rng.uniform(-1.0, 1.0, (size, size)) * scale
            right = rng.uniform(-1.0, 1.0, (size, size)) * scale
            reference = left @ right

            left_q15 = quantize_q15(left)
            right_q15 = quantize_q15(right)
            safe = matmul_q15(left_q15, right_q15, accumulator="int64")
            wrapped = matmul_q15(left_q15, right_q15, accumulator="int32")
            safe_values = dequantize_q15(safe["result"]).astype(np.float64)
            wrapped_values = dequantize_q15(wrapped["result"]).astype(np.float64)

            left_q31 = quantize_q31(left)
            right_q31 = quantize_q31(right)
            q31 = matmul_q31(left_q31, right_q31)
            q31_values = dequantize_q31(q31["result"])
            q31_overflow = _int64_overflow_count_q31(left_q31, right_q31)

            rows.append(
                {
                    "size": size,
                    "inner_dimension": size,
                    "scaling": scaling,
                    "input_scale": scale,
                    "reference_max_abs": float(np.max(np.abs(reference))),
                    "q15_int64_max_abs_error": float(
                        np.max(np.abs(safe_values - reference))
                    ),
                    "q15_int64_mean_abs_error": float(
                        np.mean(np.abs(safe_values - reference))
                    ),
                    "q15_int64_saturated": safe["saturated_elements"],
                    "q15_int32_max_abs_error": float(
                        np.max(np.abs(wrapped_values - reference))
                    ),
                    "q15_int32_overflowed_elements": wrapped["overflowed_elements"],
                    "q15_int32_saturated": wrapped["saturated_elements"],
                    "q31_int64_max_abs_error": float(
                        np.max(np.abs(q31_values - reference))
                    ),
                    "q31_int64_mean_abs_error": float(
                        np.mean(np.abs(q31_values - reference))
                    ),
                    "q31_int64_saturated": q31["saturated_elements"],
                    "q31_int64_overflowed_elements": q31_overflow,
                }
            )

    # Extreme case: four maximum Q1.15 values on each side.
    extreme = quantize_q15(np.full((1, 4), 1.0))
    extreme_result = matmul_q15(extreme, extreme.T, accumulator="int32")
    extreme_safe = matmul_q15(extreme, extreme.T, accumulator="int64")

    normalised = [row for row in rows if row["scaling"] == "normalised"]
    full_scale = [row for row in rows if row["scaling"] == "full_scale"]
    size_axis = [row["size"] for row in normalised]

    error_figure = plot_series(
        size_axis,
        {
            "Q1.15 int64": [row["q15_int64_max_abs_error"] for row in normalised],
            "Q1.15 int32": [row["q15_int32_max_abs_error"] for row in normalised],
            "Q1.31 int64": [row["q31_int64_max_abs_error"] for row in normalised],
        },
        context.figure_path("normalised-error.png"),
        title="Normalised inputs: maximum absolute error versus float",
        xlabel="matrix size / inner dimension",
        ylabel="max absolute error",
    )
    overflow_figure = plot_bars(
        [str(row["size"]) for row in full_scale],
        [row["q15_int32_overflowed_elements"] for row in full_scale],
        context.figure_path("full-scale-overflow.png"),
        title="Full-scale inputs: Q1.15 elements affected by int32 wrap",
        ylabel="wrapped output elements",
    )

    metrics = {
        "sizes": {"value": len(sizes), "unit": "sizes", "direction": "neutral"},
        "normalised_q15_max_error": {
            "value": max(row["q15_int64_max_abs_error"] for row in normalised),
            "unit": "absolute",
            "direction": "lower",
        },
        "normalised_q31_max_error": {
            "value": max(row["q31_int64_max_abs_error"] for row in normalised),
            "unit": "absolute",
            "direction": "lower",
        },
        "normalised_q15_saturated": {
            "value": sum(row["q15_int64_saturated"] for row in normalised),
            "unit": "elements",
            "direction": "lower",
        },
        "full_scale_q15_int32_overflow": {
            "value": sum(
                row["q15_int32_overflowed_elements"] for row in full_scale
            ),
            "unit": "elements",
            "direction": "lower",
        },
        "full_scale_q31_int64_overflow": {
            "value": sum(
                row["q31_int64_overflowed_elements"] for row in full_scale
            ),
            "unit": "elements",
            "direction": "lower",
        },
        "extreme_q15_int32_overflow": {
            "value": extreme_result["overflowed_elements"],
            "unit": "elements",
            "direction": "lower",
        },
        "extreme_q15_int32_value": {
            "value": int(extreme_result["result"][0, 0]),
            "unit": "Q1.15 code",
            "direction": "neutral",
        },
        "extreme_q15_int64_value": {
            "value": int(extreme_safe["result"][0, 0]),
            "unit": "Q1.15 code",
            "direction": "neutral",
        },
    }
    for row in normalised:
        prefix = f"size_{row['size']}_normalised"
        metrics[f"{prefix}_q15_max_error"] = {
            "value": row["q15_int64_max_abs_error"],
            "unit": "absolute",
            "direction": "lower",
        }
        metrics[f"{prefix}_q31_max_error"] = {
            "value": row["q31_int64_max_abs_error"],
            "unit": "absolute",
            "direction": "lower",
        }
    for row in full_scale:
        prefix = f"size_{row['size']}_full_scale"
        metrics[f"{prefix}_q15_int32_overflow"] = {
            "value": row["q15_int32_overflowed_elements"],
            "unit": "elements",
            "direction": "lower",
        }
        metrics[f"{prefix}_q31_int64_overflow"] = {
            "value": row["q31_int64_overflowed_elements"],
            "unit": "elements",
            "direction": "lower",
        }

    notes = [
        "Q1.15 uses a 2^-15 scale, symmetric quantization and saturation to [-32768, 32767].",
        "The int64 path is the numerical reference; the int32 path reproduces a 32-bit accumulator that wraps.",
        "Overflow is counted by comparing each int32 dot product with the exact int64 sum, not inferred from the final error.",
        "Normalised inputs are scaled by 1/(2*sqrt(size)) so dot products stay near unit magnitude; full-scale inputs are uniform in [-1, 1].",
        "Full-scale error is dominated by output saturation, so it is not a measure of quantization precision.",
        "Q1.31 products need int64. Even int64 can overflow when many near-full-scale int32 products are summed.",
        "Rounding uses add-half-then-arithmetic-shift; another convention would change the last code, not the overflow behaviour.",
        "This is a host NumPy implementation. It models the arithmetic rules; it does not measure a DSP instruction or CMSIS-NN kernel.",
    ]

    return RunOutput(
        metrics=metrics,
        measurements=rows,
        artifacts=[error_figure, overflow_figure],
        notes=notes,
        config={
            "sizes": sizes,
            "scalings": ["normalised", "full_scale"],
            "extreme_input": "four +1.0 values per side, Q1.15",
        },
    )


if __name__ == "__main__":
    main(SPEC, run, __file__)
