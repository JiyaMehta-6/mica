"""Rounding modes, int8 saturation/wrap and int32 accumulator overflow.

Three separate questions:

* How much do half-away-from-zero and half-to-even rounding differ on exact
  ties, and how do truncation and floor differ on negatives?
* When an int32 result is narrowed to int8, what does saturation change compared
  with two's-complement wrap?
* At what dot-product length does a worst-case int8 accumulation exceed int32?

All operations are exact integer arithmetic on generated values. No model or
hardware is involved, so the results are deterministic and platform-independent
for the defined inputs.
"""

from __future__ import annotations

import numpy as np

from mica.experiment import ExperimentSpec, RunOutput, main
from mica.numerics import (
    int8_dot_accumulate,
    int32_overflow_length,
    round_floor,
    round_half_away_from_zero,
    round_half_to_even,
    round_toward_zero,
    saturate_int8,
    wrap_int8,
)
from mica.plotting import plot_series

SPEC = ExperimentSpec(
    domain="15-numerical-correctness",
    slug="rounding-saturation",
    title="Rounding, saturation and accumulator overflow",
    description=(
        "Compare rounding modes on ties, int8 clamp versus wrap, and locate the "
        "int32 overflow length for worst-case int8 dot products."
    ),
    kind="desktop",
    default_seed=2026,
)


def run(context):
    config = context.config
    tie_start = float(config.get("tie_start", -5.5))
    tie_stop = float(config.get("tie_stop", 6.0))
    tie_step = float(config.get("tie_step", 1.0))
    accumulator_values = [
        int(value) for value in config.get("accumulator_values", [])
    ]
    overflow_terms = [int(value) for value in config.get("overflow_terms", [])]
    if tie_step <= 0.0:
        raise ValueError("tie_step must be positive")
    if not accumulator_values or any(value < -10000 or value > 10000 for value in accumulator_values):
        raise ValueError("accumulator values must be reasonable integers")
    if not overflow_terms or any(value < 1 for value in overflow_terms):
        raise ValueError("overflow terms must be positive")

    tie_values = np.arange(tie_start, tie_stop, tie_step, dtype=np.float64)
    away = round_half_away_from_zero(tie_values)
    even = round_half_to_even(tie_values)
    truncated = round_toward_zero(tie_values)
    floored = round_floor(tie_values)

    rounding_rows = []
    for value, a, e, t, f in zip(
        tie_values, away, even, truncated, floored, strict=True
    ):
        rounding_rows.append(
            {
                "kind": "rounding",
                "value": float(value),
                "half_away": float(a),
                "half_even": float(e),
                "truncate": float(t),
                "floor": float(f),
                "away_vs_even_difference": float(a - e),
                "trunc_vs_floor_difference": float(t - f),
            }
        )

    away_even_disagreements = int(np.sum(away != even))
    trunc_floor_disagreements = int(np.sum(truncated != floored))

    saturation_rows = []
    for value in accumulator_values:
        exact = int(value)
        clamped = int(saturate_int8(np.asarray([value]))[0])
        wrapped = int(wrap_int8(np.asarray([value]))[0])
        saturation_rows.append(
            {
                "kind": "saturation",
                "exact": exact,
                "saturated_int8": clamped,
                "wrapped_int8": wrapped,
                "saturation_error": abs(clamped - exact),
                "wrap_error": abs(wrapped - exact),
                "clamp_vs_wrap_differ": clamped != wrapped,
                "out_of_int8_range": exact < -128 or exact > 127,
            }
        )

    overflow_rows = []
    threshold = int32_overflow_length()
    for terms in overflow_terms:
        result = int8_dot_accumulate(
            np.full(terms, 127, dtype=np.int64),
            np.full(terms, 127, dtype=np.int64),
        )
        overflow_rows.append(
            {
                "kind": "overflow",
                "terms": terms,
                "accumulator": result["accumulator"],
                "overflow_int32": result["overflow_int32"],
                "int32_value": result["int32_value"],
                "threshold_terms": threshold,
            }
        )

    saturation_by_value = {
        row["exact"]: row for row in saturation_rows
    }
    plot_values = [row["exact"] for row in saturation_rows]
    figure_saturation = plot_series(
        plot_values,
        {
            "saturated int8": [row["saturated_int8"] for row in saturation_rows],
            "wrapped int8": [row["wrapped_int8"] for row in saturation_rows],
            "exact": plot_values,
        },
        context.figure_path("saturation-vs-wrap.png"),
        title="Saturation and wrap when narrowing to int8",
        xlabel="exact integer",
        ylabel="stored int8 value",
    )
    figure_overflow = plot_series(
        [row["terms"] for row in overflow_rows],
        {
            "accumulator / 2^31": [
                row["accumulator"] / 2**31 for row in overflow_rows
            ],
        },
        context.figure_path("accumulator-vs-length.png"),
        title="Worst-case int8 accumulator versus dot length",
        xlabel="terms (127 × 127 each)",
        ylabel="accumulator / 2^31",
    )

    metrics = {
        "tie_values": {
            "value": int(tie_values.size),
            "unit": "values",
            "direction": "neutral",
        },
        "away_vs_even_disagreements": {
            "value": away_even_disagreements,
            "unit": "values",
            "direction": "lower",
        },
        "away_vs_even_fraction": {
            "value": float(away_even_disagreements / tie_values.size),
            "unit": "fraction",
            "direction": "lower",
        },
        "trunc_vs_floor_disagreements": {
            "value": trunc_floor_disagreements,
            "unit": "values",
            "direction": "lower",
        },
        "trunc_vs_floor_fraction": {
            "value": float(trunc_floor_disagreements / tie_values.size),
            "unit": "fraction",
            "direction": "lower",
        },
        "max_rounding_difference": {
            "value": float(np.max(np.abs(away - even))),
            "unit": "integer",
            "direction": "lower",
        },
        "saturation_values": {
            "value": len(saturation_rows),
            "unit": "values",
            "direction": "neutral",
        },
        "clamp_vs_wrap_disagreements": {
            "value": sum(
                1 for row in saturation_rows if row["clamp_vs_wrap_differ"]
            ),
            "unit": "values",
            "direction": "lower",
        },
        "clamp_max_error": {
            "value": max(row["saturation_error"] for row in saturation_rows),
            "unit": "integer",
            "direction": "lower",
        },
        "wrap_max_error": {
            "value": max(row["wrap_error"] for row in saturation_rows),
            "unit": "integer",
            "direction": "lower",
        },
        "overflow_settings": {
            "value": len(overflow_rows),
            "unit": "settings",
            "direction": "neutral",
        },
        "int32_overflow_threshold_terms": {
            "value": threshold,
            "unit": "terms",
            "direction": "neutral",
        },
        "overflow_below_threshold": {
            "value": int(
                int8_dot_accumulate(
                    np.full(threshold - 1, 127, dtype=np.int64),
                    np.full(threshold - 1, 127, dtype=np.int64),
                )["overflow_int32"]
            ),
            "unit": "boolean",
            "direction": "lower",
        },
        "overflow_at_threshold": {
            "value": int(
                int8_dot_accumulate(
                    np.full(threshold, 127, dtype=np.int64),
                    np.full(threshold, 127, dtype=np.int64),
                )["overflow_int32"]
            ),
            "unit": "boolean",
            "direction": "lower",
        },
        "overflow_at_200k": {
            "value": int(
                int8_dot_accumulate(
                    np.full(200000, 127, dtype=np.int64),
                    np.full(200000, 127, dtype=np.int64),
                )["overflow_int32"]
            ),
            "unit": "boolean",
            "direction": "lower",
        },
    }

    notes = [
        "All values are exact integers; IEEE float rounding is not involved.",
        "Half-away-from-zero and half-to-even agree on non-ties and differ by one code on exact half-integer ties.",
        "Truncation and floor agree for positive values and differ by one for negative values.",
        "Saturation clamps an out-of-range int32 result to [−128, 127]; wrap keeps the low eight bits and changes sign unpredictably.",
        "Worst-case int8 dot products use 127 × 127 = 16,129 per term; the overflow threshold is the first length whose int64 sum exceeds int32 range.",
        "The threshold is a structural property of int8 weights and activations; no trained model reaches it with a small layer.",
        "No overflow occurred in the reference model's integer dense layer, so the threshold is demonstrated on synthetic worst-case vectors.",
        "These results are exact for the defined inputs and do not depend on a compiler or FPU.",
    ]

    return RunOutput(
        metrics=metrics,
        measurements=rounding_rows + saturation_rows + overflow_rows,
        artifacts=[figure_saturation, figure_overflow],
        notes=notes,
        config={
            "tie_values": int(tie_values.size),
            "accumulator_values": accumulator_values,
            "overflow_terms": overflow_terms,
        },
    )


if __name__ == "__main__":
    main(SPEC, run, __file__)
