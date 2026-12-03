"""Fuzz the reference CNN with numeric, extreme and malformed inputs.

Categories are executed as real forwards. The oracle distinguishes three
expectations:

* finite inputs must produce finite logits of the right shape;
* non-finite inputs may propagate NaNs or infinities, but must not raise from
  the arithmetic path;
* malformed shapes must be rejected with a validation error rather than
  silently accepted.

Failures are reported per category with a Wilson interval. Warnings from NumPy
on NaN arithmetic are suppressed because the non-finite categories intentionally
exercise those paths.
"""

from __future__ import annotations

import warnings

import numpy as np

from mica.experiment import ExperimentSpec, RunOutput, main
from mica.metrics import wilson_interval
from mica.plotting import plot_grouped_bars
from mica.reference_models import load_reference_model

SPEC = ExperimentSpec(
    domain="18-stress-fuzz-endurance",
    slug="input-fuzzing",
    title="Input fuzzing of the reference CNN",
    description=(
        "Run finite, extreme, non-finite and malformed inputs through the "
        "reference model; report crashes, non-finite outputs and rejection "
        "rates with Wilson intervals."
    ),
    kind="desktop",
    default_seed=2026,
)

CATEGORIES = {
    "uniform_unit": ("finite", lambda rng, batch: rng.random((batch, 1, 8, 8), dtype=np.float32)),
    "normal": (
        "finite",
        lambda rng, batch: rng.normal(0.0, 1.0, (batch, 1, 8, 8)).astype(np.float32),
    ),
    "large_magnitude": (
        "finite",
        lambda rng, batch: rng.normal(0.0, 1e4, (batch, 1, 8, 8)).astype(np.float32),
    ),
    "extreme_magnitude": (
        "finite",
        lambda rng, batch: rng.normal(0.0, 1e30, (batch, 1, 8, 8)).astype(np.float32),
    ),
    "zeros": ("finite", lambda rng, batch: np.zeros((batch, 1, 8, 8), dtype=np.float32)),
    "ones": ("finite", lambda rng, batch: np.ones((batch, 1, 8, 8), dtype=np.float32)),
    "denormal": (
        "finite",
        lambda rng, batch: np.full((batch, 1, 8, 8), 1e-40, dtype=np.float32),
    ),
    "near_float32_max": (
        "finite",
        lambda rng, batch: (
            rng.choice([-1.0, 1.0], size=(batch, 1, 8, 8)) * 3e38
        ).astype(np.float32),
    ),
    "float16_dtype": (
        "finite",
        lambda rng, batch: rng.random((batch, 1, 8, 8)).astype(np.float16),
    ),
    "bool_dtype": (
        "finite",
        lambda rng, batch: np.ones((batch, 1, 8, 8), dtype=bool),
    ),
    "empty_batch": (
        "finite",
        lambda rng, batch: np.zeros((0, 1, 8, 8), dtype=np.float32),
    ),
    "int_dtype": ("finite", lambda rng, batch: np.ones((batch, 1, 8, 8), dtype=np.int64)),
    "nan": ("nonfinite", lambda rng, batch: np.full((batch, 1, 8, 8), np.nan, dtype=np.float32)),
    "positive_inf": (
        "nonfinite",
        lambda rng, batch: np.full((batch, 1, 8, 8), np.inf, dtype=np.float32),
    ),
    "wrong_rank": ("malformed", lambda rng, batch: np.zeros((batch, 8, 8), dtype=np.float32)),
    "wrong_channels": (
        "malformed",
        lambda rng, batch: np.zeros((batch, 3, 8, 8), dtype=np.float32),
    ),
}


def run(context):
    config = context.config
    model, metadata = load_reference_model(str(config.get("model", "image-tiny-cnn")))
    cases_per_category = int(config.get("cases_per_category", 250))
    batch_sizes = [int(value) for value in config.get("batch_sizes", [1])]
    rng = np.random.default_rng(context.seed)

    rows: list[dict] = []
    for name, (kind, generator) in CATEGORIES.items():
        accepted = 0
        rejected = 0
        failures = 0
        nonfinite_outputs = 0
        examples: list[str] = []

        for _ in range(cases_per_category):
            batch = int(rng.choice(batch_sizes))
            sample = generator(rng, batch)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                try:
                    logits = model.forward(sample, cache=False)
                except Exception as error:  # noqa: BLE001 - classify every failure
                    if kind == "malformed":
                        if isinstance(error, (ValueError, TypeError)):
                            rejected += 1
                        else:
                            failures += 1
                            if len(examples) < 3:
                                examples.append(f"{type(error).__name__}: {error}")
                    else:
                        failures += 1
                        if len(examples) < 3:
                            examples.append(f"{type(error).__name__}: {error}")
                    continue

            if kind == "malformed":
                failures += 1
                if len(examples) < 3:
                    examples.append(
                        f"silently accepted shape {tuple(sample.shape)} -> {tuple(logits.shape)}"
                    )
                continue

            accepted += 1
            finite = bool(np.all(np.isfinite(logits)))
            if not finite:
                nonfinite_outputs += 1
            if kind == "finite":
                if not finite:
                    failures += 1
                    if len(examples) < 3:
                        examples.append(f"non-finite logits for shape {tuple(sample.shape)}")
                elif logits.shape != (sample.shape[0], 3):
                    failures += 1
                    if len(examples) < 3:
                        examples.append(f"unexpected output shape {tuple(logits.shape)}")
            elif kind == "nonfinite" and not finite:
                # NaN/inf propagation is expected for a non-finite input.
                pass

        executed = cases_per_category
        failure_rate = failures / executed
        interval = wilson_interval(failures, executed)
        rows.append(
            {
                "category": name,
                "kind": kind,
                "cases": executed,
                "accepted": accepted,
                "rejected_validation": rejected,
                "failures": failures,
                "nonfinite_outputs": nonfinite_outputs,
                "failure_rate": failure_rate,
                "failure_rate_ci_lower": interval["lower"],
                "failure_rate_ci_upper": interval["upper"],
                "examples": " | ".join(examples),
            }
        )

    finite_rows = [row for row in rows if row["kind"] == "finite"]
    nonfinite_rows = [row for row in rows if row["kind"] == "nonfinite"]
    malformed_rows = [row for row in rows if row["kind"] == "malformed"]
    finite_cases = sum(row["cases"] for row in finite_rows)
    finite_failures = sum(row["failures"] for row in finite_rows)
    nonfinite_cases = sum(row["cases"] for row in nonfinite_rows)
    nonfinite_failures = sum(row["failures"] for row in nonfinite_rows)
    malformed_cases = sum(row["cases"] for row in malformed_rows)
    malformed_accepts = sum(row["failures"] for row in malformed_rows)
    total_failures = finite_failures + nonfinite_failures + malformed_accepts
    total_cases = finite_cases + nonfinite_cases + malformed_cases
    interval = wilson_interval(total_failures, total_cases)

    categories = [row["category"] for row in rows]
    figure = plot_grouped_bars(
        categories,
        {
            "passed": [row["accepted"] + row["rejected_validation"] for row in rows],
            "failed": [row["failures"] for row in rows],
        },
        context.figure_path("fuzz-results-by-category.png"),
        title="Fuzz outcomes by input category",
        ylabel="cases",
    )

    metrics = {
        "total_cases": {"value": total_cases, "unit": "cases", "direction": "neutral"},
        "total_failures": {"value": total_failures, "unit": "cases", "direction": "lower"},
        "failure_rate": {
            "value": total_failures / max(1, total_cases),
            "unit": "ratio",
            "direction": "lower",
        },
        "failure_rate_ci_lower": {
            "value": interval["lower"],
            "unit": "ratio",
            "direction": "lower",
        },
        "failure_rate_ci_upper": {
            "value": interval["upper"],
            "unit": "ratio",
            "direction": "lower",
        },
        "finite_cases": {"value": finite_cases, "unit": "cases", "direction": "neutral"},
        "finite_failures": {
            "value": finite_failures,
            "unit": "cases",
            "direction": "lower",
        },
        "nonfinite_cases": {
            "value": nonfinite_cases,
            "unit": "cases",
            "direction": "neutral",
        },
        "nonfinite_exceptions": {
            "value": nonfinite_failures,
            "unit": "cases",
            "direction": "lower",
        },
        "malformed_cases": {
            "value": malformed_cases,
            "unit": "cases",
            "direction": "neutral",
        },
        "malformed_silently_accepted": {
            "value": malformed_accepts,
            "unit": "cases",
            "direction": "lower",
        },
    }
    for row in rows:
        key = row["category"].replace("-", "_")
        metrics[f"{key}_failure_rate"] = {
            "value": row["failure_rate"],
            "unit": "ratio",
            "direction": "lower",
        }

    notes = [
        "Desktop software fuzzing of the NumPy reference path; it says nothing about a compiled kernel or MCU exception behaviour.",
        "Finite inputs are expected to produce finite logits of shape (batch, 3); violations count as failures.",
        "NaN and infinity inputs are expected to propagate non-finite values; only an exception from the arithmetic path counts as a failure for those categories.",
        "Malformed shapes are expected to raise ValueError or TypeError; silent acceptance counts as a failure.",
        "Random inputs are seeded and regenerated on every run; the committed result records the seed and the case count.",
        "The Wilson interval describes uncertainty from the finite number of fuzz cases, not uncertainty about the model's correctness.",
        f"Reference model SHA-256: {metadata['sha256'][:16]}...",
    ]

    return RunOutput(
        metrics=metrics,
        measurements=rows,
        artifacts=[figure],
        notes=notes,
        config={
            "cases_per_category": cases_per_category,
            "categories": list(CATEGORIES),
            "batch_sizes": batch_sizes,
            "reference_model_sha256": metadata["sha256"],
        },
    )


if __name__ == "__main__":
    main(SPEC, run, __file__)
