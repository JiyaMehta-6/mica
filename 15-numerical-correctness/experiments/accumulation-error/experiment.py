"""Error growth of naive, pairwise and compensated float32 summation.

Each dot product is computed three ways and compared with a float64 reference
on the same inputs. Error is normalised by the sum of absolute products, so a
value near zero does not inflate the ratio.

Two input distributions are used:

* **mixed** — standard normal, so products have mixed signs and the sum
  partially cancels;
* **positive** — absolute normal, so products are all positive and the
  accumulation error grows without cancellation.

Lengths span 16 to 65,536 terms and five independent trials are averaged. This
is a desktop numerical experiment; it says nothing about a particular
microcontroller's floating-point unit.
"""

from __future__ import annotations

import numpy as np

from mica.experiment import ExperimentSpec, RunOutput, main
from mica.numerics import dot_kahan, dot_naive, dot_pairwise, dot_reference
from mica.plotting import plot_series

SPEC = ExperimentSpec(
    domain="15-numerical-correctness",
    slug="accumulation-error",
    title="Accumulation error versus summation order",
    description=(
        "Compare naive, pairwise and compensated float32 dot products with a "
        "float64 reference for mixed-sign and all-positive inputs."
    ),
    kind="desktop",
    default_seed=2026,
)

METHODS = {
    "naive": dot_naive,
    "pairwise": dot_pairwise,
    "kahan": dot_kahan,
}


def run(context):
    config = context.config
    lengths = [int(value) for value in config.get("lengths", [1024])]
    trials = int(config.get("trials", 5))
    distributions = [str(value) for value in config.get("distributions", ["mixed"])]
    if not lengths or any(length < 2 for length in lengths):
        raise ValueError("lengths must contain values >= 2")
    if trials < 1:
        raise ValueError("trials must be >= 1")
    if not distributions or any(value not in ("mixed", "positive") for value in distributions):
        raise ValueError("distributions must be 'mixed' or 'positive'")

    rows = []
    for distribution in distributions:
        for length in lengths:
            errors = {name: [] for name in METHODS}
            absolute = {name: [] for name in METHODS}
            for trial in range(trials):
                rng = np.random.default_rng(context.seed + length + trial)
                a = rng.standard_normal(length)
                b = rng.standard_normal(length)
                if distribution == "positive":
                    a = np.abs(a)
                    b = np.abs(b)
                a = a.astype(np.float32)
                b = b.astype(np.float32)
                reference = dot_reference(a, b)
                scale = float(
                    np.sum(np.abs(a.astype(np.float64) * b.astype(np.float64)))
                )
                if scale == 0.0:
                    scale = 1.0
                for name, method in METHODS.items():
                    value = method(a, b)
                    error = abs(value - reference)
                    errors[name].append(error / scale)
                    absolute[name].append(error)
            for name in METHODS:
                values = np.asarray(errors[name], dtype=np.float64)
                absolutes = np.asarray(absolute[name], dtype=np.float64)
                rows.append(
                    {
                        "kind": "length",
                        "distribution": distribution,
                        "length": length,
                        "method": name,
                        "trials": trials,
                        "mean_relative_error": float(np.mean(values)),
                        "max_relative_error": float(np.max(values)),
                        "mean_absolute_error": float(np.mean(absolutes)),
                        "max_absolute_error": float(np.max(absolutes)),
                    }
                )

    by_key = {
        (row["distribution"], row["length"], row["method"]): row for row in rows
    }
    largest = lengths[-1]

    def curve(distribution: str, method: str) -> np.ndarray:
        return np.asarray(
            [
                by_key[(distribution, length, method)]["mean_relative_error"]
                for length in lengths
            ],
            dtype=np.float64,
        )

    def error(distribution: str, method: str) -> float:
        return by_key[(distribution, largest, method)]["mean_relative_error"]

    log_lengths = np.log2(np.asarray(lengths, dtype=np.float64))
    slopes = {}
    for distribution in distributions:
        for method in METHODS:
            values = curve(distribution, method)
            slopes[(distribution, method)] = float(
                np.polyfit(log_lengths, np.log2(values + 1e-30), 1)[0]
            )

    figures = []
    for distribution in distributions:
        figures.append(
            plot_series(
                log_lengths,
                {
                    "naive": curve(distribution, "naive"),
                    "pairwise": curve(distribution, "pairwise"),
                    "kahan": curve(distribution, "kahan"),
                },
                context.figure_path(f"error-vs-length-{distribution}.png"),
                title=f"Mean relative error versus length ({distribution} inputs)",
                xlabel="log2(length)",
                ylabel="mean relative error",
            )
        )

    metrics = {
        "lengths": {"value": len(lengths), "unit": "settings", "direction": "neutral"},
        "trials": {"value": trials, "unit": "trials", "direction": "neutral"},
        "largest_length": {
            "value": largest,
            "unit": "terms",
            "direction": "neutral",
        },
    }
    for distribution in distributions:
        naive = error(distribution, "naive")
        pairwise = error(distribution, "pairwise")
        kahan = error(distribution, "kahan")
        metrics[f"{distribution}_naive_error"] = {
            "value": naive,
            "unit": "fraction",
            "direction": "lower",
        }
        metrics[f"{distribution}_pairwise_error"] = {
            "value": pairwise,
            "unit": "fraction",
            "direction": "lower",
        }
        metrics[f"{distribution}_kahan_error"] = {
            "value": kahan,
            "unit": "fraction",
            "direction": "lower",
        }
        metrics[f"{distribution}_pairwise_improvement"] = {
            "value": float(naive / pairwise),
            "unit": "factor",
            "direction": "higher",
        }
        metrics[f"{distribution}_kahan_improvement"] = {
            "value": float(naive / kahan),
            "unit": "factor",
            "direction": "higher",
        }
        metrics[f"{distribution}_naive_log2_slope"] = {
            "value": slopes[(distribution, "naive")],
            "unit": "log2(error)/log2(length)",
            "direction": "lower",
        }

    notes = [
        "Each method rounds to float32 at every addition; only the summation order and compensation differ.",
        "The reference is a float64 dot product of the same float32 inputs, so data-generation error is excluded.",
        "Relative error is |computed − reference| / sum(|a_i · b_i|); a near-zero true sum therefore does not inflate the ratio.",
        "Mixed inputs are standard normal, so products have mixed signs and the sum partially cancels.",
        "Positive inputs are absolute normal, so products are all positive and there is no cancellation; this is the worst case for sequential summation.",
        "Five trials per length are averaged; the seed is derived from the base seed, length and trial index.",
        "Fitting a slope to log2(error) versus log2(length) is descriptive, not a proof of asymptotic behaviour.",
        "A desktop CPU was used. The same summation orders are relevant to embedded kernels, but the absolute errors depend on the hardware and compiler.",
        "Compensated summation costs extra arithmetic per term; the error reduction is reported without a timing claim.",
    ]

    return RunOutput(
        metrics=metrics,
        measurements=rows,
        artifacts=figures,
        notes=notes,
        config={
            "lengths": lengths,
            "trials": trials,
            "distributions": distributions,
        },
    )


if __name__ == "__main__":
    main(SPEC, run, __file__)
