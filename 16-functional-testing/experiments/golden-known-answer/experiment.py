"""Build and verify a golden known-answer test for the reference CNN.

The experiment generates a deterministic synthetic test set, records the model
outputs in a golden ``.npz`` file with provenance metadata, then reloads the
file and recomputes every output. It also perturbs a single weight by increasing
amounts to measure how small a drift the tolerance check can detect and to show
that the digest catches any change at all.

This is a desktop software test of the NumPy reference path. It is not a
firmware test and it does not prove numerical equivalence of a compiled kernel.
"""

from __future__ import annotations

import numpy as np

from mica.datasets import make_synthetic_images
from mica.experiment import ExperimentSpec, RunOutput, main
from mica.plotting import plot_bars
from mica.reference_models import REFERENCE_MODEL_DIR, load_reference_model
from mica.testing import assert_allclose, load_golden, save_golden, sha256_arrays, sha256_file

SPEC = ExperimentSpec(
    domain="16-functional-testing",
    slug="golden-known-answer",
    title="Golden known-answer test for the reference CNN",
    description=(
        "Record deterministic inputs and outputs for the reference model, "
        "reload and recompute them, and measure drift-detection sensitivity."
    ),
    kind="desktop",
    default_seed=2026,
)


def perturb_first_parameter(model, delta: float):
    """Return a copy of ``model`` with one weight moved by ``delta``."""
    candidate = model.copy()
    state = {name: value.copy() for name, value in candidate.state_dict().items()}
    first = next(name for name in state if name.endswith(".weight"))
    index = tuple(0 for _ in state[first].shape)
    state[first][index] += np.float32(delta)
    candidate.load_state_dict(state)
    return candidate


def run(context):
    config = context.config
    seed = context.seed
    samples_per_class = int(config.get("samples_per_class", 8))
    tolerance = float(config.get("tolerance", 1e-6))
    deltas = [float(value) for value in config.get("perturbation_deltas", [0.0, 1e-3])]

    model, metadata = load_reference_model("image-tiny-cnn")
    images, labels = make_synthetic_images(n_per_class=samples_per_class, seed=seed)
    inputs = images.reshape(-1, 1, 8, 8).astype(np.float32)
    logits = model.forward(inputs, cache=False)
    predictions = np.argmax(logits, axis=1)
    model_sha256 = sha256_file(REFERENCE_MODEL_DIR / metadata["file"])

    golden_path = context.artifact_path("golden-image-tiny-cnn.npz", subdir="golden")
    save_golden(
        golden_path,
        {
            "inputs": inputs,
            "logits": logits,
            "predictions": predictions.astype(np.int64),
            "labels": labels,
        },
        model="image-tiny-cnn",
        model_sha256=model_sha256,
        dataset="synthetic-images-8x8",
        generator="mica.datasets.make_synthetic_images",
        samples_per_class=samples_per_class,
        seed=seed,
        tolerance=tolerance,
    )

    stored, golden_metadata = load_golden(golden_path)
    recomputed = model.forward(stored["inputs"], cache=False)
    difference = np.abs(recomputed - stored["logits"])
    max_abs_diff = float(np.max(difference))
    exact_logits = bool(np.array_equal(recomputed, stored["logits"]))
    prediction_agreement = float(
        np.mean(np.argmax(recomputed, axis=1) == stored["predictions"])
    )
    digest_expected = sha256_arrays(
        {
            "inputs": stored["inputs"],
            "logits": stored["logits"],
            "predictions": stored["predictions"],
            "labels": stored["labels"],
        }
    )
    digest_actual = sha256_arrays(
        {
            "inputs": stored["inputs"],
            "logits": recomputed,
            "predictions": np.argmax(recomputed, axis=1).astype(np.int64),
            "labels": stored["labels"],
        }
    )
    digest_match = digest_expected == digest_actual

    try:
        assert_allclose(recomputed, stored["logits"], rtol=0.0, atol=tolerance)
        tolerance_pass = True
    except AssertionError:
        tolerance_pass = False

    # Tamper with an in-memory copy of the golden outputs. A golden test must
    # fail when the stored answer is corrupted, not silently trust it.
    tampered = stored["logits"].copy()
    tampered[0, 0] += 1e-3
    tampered_digest = sha256_arrays(
        {
            "inputs": stored["inputs"],
            "logits": tampered,
            "predictions": stored["predictions"],
            "labels": stored["labels"],
        }
    )
    tamper_detected = tampered_digest != digest_expected

    drift_rows: list[dict] = []
    for delta in deltas:
        candidate = perturb_first_parameter(model, delta)
        candidate_logits = candidate.forward(stored["inputs"], cache=False)
        candidate_predictions = np.argmax(candidate_logits, axis=1)
        max_diff = float(np.max(np.abs(candidate_logits - stored["logits"])))
        changed = int(np.sum(candidate_predictions != stored["predictions"]))
        candidate_digest = sha256_arrays(
            {
                "inputs": stored["inputs"],
                "logits": candidate_logits,
                "predictions": candidate_predictions.astype(np.int64),
                "labels": stored["labels"],
            }
        )
        drift_rows.append(
            {
                "delta": delta,
                "max_abs_logit_diff": max_diff,
                "changed_predictions": changed,
                "tolerance_pass": bool(max_diff <= tolerance),
                "digest_pass": candidate_digest == digest_expected,
            }
        )

    detected_by_tolerance = [
        row["delta"] for row in drift_rows if not row["tolerance_pass"]
    ]
    smallest_tolerance_delta = min(detected_by_tolerance) if detected_by_tolerance else None

    figure = plot_bars(
        [f"{row['delta']:.0e}" for row in drift_rows],
        [max(1e-12, row["max_abs_logit_diff"]) for row in drift_rows],
        context.figure_path("drift-sensitivity.png"),
        title="Max logit change from a one-weight perturbation",
        ylabel="max |delta logit| (log scale not shown)",
    )

    metrics = {
        "golden_samples": {
            "value": int(len(inputs)),
            "unit": "samples",
            "direction": "neutral",
        },
        "classes": {
            "value": int(len(np.unique(labels))),
            "unit": "classes",
            "direction": "neutral",
        },
        "exact_logit_matches": {
            "value": int(exact_logits),
            "unit": "boolean",
            "direction": "higher",
        },
        "max_recompute_abs_diff": {
            "value": max_abs_diff,
            "unit": "logit units",
            "direction": "lower",
        },
        "prediction_agreement": {
            "value": prediction_agreement,
            "unit": "ratio",
            "direction": "higher",
        },
        "digest_match": {
            "value": int(digest_match),
            "unit": "boolean",
            "direction": "higher",
        },
        "tolerance_pass": {
            "value": int(tolerance_pass),
            "unit": "boolean",
            "direction": "higher",
        },
        "tamper_detected": {
            "value": int(tamper_detected),
            "unit": "boolean",
            "direction": "higher",
        },
        "smallest_detected_weight_delta": {
            "value": smallest_tolerance_delta,
            "unit": "weight units",
            "direction": "lower",
        },
    }

    notes = [
        "Desktop software test of the NumPy reference path; not a firmware test and not evidence that a compiled kernel matches bit-for-bit.",
        "The golden file stores inputs, float32 logits, predictions, labels, the model SHA-256, the dataset generator and the seed.",
        "The digest is an exact byte-level check and detects any change; the tolerance check is the numerical acceptance criterion.",
        "Perturbations modify one weight of a copied model; the reported delta is the change applied to that single float32 value before the forward pass.",
        "Recomputation in the same process is expected to be bit-identical; a different BLAS or kernel order need not be, which is why a documented tolerance exists.",
        f"Reference model SHA-256: {model_sha256[:16]}...",
    ]

    return RunOutput(
        metrics=metrics,
        measurements=drift_rows,
        artifacts=[str(golden_path), figure],
        notes=notes,
        config={
            "samples_per_class": samples_per_class,
            "tolerance": tolerance,
            "perturbation_deltas": deltas,
            "golden_file": "results/golden/golden-image-tiny-cnn.npz",
            "model_sha256": model_sha256,
            "golden_metadata": golden_metadata,
        },
    )


if __name__ == "__main__":
    main(SPEC, run, __file__)
