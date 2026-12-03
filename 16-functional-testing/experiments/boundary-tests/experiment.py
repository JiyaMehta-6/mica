"""Execute boundary cases for quantisation, arenas, datasets and model I/O.

Each case is a real call with an expected outcome: an exception type, an exact
value, a bound or an invariant. The experiment records the observed behaviour
per case so a regression that changes an error path is visible. Passing these
cases is not a proof of correctness; it shows that documented edges behave as
specified.
"""

from __future__ import annotations

import numpy as np

from mica.datasets import make_sensor_windows, make_synthetic_images, train_test_split_arrays
from mica.experiment import ExperimentSpec, RunOutput, main
from mica.memory import ArenaAllocator
from mica.plotting import plot_bars
from mica.quantization import QuantParams, asymmetric_params, symmetric_params
from mica.reference_models import load_reference_model
from mica.testing import load_golden, save_golden, sha256_arrays

SPEC = ExperimentSpec(
    domain="16-functional-testing",
    slug="boundary-tests",
    title="Boundary cases for quantisation, arenas, datasets and model I/O",
    description=(
        "Run documented edge cases and record the observed exception or value "
        "for each, by category."
    ),
    kind="desktop",
    default_seed=2026,
)


def run(context):
    config = context.config
    alignment = int(config.get("alignment", 8))
    rows: list[dict] = []

    def record(category: str, name: str, expected: str, observed: str, passed: bool):
        rows.append(
            {
                "category": category,
                "case": name,
                "expected": expected,
                "observed": observed,
                "passed": bool(passed),
            }
        )

    def expect_raises(category: str, name: str, exception: type[BaseException], fn):
        try:
            fn()
        except exception as error:
            record(category, name, f"raises {exception.__name__}", type(error).__name__, True)
        except Exception as error:  # noqa: BLE001 - record the wrong exception
            record(category, name, f"raises {exception.__name__}", type(error).__name__, False)
        else:
            record(category, name, f"raises {exception.__name__}", "no exception", False)

    def expect(category: str, name: str, expected, fn, *, comparator=None):
        try:
            observed = fn()
        except Exception as error:  # noqa: BLE001 - record the failure
            record(category, name, str(expected), f"raised {type(error).__name__}", False)
            return
        passed = comparator(observed, expected) if comparator else observed == expected
        record(category, name, str(expected), str(observed), bool(passed))

    def approx(left, right):
        return bool(np.isclose(left, right, rtol=0.0, atol=1e-12))

    # --- Quantisation -----------------------------------------------------
    expect_raises(
        "quantization",
        "qmin_not_below_qmax",
        ValueError,
        lambda: QuantParams(scale=1.0, zero_point=0, qmin=1, qmax=0),
    )
    expect_raises(
        "quantization",
        "zero_scale_rejected",
        ValueError,
        lambda: QuantParams(scale=0.0, zero_point=0),
    )
    expect_raises(
        "quantization",
        "zero_point_out_of_range",
        ValueError,
        lambda: QuantParams(scale=1.0, zero_point=200),
    )
    expect_raises(
        "quantization",
        "symmetric_needs_zero_point",
        ValueError,
        lambda: QuantParams(scale=1.0, zero_point=1, symmetric=True),
    )
    expect(
        "quantization",
        "clip_positive_saturation",
        127,
        lambda: int(QuantParams(scale=1.0, zero_point=0).quantize(np.array([1000.0]))[0]),
    )
    expect(
        "quantization",
        "clip_negative_saturation",
        -128,
        lambda: int(QuantParams(scale=1.0, zero_point=0).quantize(np.array([-1000.0]))[0]),
    )
    expect(
        "quantization",
        "constant_tensor_scale",
        1.0,
        lambda: float(asymmetric_params(np.full(8, 3.0)).scale),
        comparator=approx,
    )
    expect(
        "quantization",
        "all_zero_symmetric_scale",
        1.0,
        lambda: float(symmetric_params(np.zeros(4)).scale),
        comparator=approx,
    )
    expect_raises(
        "quantization",
        "per_channel_axis_out_of_range",
        ValueError,
        lambda: symmetric_params(np.zeros((2, 3)), axis=5),
    )

    rng = np.random.default_rng(context.seed)
    sample = rng.normal(size=64)
    params = symmetric_params(sample)
    rebuilt = params.dequantize(params.quantize(sample))
    expect(
        "quantization",
        "roundtrip_within_half_scale",
        True,
        lambda: bool(np.max(np.abs(rebuilt - sample)) <= float(params.scale) / 2.0 + 1e-12),
    )
    expect(
        "quantization",
        "wide_range_uses_int32",
        "int32",
        lambda: str(
            QuantParams(
                scale=1.0, zero_point=0, qmin=-32768, qmax=32767
            ).quantize(np.array([10.0])).dtype
        ),
    )

    # --- Arena ------------------------------------------------------------
    expect_raises("arena", "capacity_zero", ValueError, lambda: ArenaAllocator(capacity=0))
    expect_raises("arena", "alignment_zero", ValueError, lambda: ArenaAllocator(alignment=0))
    expect_raises(
        "arena", "unknown_strategy", ValueError, lambda: ArenaAllocator(strategy="random")
    )
    expect_raises(
        "arena",
        "negative_size",
        ValueError,
        lambda: ArenaAllocator().allocate("bad", -8),
    )
    expect(
        "arena",
        "exact_fit_offset",
        0,
        lambda: ArenaAllocator(capacity=64, alignment=8).allocate("a", 64).offset,
    )
    expect_raises(
        "arena",
        "over_capacity",
        MemoryError,
        lambda: ArenaAllocator(capacity=64, alignment=8).allocate("a", 65),
    )
    expect_raises(
        "arena",
        "duplicate_name",
        ValueError,
        lambda: _duplicate_allocation(alignment),
    )
    expect_raises(
        "arena",
        "free_unknown",
        KeyError,
        lambda: ArenaAllocator().free("missing"),
    )
    expect(
        "arena",
        "alignment_rounds_size",
        8,
        lambda: ArenaAllocator(alignment=8).allocate("a", 5).size,
    )
    expect(
        "arena",
        "coalescing_restores_capacity",
        True,
        lambda: _coalescing_restores_capacity(alignment),
    )
    expect(
        "arena",
        "zero_size_allowed_live_bytes",
        0,
        lambda: _zero_size_live_bytes(),
    )

    # --- Datasets ---------------------------------------------------------
    expect_raises(
        "datasets",
        "zero_samples_per_class",
        ValueError,
        lambda: make_synthetic_images(n_per_class=0),
    )
    expect_raises(
        "datasets",
        "image_too_small",
        ValueError,
        lambda: make_synthetic_images(n_per_class=1, image_shape=(1, 1)),
    )
    expect_raises(
        "datasets",
        "sensor_window_too_small",
        ValueError,
        lambda: make_sensor_windows(n_normal=1, n_anomaly=1, window_size=7),
    )
    expect_raises(
        "datasets",
        "split_fraction_zero",
        ValueError,
        lambda: train_test_split_arrays(np.zeros((4, 2)), test_fraction=0.0),
    )
    expect_raises(
        "datasets",
        "split_mismatched_lengths",
        ValueError,
        lambda: train_test_split_arrays([np.zeros((4, 2)), np.zeros((3, 2))]),
    )
    expect(
        "datasets",
        "single_class_labels",
        [0],
        lambda: sorted(
            np.unique(make_synthetic_images(n_per_class=1, n_classes=1)[1]).tolist()
        ),
    )

    # --- Model and golden files ------------------------------------------
    model, _ = load_reference_model("image-tiny-cnn")
    state = {name: value.copy() for name, value in model.state_dict().items()}
    first = next(iter(state))
    missing_state = {name: value for name, value in state.items() if name != first}
    expect_raises(
        "model-golden",
        "state_dict_missing_key",
        ValueError,
        lambda: model.copy().load_state_dict(missing_state),
    )
    wrong_shape = {name: value.copy() for name, value in state.items()}
    wrong_shape[first] = np.zeros((1,), dtype=np.float32)
    expect_raises(
        "model-golden",
        "state_dict_wrong_shape",
        ValueError,
        lambda: model.copy().load_state_dict(wrong_shape),
    )

    probe = np.zeros((3, 1, 8, 8), dtype=np.float32)
    probabilities = model.predict_proba(probe)
    expect(
        "model-golden",
        "probabilities_sum_to_one",
        True,
        lambda: bool(np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-6)),
    )
    saturated = np.full((1, 1, 8, 8), 1e6, dtype=np.float32)
    saturated_probabilities = model.predict_proba(saturated)
    expect(
        "model-golden",
        "large_input_finite_probabilities",
        True,
        lambda: bool(
            np.all(np.isfinite(saturated_probabilities))
            and np.allclose(saturated_probabilities.sum(axis=1), 1.0, atol=1e-5)
        ),
    )

    left = {"b": np.asarray([2.0]), "a": np.asarray([1.0])}
    right = {"a": np.asarray([1.0]), "b": np.asarray([2.0])}
    expect(
        "model-golden",
        "digest_independent_of_insertion_order",
        True,
        lambda: sha256_arrays(left) == sha256_arrays(right),
    )

    golden_path = context.artifact_path("boundary-roundtrip.npz", subdir="golden")
    save_golden(
        golden_path,
        {"values": np.arange(6, dtype=np.float32).reshape(2, 3)},
        seed=context.seed,
        purpose="boundary-roundtrip",
    )
    loaded, metadata = load_golden(golden_path)
    expect(
        "model-golden",
        "golden_roundtrip_exact",
        True,
        lambda: bool(
            np.array_equal(loaded["values"], np.arange(6, dtype=np.float32).reshape(2, 3))
            and metadata["seed"] == context.seed
        ),
    )

    by_category: dict[str, dict[str, int]] = {}
    for row in rows:
        bucket = by_category.setdefault(row["category"], {"passed": 0, "failed": 0})
        bucket["passed" if row["passed"] else "failed"] += 1

    total = len(rows)
    passed = sum(1 for row in rows if row["passed"])
    failed = total - passed
    categories = sorted(by_category)

    figure = plot_bars(
        categories,
        [by_category[name]["passed"] for name in categories],
        context.figure_path("boundary-cases-by-category.png"),
        title="Boundary cases passed, by category",
        ylabel="cases passed",
    )

    metrics = {
        "total_cases": {"value": total, "unit": "cases", "direction": "neutral"},
        "passed_cases": {"value": passed, "unit": "cases", "direction": "higher"},
        "failed_cases": {"value": failed, "unit": "cases", "direction": "lower"},
        "pass_rate": {
            "value": passed / max(1, total),
            "unit": "ratio",
            "direction": "higher",
        },
        "categories": {
            "value": len(categories),
            "unit": "categories",
            "direction": "neutral",
        },
    }
    for name in categories:
        metrics[f"{name}_passed"] = {
            "value": by_category[name]["passed"],
            "unit": "cases",
            "direction": "higher",
        }
        metrics[f"{name}_failed"] = {
            "value": by_category[name]["failed"],
            "unit": "cases",
            "direction": "lower",
        }

    notes = [
        "Each case executes the real function and compares the observed exception or value with the documented expectation.",
        "A passed boundary suite is not a correctness proof; it covers documented edges only and does not replace numerical or firmware tests.",
        "The cases are desktop software behaviour. They do not measure MCU behaviour, timing or compiler output.",
        "Failure rows are kept in measurements so a changed error path is visible even when the overall pass rate stays high.",
        "The negative-size arena case motivated an explicit guard in mica.memory; without it a negative request was silently aligned to zero.",
    ]

    return RunOutput(
        metrics=metrics,
        measurements=rows,
        artifacts=[figure],
        notes=notes,
        config={"alignment": alignment},
    )


def _duplicate_allocation(alignment: int):
    arena = ArenaAllocator(alignment=alignment)
    arena.allocate("a", 8)
    arena.allocate("a", 8)


def _coalescing_restores_capacity(alignment: int) -> bool:
    arena = ArenaAllocator(capacity=64, alignment=alignment)
    arena.allocate("a", 24)
    arena.allocate("b", 16)
    arena.free("a")
    arena.free("b")
    return arena.largest_free_block() == 64 and arena.live_bytes() == 0


def _zero_size_live_bytes() -> int:
    arena = ArenaAllocator(alignment=8)
    arena.allocate("empty", 0)
    return arena.live_bytes()


if __name__ == "__main__":
    main(SPEC, run, __file__)
