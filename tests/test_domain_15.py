from __future__ import annotations

import json

import numpy as np
import pytest

from mica.numerics import (
    dot_kahan,
    dot_naive,
    dot_pairwise,
    dot_reference,
    int8_dot_accumulate,
    int32_overflow_length,
    round_floor,
    round_half_away_from_zero,
    round_half_to_even,
    round_toward_zero,
    saturate_int8,
    wrap_int8,
)
from mica.paths import REPO_ROOT

DOMAIN = REPO_ROOT / "15-numerical-correctness"


def load_result(slug: str) -> dict:
    path = DOMAIN / "experiments" / slug / "results" / "latest.json"
    assert path.exists(), f"missing committed result: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


def test_dot_orders_agree_on_exactly_representable_inputs() -> None:
    a = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    b = np.array([0.5, 0.25, 0.125, 0.0625], dtype=np.float32)
    # Every product and partial sum is exactly representable here.
    expected = 0.5 + 0.5 + 0.375 + 0.25
    assert dot_naive(a, b) == pytest.approx(expected)
    assert dot_pairwise(a, b) == pytest.approx(expected)
    assert dot_kahan(a, b) == pytest.approx(expected)
    assert dot_reference(a, b) == pytest.approx(expected)

    with pytest.raises(ValueError):
        dot_naive(a, b[:3])
    with pytest.raises(ValueError):
        dot_kahan(a.reshape(2, 2), b.reshape(2, 2))


def test_rounding_modes_on_ties_and_negatives() -> None:
    values = np.array([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5])

    np.testing.assert_array_equal(
        round_half_away_from_zero(values), [-3.0, -2.0, -1.0, 1.0, 2.0, 3.0]
    )
    np.testing.assert_array_equal(
        round_half_to_even(values), [-2.0, -2.0, -0.0, 0.0, 2.0, 2.0]
    )
    np.testing.assert_array_equal(
        round_toward_zero(values), [-2.0, -1.0, -0.0, 0.0, 1.0, 2.0]
    )
    np.testing.assert_array_equal(
        round_floor(values), [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0]
    )


def test_saturation_and_wrap() -> None:
    values = np.array([-300, -129, -128, -1, 0, 127, 128, 300])
    np.testing.assert_array_equal(
        saturate_int8(values), [-128, -128, -128, -1, 0, 127, 127, 127]
    )
    # Two's-complement low byte, reinterpreted as signed int8.
    np.testing.assert_array_equal(
        wrap_int8(values), [-44, 127, -128, -1, 0, 127, -128, 44]
    )


def test_int32_overflow_detection() -> None:
    threshold = int32_overflow_length()
    assert threshold == 133145

    below = int8_dot_accumulate(
        np.full(threshold - 1, 127, dtype=np.int64),
        np.full(threshold - 1, 127, dtype=np.int64),
    )
    assert below["overflow_int32"] is False
    assert below["int32_value"] == below["accumulator"]

    at = int8_dot_accumulate(
        np.full(threshold, 127, dtype=np.int64),
        np.full(threshold, 127, dtype=np.int64),
    )
    assert at["overflow_int32"] is True
    assert at["int32_value"] == np.iinfo(np.int32).max

    with pytest.raises(ValueError):
        int8_dot_accumulate(np.array([128]), np.array([1]))


def test_float_int_parity_result() -> None:
    result = load_result("float-int-parity")
    metrics = result["metrics"]
    assert result["environment"]["kind"] == "desktop"
    assert metrics["model_parameters"]["value"] == 1299
    assert metrics["calibration_samples"]["value"] == 360
    assert metrics["evaluation_samples"]["value"] == 450
    assert metrics["float_accuracy"]["value"] == pytest.approx(1.0)
    assert metrics["quantized_accuracy"]["value"] == pytest.approx(1.0)
    assert metrics["logit_agreement"]["value"] == pytest.approx(1.0)
    assert metrics["accuracy_drop"]["value"] == pytest.approx(0.0)
    assert metrics["final_logit_max_abs"]["value"] > 0.0
    assert metrics["final_logit_snr_db"]["value"] > 30.0
    assert metrics["integer_dense_agreement"]["value"] == pytest.approx(1.0)
    assert metrics["integer_dense_relative_rmse"]["value"] < metrics[
        "final_logit_relative_rmse"
    ]["value"]

    records = result["measurements"]
    layers = [record for record in records if record["kind"] == "layer"]
    assert [record["layer"] for record in layers] == [
        "conv1",
        "relu",
        "conv2",
        "relu",
        "global_average_pool",
        "classifier",
    ]
    assert all(record["snr_db"] > 30.0 for record in layers)
    worst = max(layers, key=lambda record: record["relative_rmse"])
    assert worst["layer"] == "classifier"

    integer = next(record for record in records if record["kind"] == "integer_dense")
    assert integer["max_abs"] < worst["max_abs"]


def test_accumulation_error_result() -> None:
    result = load_result("accumulation-error")
    metrics = result["metrics"]
    assert metrics["largest_length"]["value"] == 65536
    assert metrics["mixed_pairwise_improvement"]["value"] > 10.0
    assert metrics["mixed_kahan_improvement"]["value"] > 10.0
    assert metrics["positive_pairwise_improvement"]["value"] > 10.0
    assert metrics["positive_kahan_improvement"]["value"] > 10.0
    # All-positive accumulation is the harder case and grows more with length.
    assert (
        metrics["positive_naive_error"]["value"]
        > 10.0 * metrics["mixed_naive_error"]["value"]
    )
    assert (
        metrics["positive_naive_error"]["value"]
        > 10.0 * metrics["positive_pairwise_error"]["value"]
    )

    rows = result["measurements"]
    for distribution in ("mixed", "positive"):
        lengths = sorted(
            {row["length"] for row in rows if row["distribution"] == distribution}
        )
        assert lengths == [16, 64, 256, 1024, 4096, 16384, 65536]
        naive = {
            row["length"]: row for row in rows
            if row["distribution"] == distribution and row["method"] == "naive"
        }
        assert naive[65536]["mean_relative_error"] > naive[16]["mean_relative_error"]


def test_rounding_saturation_result() -> None:
    result = load_result("rounding-saturation")
    metrics = result["metrics"]
    assert metrics["tie_values"]["value"] == 12
    assert metrics["away_vs_even_disagreements"]["value"] == 6
    assert metrics["away_vs_even_fraction"]["value"] == pytest.approx(0.5)
    assert metrics["trunc_vs_floor_disagreements"]["value"] == 6
    assert metrics["clamp_vs_wrap_disagreements"]["value"] == 8
    assert metrics["clamp_max_error"]["value"] == 173
    assert metrics["wrap_max_error"]["value"] == 256
    assert metrics["int32_overflow_threshold_terms"]["value"] == 133145
    assert metrics["overflow_below_threshold"]["value"] == 0
    assert metrics["overflow_at_threshold"]["value"] == 1
    assert metrics["overflow_at_200k"]["value"] == 1

    overflow = [
        row for row in result["measurements"] if row["kind"] == "overflow"
    ]
    assert [row["terms"] for row in overflow] == [
        100000,
        133000,
        133144,
        133145,
        200000,
    ]
    assert [row["overflow_int32"] for row in overflow] == [
        False,
        False,
        False,
        True,
        True,
    ]
