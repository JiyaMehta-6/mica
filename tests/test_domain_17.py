from __future__ import annotations

import json

import numpy as np
import pytest

from mica.paths import REPO_ROOT
from mica.robustness import (
    auroc,
    energy_score,
    fill_masked,
    mask_arrays,
    max_logit,
    max_softmax,
    predictive_entropy,
    softmax,
    tpr_at_fpr,
)

DOMAIN = REPO_ROOT / "17-robustness-testing"


def load_result(slug: str) -> dict:
    path = DOMAIN / "experiments" / slug / "results" / "latest.json"
    assert path.exists(), f"missing committed result: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


def test_softmax_and_scores() -> None:
    logits = np.array([[0.0, 0.0], [1000.0, 0.0]], dtype=np.float64)
    probabilities = softmax(logits)
    assert np.allclose(np.sum(probabilities, axis=1), 1.0)
    assert probabilities[0, 0] == pytest.approx(0.5)
    assert probabilities[1, 0] == pytest.approx(1.0)
    assert np.all(np.isfinite(probabilities))

    assert max_softmax(np.array([[0.0, 0.0]]))[0] == pytest.approx(0.5)
    assert max_logit(np.array([[0.0, 3.0]]))[0] == pytest.approx(3.0)
    assert energy_score(np.array([[0.0, 0.0]]))[0] == pytest.approx(
        -np.log(2.0)
    )
    assert energy_score(np.array([[0.0, 0.0]]), temperature=2.0)[0] == pytest.approx(
        -2.0 * np.log(2.0)
    )

    entropy = predictive_entropy(np.array([[0.5, 0.5], [1.0, 0.0]]))
    assert entropy[0] == pytest.approx(np.log(2.0))
    assert entropy[1] == pytest.approx(0.0)

    with pytest.raises(ValueError):
        softmax(np.zeros(3))
    with pytest.raises(ValueError):
        energy_score(np.zeros((1, 1)), temperature=0.0)


def test_auroc_and_tpr() -> None:
    assert auroc([3.0, 4.0], [1.0, 2.0]) == pytest.approx(1.0)
    assert auroc([1.0, 2.0], [3.0, 4.0]) == pytest.approx(0.0)
    assert auroc([1.0, 1.0], [1.0, 1.0]) == pytest.approx(0.5)
    # One positive outranks both negatives, the other outranks one.
    assert auroc([3.0, 1.5], [2.0, 1.0]) == pytest.approx(0.75)
    assert auroc([2.0], [2.0]) == pytest.approx(0.5)

    detection = tpr_at_fpr([3.0, 4.0], [1.0, 2.0], fpr=0.05)
    assert detection["tpr"] == pytest.approx(1.0)
    assert detection["measured_fpr"] == pytest.approx(0.0)

    with pytest.raises(ValueError):
        auroc([], [1.0])
    with pytest.raises(ValueError):
        tpr_at_fpr([1.0], [1.0], fpr=0.0)


def test_mask_arrays_deterministic_and_fraction() -> None:
    shape = (6, 1, 8, 8)
    rng = np.random.default_rng(5)
    empty = mask_arrays(shape, 0.0, rng, mode="pixels")
    assert not np.any(empty)

    rng_a = np.random.default_rng(7)
    rng_b = np.random.default_rng(7)
    pixels = mask_arrays(shape, 0.5, rng_a, mode="pixels")
    assert np.array_equal(pixels, mask_arrays(shape, 0.5, rng_b, mode="pixels"))
    assert 0.4 < float(np.mean(pixels)) < 0.6

    rows = mask_arrays(shape, 0.25, np.random.default_rng(7), mode="rows")
    assert float(np.mean(rows)) == pytest.approx(0.25)
    for sample in rows:
        for channel in sample:
            row_counts = np.sum(channel, axis=1)
            assert np.all((row_counts == 0) | (row_counts == 8))

    block = mask_arrays(shape, 0.25, np.random.default_rng(7), mode="block")
    assert float(np.mean(block)) == pytest.approx(0.25)
    for sample in block:
        # A 4x4 block in an 8x8 image, present across channels.
        assert np.sum(sample[0]) == 16

    with pytest.raises(ValueError):
        mask_arrays(shape, 0.5, rng, mode="diagonal")
    with pytest.raises(ValueError):
        mask_arrays(shape, 1.5, rng, mode="pixels")


def test_fill_masked() -> None:
    images = np.array([[[[1.0, 2.0], [3.0, 4.0]]]], dtype=np.float32)
    masks = np.array([[[[False, True], [False, False]]]])

    zero = fill_masked(images, masks, fill="zero")
    np.testing.assert_allclose(zero, [[[[1.0, 0.0], [3.0, 4.0]]]])
    mean = fill_masked(images, masks, fill="mean")
    np.testing.assert_allclose(mean, [[[[1.0, 8.0 / 3.0], [3.0, 4.0]]]])

    fully_masked = np.ones_like(masks, dtype=bool)
    np.testing.assert_allclose(
        fill_masked(images, fully_masked, fill="mean"), np.zeros_like(images)
    )

    with pytest.raises(ValueError):
        fill_masked(images, masks, fill="median")
    with pytest.raises(ValueError):
        fill_masked(images, masks.astype(int), fill="zero")


def test_noise_sweep_result() -> None:
    result = load_result("noise-sweep")
    metrics = result["metrics"]
    assert result["environment"]["kind"] == "desktop"
    assert metrics["evaluation_samples"]["value"] == 450
    assert metrics["noise_levels"]["value"] == 13
    assert metrics["clean_accuracy"]["value"] == pytest.approx(1.0)
    assert metrics["sigma_for_90pct_accuracy"]["value"] == pytest.approx(0.75)
    assert metrics["sigma_for_50pct_accuracy"]["value"] == pytest.approx(1.25)
    assert metrics["accuracy_at_2.0"]["value"] < 0.5
    assert metrics["confidence_at_2.0"]["value"] > 0.8
    assert metrics["accuracy_drop_at_1.0"]["value"] > 0.4
    assert metrics["agreement_at_1.0"]["value"] == pytest.approx(
        metrics["accuracy_at_1.0"]["value"]
    )

    rows = result["measurements"]
    assert [row["sigma"] for row in rows] == [
        0.0,
        0.05,
        0.1,
        0.15,
        0.2,
        0.3,
        0.4,
        0.5,
        0.75,
        1.0,
        1.25,
        1.5,
        2.0,
    ]
    assert rows[0]["accuracy"] == pytest.approx(1.0)
    assert rows[0]["agreement_with_clean"] == pytest.approx(1.0)


def test_missing_data_result() -> None:
    result = load_result("missing-data")
    metrics = result["metrics"]
    assert metrics["configurations"]["value"] == 60
    assert metrics["clean_accuracy"]["value"] == pytest.approx(1.0)
    assert metrics["pixels_mean_50"]["value"] > metrics["pixels_zero_50"]["value"]
    assert metrics["rows_mean_50"]["value"] > metrics["rows_zero_50"]["value"]
    assert metrics["block_mean_10"]["value"] > metrics["block_zero_10"]["value"]
    assert metrics["mean_fill_gain_pixels_50"]["value"] > 0.3
    assert metrics["mean_fill_gain_rows_50"]["value"] > 0.25
    assert metrics["pixels_mean_max_fraction_above_90"]["value"] == pytest.approx(
        0.4
    )
    assert metrics["rows_mean_max_fraction_above_90"]["value"] == pytest.approx(
        0.4
    )
    assert metrics["block_mean_max_fraction_above_90"]["value"] == pytest.approx(
        0.1
    )

    rows = result["measurements"]
    assert len(rows) == 60
    assert all(0.0 <= row["actual_fraction"] <= 1.0 for row in rows)
    clean = [row for row in rows if row["requested_fraction"] == 0.0]
    assert all(row["accuracy"] == pytest.approx(1.0) for row in clean)
    block = next(
        row
        for row in rows
        if row["mode"] == "block"
        and row["fill"] == "zero"
        and row["requested_fraction"] == 0.1
    )
    assert block["actual_fraction"] == pytest.approx(0.140625)


def test_ood_detection_result() -> None:
    result = load_result("ood-detection")
    metrics = result["metrics"]
    assert metrics["ood_types"]["value"] == 4
    assert metrics["id_samples"]["value"] == 450
    assert metrics["ood_samples_per_type"]["value"] == 450
    assert metrics["pooled_energy_auroc"]["value"] == pytest.approx(
        0.7781555555555556
    )
    assert metrics["uniform_energy_auroc"]["value"] > 0.95
    assert metrics["noise_1p5_energy_auroc"]["value"] > 0.99
    assert metrics["checker_energy_auroc"]["value"] < 0.6
    assert metrics["inverted_energy_auroc"]["value"] < 0.65
    # Confidence is worse than random on checkerboards: it is anti-correlated.
    assert metrics["checker_confidence_auroc"]["value"] < 0.5
    assert metrics["pooled_energy_auroc"]["value"] > metrics[
        "pooled_max_softmax_auroc"
    ]["value"]
    assert metrics["ood_mean_confidence"]["value"] < metrics["id_mean_confidence"][
        "value"
    ]

    rows = result["measurements"]
    assert len(rows) == 4 * 3 + 3
    pooled = [row for row in rows if row["kind"] == "pooled"]
    assert len(pooled) == 3
    assert all(row["ood_samples"] == 1800 for row in pooled)
    checker = next(
        row
        for row in rows
        if row["ood_type"] == "checker" and row["score"] == "max_softmax"
    )
    assert checker["auroc"] < 0.5
    assert checker["tpr_at_5pct_fpr"] == pytest.approx(0.0)
