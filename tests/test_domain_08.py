from __future__ import annotations

import json

import numpy as np
import pytest

from mica.datasets import make_synthetic_images
from mica.paths import REPO_ROOT
from mica.preprocessing import (
    MFCCConfig,
    affine_round_trip,
    center_crop,
    dct_matrix,
    frame_signal,
    mfcc,
    normalize_q15,
    resize_bilinear,
    resize_nearest,
    stream_mfcc,
    zscore_normalize,
)

DOMAIN = REPO_ROOT / "08-input-preprocessing"


def load_result(slug: str) -> dict:
    path = DOMAIN / "experiments" / slug / "results" / "latest.json"
    assert path.exists(), f"missing committed result: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


def test_frame_signal_counts_and_padding() -> None:
    signal = np.arange(1000, dtype=np.float32)
    frames = frame_signal(signal, 256, 128)
    assert frames.shape == (6, 256)
    assert np.array_equal(frames[0], signal[:256])
    assert np.array_equal(frames[1], signal[128:384])

    padded = frame_signal(signal, 256, 128, pad_end=True)
    assert padded.shape == (7, 256)
    assert np.all(padded[-1, 232:] == 0.0)

    exact = frame_signal(np.arange(512, dtype=np.float32), 256, 128, pad_end=True)
    assert exact.shape == (3, 256)

    with pytest.raises(ValueError):
        frame_signal(signal, 256, 0)


def test_resize_and_crop_geometry() -> None:
    image = np.arange(16, dtype=np.float32).reshape(4, 4)
    assert resize_bilinear(image, (4, 4)).shape == (4, 4)
    assert np.allclose(resize_bilinear(image, (4, 4)), image)
    assert np.array_equal(resize_nearest(image, (2, 2)), [[5.0, 7.0], [13.0, 15.0]])
    crop = center_crop(image, (2, 2))
    assert np.array_equal(crop, [[5.0, 6.0], [9.0, 10.0]])
    with pytest.raises(ValueError):
        center_crop(image, (5, 5))
    with pytest.raises(ValueError):
        resize_bilinear(image, (0, 2))


def test_zscore_and_fixed_point_normalisation_ranges() -> None:
    calibration, _ = make_synthetic_images(n_per_class=10, seed=2026)
    values, _ = make_synthetic_images(n_per_class=5, seed=777)
    mean = float(calibration.mean())
    std = float(calibration.std())

    normalised, computed_mean, computed_std = zscore_normalize(values)
    assert computed_mean == pytest.approx(float(values.mean()))
    assert computed_std == pytest.approx(float(values.std()))

    float_z, _, _ = zscore_normalize(values, mean=mean, std=std)
    _, saturating = normalize_q15(values, mean=mean, std=std, value_scale=1.0)
    _, scaled = normalize_q15(values, mean=mean, std=std, value_scale=2.0)
    assert np.max(np.abs(float_z)) > 1.0
    assert np.max(saturating) <= 1.0 + 1e-12
    assert np.max(np.abs(scaled - float_z)) < 5e-3
    assert np.max(np.abs(scaled)) < 2.0
    assert np.max(np.abs(saturating - float_z)) > 0.1

    with pytest.raises(ValueError):
        normalize_q15(values, mean=mean, std=0.0)


def test_int8_round_trip_is_bounded() -> None:
    values = np.linspace(-1.0, 1.0, 101).reshape(1, 1, 101).astype(np.float32)
    reconstructed, codes, params = affine_round_trip(values)
    assert codes.dtype == np.int8
    assert codes.min() >= -128 and codes.max() <= 127
    assert np.max(np.abs(reconstructed - values)) <= float(params.scale)


def test_mfcc_shapes_and_dct_first_row() -> None:
    config = MFCCConfig()
    assert mfcc(np.zeros(1000, dtype=np.float32), config, pad_end=True).shape == (
        7,
        13,
    )
    matrix = dct_matrix(26, 13, orthonormal=True)
    assert matrix.shape == (13, 26)
    assert matrix[0, 0] == pytest.approx(np.sqrt(1.0 / 26.0))


@pytest.mark.parametrize("chunk_size", [1, 64, 100, 137, 500, 1000])
def test_streaming_mfcc_matches_batch(chunk_size: int) -> None:
    signal = np.sin(np.linspace(0.0, 40.0, 1000)).astype(np.float32)
    config = MFCCConfig()
    batch = mfcc(signal, config, pad_end=True)
    streamed = stream_mfcc(signal, chunk_size, config, pad_end=True)
    assert streamed.shape == batch.shape
    assert np.max(np.abs(streamed - batch)) < 1e-12


def test_streaming_short_signal_flush() -> None:
    signal = np.ones(100, dtype=np.float32)
    config = MFCCConfig()
    batch = mfcc(signal, config, pad_end=True)
    streamed = stream_mfcc(signal, 37, config, pad_end=True)
    assert batch.shape == (1, 13)
    assert streamed.shape == batch.shape
    assert np.max(np.abs(streamed - batch)) < 1e-12
    assert stream_mfcc(signal, 37, config, pad_end=False).shape == (0, 13)


def test_mfcc_result_validates_against_direct_transforms() -> None:
    result = load_result("mfcc-from-scratch")
    metrics = result["metrics"]
    assert metrics["validation_pass"]["value"] == 1
    assert metrics["frames_per_clip"]["value"] == 7
    assert metrics["feature_elements"]["value"] == 91
    assert metrics["spectrum_max_abs_diff"]["value"] < 1e-9
    assert metrics["mfcc_max_abs_diff"]["value"] < 1e-9
    assert metrics["nearest_centroid_accuracy"]["value"] == 1.0
    assert metrics["separation_ratio"]["value"] > 10.0


def test_normalisation_result_separates_range_from_rounding() -> None:
    result = load_result("normalization-parity")
    metrics = result["metrics"]
    assert metrics["raw_accuracy"]["value"] == 1.0
    assert metrics["float_zscore_accuracy"]["value"] < metrics["raw_accuracy"]["value"]
    assert metrics["q15_saturating_clipped_fraction"]["value"] > 0.3
    assert metrics["q15_saturating_logit_drift"]["value"] > 1.0
    assert metrics["q15_scaled_clipped_fraction"]["value"] == 0.0
    assert metrics["q15_scaled_logit_drift"]["value"] < 0.1
    assert metrics["int8_agreement"]["value"] == 1.0
    assert metrics["int8_logit_drift"]["value"] < 0.1


def test_image_pipeline_result_shows_crop_failure() -> None:
    result = load_result("image-preprocessing")
    rows = {row["pipeline"]: row for row in result["measurements"]}
    assert rows["native_float"]["accuracy"] == 1.0
    assert rows["bilinear_float"]["accuracy"] == 1.0
    assert rows["nearest_float"]["accuracy"] == 1.0
    assert rows["bilinear_int8"]["accuracy"] == 1.0
    assert rows["center_crop_float"]["accuracy"] < 0.5
    assert rows["center_crop_float"]["logit_max_abs_diff_vs_native"] > 20.0
    assert rows["bilinear_float"]["input_rmse_vs_native"] > 0.05
    assert rows["bilinear_int8"]["prediction_agreement_vs_native"] == 1.0


def test_streaming_result_preserves_frames_and_exposes_naive_loss() -> None:
    result = load_result("streaming-features")
    metrics = result["metrics"]
    assert metrics["parity_pass"]["value"] == 1
    assert metrics["batch_total_frames"]["value"] == 168
    assert metrics["max_abs_diff"]["value"] < 1e-9
    assert metrics["naive_retention_100"]["value"] == 0.0
    assert metrics["naive_retention_500"]["value"] == pytest.approx(4 / 7)
    assert metrics["streaming_overhead_ratio_100"]["value"] > 1.0
    streaming = [
        row for row in result["measurements"] if row["kind"] == "streaming"
    ]
    assert all(row["total_frames"] == 168 for row in streaming)
    assert all(row["shape_matches"] for row in streaming)
