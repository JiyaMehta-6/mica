"""Reference models: catalogue integrity, loading and input features.

Every committed model file must exist, match its recorded SHA-256, load
through the shared loader and expose the input shape and parameter count the
manifest advertises. The sensor feature extractor is checked against hand
computed values because the model input depends on its exact ordering.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from mica.preprocessing import MFCCConfig, mfcc, sensor_window_features
from mica.reference_models import REFERENCE_MODEL_DIR, load_reference_model, model_manifest
from mica.datasets import make_sensor_windows, make_tone_clips
from mica.nn import AudioMFCCMLP, SensorMLP
from mica.paths import REPO_ROOT

EXPECTED_MODELS = {"image-tiny-cnn", "sensor-mlp", "audio-mfcc-mlp"}


def test_manifest_lists_the_three_reference_models() -> None:
    manifest = model_manifest()
    assert set(manifest["models"]) == EXPECTED_MODELS
    assert manifest["seed"] == 2026


@pytest.mark.parametrize("name", sorted(EXPECTED_MODELS))
def test_model_file_matches_recorded_digest(name: str) -> None:
    entry = model_manifest()["models"][name]
    path = REFERENCE_MODEL_DIR / entry["file"]
    assert path.exists(), f"missing model file: {path}"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == entry["sha256"]


@pytest.mark.parametrize("name", sorted(EXPECTED_MODELS))
def test_loaded_model_matches_manifest_metadata(name: str) -> None:
    entry = model_manifest()["models"][name]
    model, metadata = load_reference_model(name)
    assert list(model.input_shape) == entry["input_shape"]
    assert model.parameter_count() == entry["parameters"]
    assert model.macs()["total_macs"] == entry["macs"]
    assert metadata["test_accuracy"] == entry["test_accuracy"]
    assert 0.0 <= metadata["test_accuracy"] <= 1.0


def test_sensor_model_predicts_from_window_statistics() -> None:
    model, _ = load_reference_model("sensor-mlp")
    windows, labels = make_sensor_windows(n_normal=8, n_anomaly=8, seed=2026)
    features = np.stack([sensor_window_features(window) for window in windows])
    assert features.shape == (16, 18)
    probabilities = model.predict_proba(features)
    assert probabilities.shape == (16, 2)
    assert np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5)
    predictions = model.predict(features)
    assert set(np.unique(predictions)) <= {0, 1}
    assert labels.shape == (16,)


def test_sensor_window_features_have_a_fixed_order_and_values() -> None:
    window = np.array([[0.0, 10.0], [1.0, 20.0], [2.0, 30.0]])
    features = sensor_window_features(window)
    assert features.dtype == np.float32
    assert features.shape == (12,)  # six statistics x two channels
    np.testing.assert_allclose(
        features,
        [
            2.0, 0.0, 1.0, np.sqrt(2.0 / 3.0), 2.0, 1.0,
            30.0, 10.0, 20.0, 10.0 * np.sqrt(2.0 / 3.0), 20.0, 10.0,
        ],
        atol=1e-6,
    )


def test_sensor_window_features_reject_bad_shapes() -> None:
    with pytest.raises(ValueError, match="window"):
        sensor_window_features(np.zeros(4))
    with pytest.raises(ValueError, match="window"):
        sensor_window_features(np.zeros((1, 3)))


def test_audio_model_predicts_from_fixed_shape_mfcc_input() -> None:
    model, _ = load_reference_model("audio-mfcc-mlp")
    clips, _ = make_tone_clips(4, duration_s=1.0, sample_rate_hz=4000, seed=2026)
    config = MFCCConfig(frame_length=160, hop_length=160, n_fft=160, n_mfcc=20)
    features = np.stack([mfcc(clip, config) for clip in clips]).astype(np.float32)
    assert features.shape == (12, 25, 20)  # 4 clips per class, 3 classes
    probabilities = model.predict_proba(features)  # Flatten handles (n, 25, 20)
    assert probabilities.shape == (12, 3)
    assert np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5)


def test_sensor_and_audio_builders_reproduce_architectures() -> None:
    # The loader rebuilds a model from the builder named in the file header,
    # so the builder defaults must match what training used.
    sensor = SensorMLP(seed=0)
    assert sensor.input_shape == (1, 18)
    assert sensor.parameter_count() == 338
    audio = AudioMFCCMLP(seed=0)
    assert audio.input_shape == (1, 25, 20)
    assert audio.parameter_count() == 8067


def test_training_script_is_committed() -> None:
    script = REPO_ROOT / "shared" / "reference-models" / "train_reference_models.py"
    assert script.exists()
    text = Path(script).read_text(encoding="utf-8")
    assert "train_sensor_model" in text
    assert "train_audio_model" in text
