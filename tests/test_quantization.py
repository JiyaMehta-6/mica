from __future__ import annotations

import numpy as np
import pytest

from mica.datasets import make_synthetic_images, train_test_split_arrays
from mica.quantization import (
    QuantParams,
    asymmetric_params,
    fake_quantize,
    integer_dense_forward,
    quantization_error,
    round_half_away_from_zero,
    simulate_ptq,
    symmetric_params,
)
from mica.reference_models import load_reference_model


def test_round_half_away_from_zero() -> None:
    values = np.asarray([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 1.49])
    np.testing.assert_array_equal(
        round_half_away_from_zero(values), [-3, -2, -1, 1, 2, 3, 1]
    )


def test_asymmetric_roundtrip_respects_half_scale_bound() -> None:
    rng = np.random.default_rng(0)
    values = rng.uniform(-2.0, 5.0, size=1000)
    params = asymmetric_params(values)
    reconstructed = params.dequantize(params.quantize(values))
    assert params.zero_point != 0
    assert np.max(np.abs(reconstructed - values)) <= params.scale / 2 + 1e-12
    assert reconstructed.min() >= values.min() - params.scale
    assert reconstructed.max() <= values.max() + params.scale


def test_symmetric_params_have_zero_point_zero() -> None:
    values = np.asarray([-3.0, 1.0, 2.0])
    params = symmetric_params(values)
    assert params.zero_point == 0
    assert params.scale == pytest.approx(3.0 / 127.0)


def test_saturation_clips_outliers() -> None:
    params = symmetric_params(np.asarray([-1.0, 1.0]), qmin=-127, qmax=127)
    quantized = params.quantize(np.asarray([-2.0, 2.0]))
    assert quantized[0] == -127
    assert quantized[1] == 127


def test_per_channel_quantisation_reduces_error_with_outlier_channel() -> None:
    rng = np.random.default_rng(1)
    weight = rng.normal(0.0, 0.05, size=(4, 16))
    weight[0] *= 20.0
    per_tensor = symmetric_params(weight, axis=None)
    per_channel = symmetric_params(weight, axis=0)
    error_tensor = quantization_error(
        weight, per_tensor.dequantize(per_tensor.quantize(weight))
    )
    error_channel = quantization_error(
        weight, per_channel.dequantize(per_channel.quantize(weight))
    )
    assert error_channel["mae"] < error_tensor["mae"]
    assert np.asarray(per_channel.scale).size == 4


def test_int4_has_more_error_than_int8() -> None:
    rng = np.random.default_rng(2)
    values = rng.normal(size=500)
    reconstructed8, _ = fake_quantize(values, bits=8)
    reconstructed4, _ = fake_quantize(values, bits=4)
    error8 = quantization_error(values, reconstructed8)
    error4 = quantization_error(values, reconstructed4)
    assert error4["mae"] > error8["mae"]
    assert error4["snr_db"] < error8["snr_db"]


def test_quantization_error_self_is_zero() -> None:
    values = np.asarray([1.0, 2.0, -3.0])
    error = quantization_error(values, values)
    assert error["mae"] == 0.0
    assert error["cosine_similarity"] == pytest.approx(1.0)


def test_integer_dense_matches_float_quantized_result() -> None:
    rng = np.random.default_rng(3)
    x = rng.normal(size=(2, 8))
    weight = rng.normal(size=(4, 8))
    bias = rng.normal(size=4)
    result = integer_dense_forward(x, weight, bias)
    assert result["accumulator"].dtype == np.int32
    reference = x @ weight.T + bias
    np.testing.assert_allclose(result["output"], reference, atol=0.15)


def test_quant_params_reject_bad_values() -> None:
    with pytest.raises(ValueError):
        QuantParams(scale=0.0, zero_point=0)
    with pytest.raises(ValueError):
        QuantParams(scale=1.0, zero_point=3, symmetric=True, qmin=-8, qmax=7)
    with pytest.raises(ValueError):
        QuantParams(scale=1.0, zero_point=9, qmin=-8, qmax=7)


def test_simulate_ptq_on_reference_model() -> None:
    model, metadata = load_reference_model("image-tiny-cnn")
    assert metadata["parameters"] == model.parameter_count()
    images, labels = make_synthetic_images(n_per_class=20, seed=7)
    images = images[:, None, :, :]
    x_train, y_train, x_test, y_test = train_test_split_arrays(
        [images, labels], test_fraction=0.3, seed=7
    )
    calibration = x_train[:12]
    result = simulate_ptq(model, calibration, x_test, bits=8, per_channel_weights=False)
    baseline = model.predict(x_test)
    quantized = np.argmax(result["logits"], axis=1)
    assert np.mean(quantized == y_test) >= 0.8
    assert np.mean(baseline == y_test) >= 0.9
    assert len(result["weight_records"]) == 3
    assert len(result["activation_records"]) == len(model.layers)
    assert all(record["weight_mae"] >= 0 for record in result["weight_records"])

    per_channel = simulate_ptq(
        model, calibration, x_test, bits=8, per_channel_weights=True
    )
    conv = next(record for record in per_channel["weight_records"] if record["layer"] == "conv2")
    assert conv["scale_count"] == 16
    assert per_channel["bits"] == 8
