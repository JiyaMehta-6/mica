from __future__ import annotations

import numpy as np
import pytest

from mica.datasets import make_synthetic_images, train_test_split_arrays
from mica.nn import TinyCNN, TinyMLP, accuracy, train
from mica.qat import (
    QATSettings,
    activation_quant_params,
    deploy_qat_model,
    evaluate_qat,
    fake_quantize_values,
    fake_quantized_weights,
    train_qat,
)
from mica.quantization import QuantParams


def tiny_problem(seed: int = 7):
    images, labels = make_synthetic_images(6, seed=seed)
    images = images[:, None, :, :]
    x_train, y_train, x_test, y_test = train_test_split_arrays(
        [images, labels], test_fraction=0.25, seed=seed
    )
    return x_train, y_train, x_test, y_test


def test_activation_quant_params_cover_every_layer_and_quantise() -> None:
    model = TinyMLP(seed=3)
    x_train, _, _, _ = tiny_problem()
    params = activation_quant_params(model, x_train, bits=8, batch_size=7)
    assert len(params) == len(model.layers)
    for entry in params:
        assert isinstance(entry, QuantParams)
        assert entry.symmetric
        assert int(np.asarray(entry.zero_point)) == 0
    sample = x_train[:3]
    quantised = fake_quantize_values(sample, params[0])
    assert quantised.shape == sample.shape
    assert quantised.dtype == np.float32
    assert np.max(np.abs(quantised)) <= 1.0


def test_fake_quantized_weights_restore_latent_weights() -> None:
    model = TinyMLP(seed=5)
    before = {
        index: layer.params["weight"].copy()
        for index, layer in enumerate(model.layers)
        if "weight" in layer.params
    }
    with fake_quantized_weights(model, QATSettings(weight_bits=4)) as records:
        changed = [
            not np.array_equal(model.layers[index].params["weight"], value)
            for index, value in before.items()
        ]
        assert any(changed)
        assert records
        assert all(record["weight_mae"] >= 0.0 for record in records)
    for index, value in before.items():
        assert np.array_equal(model.layers[index].params["weight"], value)


def test_train_qat_is_deterministic_and_reduces_training_loss() -> None:
    x_train, y_train, x_test, y_test = tiny_problem(seed=11)
    settings = QATSettings(weight_bits=4, activation_bits=8)
    histories = []
    models = []
    for _ in range(2):
        model = TinyCNN(seed=11)
        train(model, x_train, y_train, epochs=20, batch_size=16, learning_rate=1e-2, seed=11)
        params = activation_quant_params(model, x_train)
        history = train_qat(
            model,
            x_train,
            y_train,
            params,
            settings=settings,
            epochs=12,
            batch_size=16,
            learning_rate=1e-3,
            seed=11,
            x_val=x_test,
            y_val=y_test,
        )
        histories.append(history)
        models.append(model)

    assert histories[0]["loss"][-1] < histories[0]["loss"][0]
    assert histories[0]["loss"] == histories[1]["loss"]
    assert histories[0]["val_accuracy"] == histories[1]["val_accuracy"]
    logits = evaluate_qat(models[0], x_test, params, settings)
    assert logits.shape == (len(x_test), 3)
    assert accuracy(logits, y_test) >= 0.5


def test_deploy_qat_model_rounds_weights_without_mutating_training_model() -> None:
    x_train, y_train, _, _ = tiny_problem(seed=13)
    model = TinyCNN(seed=13)
    train(model, x_train, y_train, epochs=20, batch_size=16, learning_rate=1e-2, seed=13)
    before = model.state_dict()
    settings = QATSettings(weight_bits=8, per_channel_weights=True)
    deployed = deploy_qat_model(model, settings)
    after = model.state_dict()
    for key in before:
        assert np.array_equal(before[key], after[key])
    changed = [
        not np.array_equal(before[key], deployed.state_dict()[key])
        for key in before
    ]
    assert any(changed)
    assert deployed.parameter_count() == model.parameter_count()


def test_qat_rejects_bad_configuration() -> None:
    model = TinyMLP(seed=1)
    x_train, y_train, _, _ = tiny_problem()
    params = activation_quant_params(model, x_train)
    with pytest.raises(ValueError):
        QATSettings(weight_bits=16)
    with pytest.raises(ValueError):
        train_qat(model, x_train, y_train, params, epochs=0)
    with pytest.raises(ValueError):
        train_qat(model, x_train[:-1], y_train, params, epochs=1)
    with pytest.raises(ValueError):
        train_qat(model, x_train, y_train, params[:-1], epochs=1)
    with pytest.raises(ValueError):
        evaluate_qat(model, x_train[:0], params, QATSettings())
