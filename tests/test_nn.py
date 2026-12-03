from __future__ import annotations

import numpy as np
import pytest

from mica.nn import (
    Conv2D,
    Dense,
    DepthwiseConv2D,
    GlobalAveragePool,
    ReLU,
    Sequential,
    TinyCNN,
    TinyDepthwiseCNN,
    TinyMLP,
    train,
)
from mica.nn.training import accuracy, cross_entropy, gradient_check


def test_conv_identity_kernel_matches_input() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2, 1, 5, 5)).astype(np.float32)
    layer = Conv2D(1, 1, 3, padding=1, rng=np.random.default_rng(1))
    layer.params["weight"][:] = 0.0
    layer.params["weight"][0, 0, 1, 1] = 1.0
    layer.params["bias"][:] = 0.0
    np.testing.assert_allclose(layer.forward(x), x, rtol=0, atol=1e-6)


def test_depthwise_matches_channelwise_reference() -> None:
    rng = np.random.default_rng(3)
    x = rng.normal(size=(2, 3, 5, 5)).astype(np.float32)
    layer = DepthwiseConv2D(3, 3, padding=1, rng=np.random.default_rng(4))
    actual = layer.forward(x)
    expected = np.zeros_like(actual)
    for channel in range(3):
        reference = Conv2D(1, 1, 3, padding=1, rng=np.random.default_rng(0))
        reference.params["weight"][0, 0] = layer.params["weight"][channel]
        reference.params["bias"][0] = layer.params["bias"][channel]
        expected[:, channel] = reference.forward(x[:, channel : channel + 1])[:, 0]
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)


def test_depthwise_backward_matches_conv_backward() -> None:
    rng = np.random.default_rng(7)
    x = rng.normal(size=(1, 2, 4, 4)).astype(np.float32)
    dout = rng.normal(size=(1, 2, 4, 4)).astype(np.float32)

    depthwise = DepthwiseConv2D(2, 3, padding=1, rng=np.random.default_rng(8))
    depthwise.forward(x)
    dx_depthwise = depthwise.backward(dout)

    dx_reference = np.zeros_like(x)
    for channel in range(2):
        reference = Conv2D(1, 1, 3, padding=1, rng=np.random.default_rng(0))
        reference.params["weight"][0, 0] = depthwise.params["weight"][channel]
        reference.params["bias"][0] = depthwise.params["bias"][channel]
        reference.forward(x[:, channel : channel + 1])
        dx_reference[:, channel] = reference.backward(
            dout[:, channel : channel + 1]
        )[:, 0]
    np.testing.assert_allclose(dx_depthwise, dx_reference, rtol=1e-5, atol=1e-6)


def test_parameter_and_mac_accounting_by_hand() -> None:
    model = TinyCNN(seed=0)
    # conv1 8*1*9+8 = 80; conv2 16*8*9+16 = 1168; dense 16*3+3 = 51.
    assert model.parameter_count() == 80 + 1168 + 51
    report = model.macs()
    # MAC convention counts one bias addition per output element:
    # conv1 2592+288, conv2 18432+256, dense 48+3.
    assert report["total_macs"] == 2880 + 18688 + 51


def test_depthwise_model_is_cheaper_than_standard_cnn() -> None:
    standard = TinyCNN(seed=0)
    depthwise = TinyDepthwiseCNN(seed=0)
    assert depthwise.parameter_count() < standard.parameter_count()
    assert depthwise.macs()["total_macs"] < standard.macs()["total_macs"]


def test_gradients_of_mlp_are_numerically_correct() -> None:
    model = TinyMLP(hidden=8, seed=1)
    rng = np.random.default_rng(2)
    x = rng.normal(size=(4, 1, 8, 8)).astype(np.float32)
    y = np.asarray([0, 1, 2, 1])
    error = gradient_check(model, x, y, max_parameters=12)
    assert error < 1e-5, f"gradient check failed: {error}"


def test_training_reduces_loss_and_learns_synthetic_task() -> None:
    from mica.datasets import make_synthetic_images, train_test_split_arrays

    x, y = make_synthetic_images(n_per_class=40, seed=11)
    x_train, y_train, x_val, y_val = train_test_split_arrays(
        [x, y], test_fraction=0.25, seed=11
    )
    model = TinyMLP(hidden=32, seed=11)
    history = train(
        model,
        x_train,
        y_train,
        epochs=40,
        batch_size=8,
        learning_rate=0.01,
        seed=11,
        x_val=x_val,
        y_val=y_val,
    )
    assert history["loss"][-1] < history["loss"][0]
    assert history["val_accuracy"][-1] > 0.7


def test_softmax_cross_entropy_gradient() -> None:
    rng = np.random.default_rng(0)
    logits = rng.normal(size=(5, 3)).astype(np.float64)
    labels = np.asarray([0, 1, 2, 0, 1])
    loss, gradient = cross_entropy(logits, labels)
    epsilon = 1e-6
    numerical = np.zeros_like(logits)
    for i in range(logits.shape[0]):
        for j in range(logits.shape[1]):
            plus = logits.copy()
            plus[i, j] += epsilon
            minus = logits.copy()
            minus[i, j] -= epsilon
            numerical[i, j] = (
                cross_entropy(plus, labels)[0] - cross_entropy(minus, labels)[0]
            ) / (2 * epsilon)
    np.testing.assert_allclose(gradient, numerical, rtol=1e-5, atol=1e-7)
    assert loss > 0
    assert 0.0 <= accuracy(logits, labels) <= 1.0


def test_global_average_pool_backward_sums_to_dout() -> None:
    x = np.arange(2 * 3 * 4 * 4, dtype=np.float32).reshape(2, 3, 4, 4)
    layer = GlobalAveragePool()
    pooled = layer.forward(x)
    np.testing.assert_allclose(pooled, x.mean(axis=(2, 3)))
    dx = layer.backward(np.ones_like(pooled))
    np.testing.assert_allclose(dx.sum(axis=(2, 3)), np.ones((2, 3)), rtol=1e-6)


def test_dense_shape_and_save_roundtrip(tmp_path) -> None:
    model = TinyCNN(seed=5)
    x = np.random.default_rng(0).normal(size=(3, 1, 8, 8)).astype(np.float32)
    before = model.forward(x, cache=False)
    path = tmp_path / "model.npz"
    model.save(path, architecture={"name": "tiny-cnn"}, metadata={"seed": 5})
    loaded, architecture, metadata = Sequential.load(path, TinyCNN(seed=999).layers)
    assert architecture["name"] == "tiny-cnn"
    assert metadata["seed"] == 5
    np.testing.assert_allclose(loaded.forward(x, cache=False), before, rtol=0, atol=1e-6)


def test_relu_and_dense_shapes() -> None:
    dense = Dense(4, 2, rng=np.random.default_rng(0))
    assert dense.output_shape((5, 4)) == (5, 2)
    relu = ReLU()
    x = np.asarray([[-1.0, 0.0, 2.0]], dtype=np.float32)
    np.testing.assert_array_equal(relu.forward(x), [[0.0, 0.0, 2.0]])
    np.testing.assert_array_equal(relu.backward(np.ones_like(x)), [[0.0, 0.0, 1.0]])
