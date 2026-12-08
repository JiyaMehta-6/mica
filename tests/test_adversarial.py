from __future__ import annotations

import numpy as np
import pytest

from mica.adversarial import (
    adversarial_finetune,
    attack_metrics,
    fgsm_attack,
    input_gradient,
    pgd_attack,
    random_sign_attack,
)
from mica.datasets import make_synthetic_images
from mica.nn import TinyCNN, TinyMLP, Sequential


def single_sample(seed: int = 3):
    images, labels = make_synthetic_images(4, seed=seed)
    return images[:4, None, :, :], labels[:4]


def test_input_gradient_matches_input_shape_and_is_finite() -> None:
    model = TinyMLP(seed=2)
    x, y = single_sample()
    gradient = input_gradient(model, x, y)
    assert gradient.shape == x.shape
    assert np.all(np.isfinite(gradient))
    assert np.any(gradient != 0.0)


def test_fgsm_and_pgd_respect_the_epsilon_ball() -> None:
    model = TinyCNN(seed=4)
    x, y = single_sample()
    for name, adversarial in (
        ("fgsm", fgsm_attack(model, x, y, 0.1)),
        ("pgd", pgd_attack(model, x, y, 0.1, steps=5, seed=9)),
        ("random", random_sign_attack(x, 0.1, seed=9)),
    ):
        delta = np.abs(adversarial - x)
        assert adversarial.shape == x.shape
        assert adversarial.dtype == np.float32
        assert delta.max() <= 0.1 + 1e-6, name
        assert adversarial.min() >= 0.0 and adversarial.max() <= 1.0, name


def test_pgd_is_deterministic_for_a_seed() -> None:
    model = TinyCNN(seed=6)
    x, y = single_sample(seed=6)
    first = pgd_attack(model, x, y, 0.12, steps=6, seed=17)
    second = pgd_attack(model, x, y, 0.12, steps=6, seed=17)
    assert np.array_equal(first, second)
    different = pgd_attack(model, x, y, 0.12, steps=6, seed=18)
    assert not np.array_equal(first, different)


def test_attack_metrics_count_success_against_clean_correct_samples() -> None:
    model = TinyMLP(seed=8)
    x, y = single_sample(seed=8)
    clean = model.forward(x, cache=False)
    predictions = np.argmax(clean, axis=1)
    broken = x.copy()
    # Flip a pixel far enough to change at least one prediction in a tiny model.
    broken[:, :, :, :] = 1.0 - broken
    metrics = attack_metrics(model, x, y, broken)
    assert metrics["clean_accuracy"] == pytest.approx(float(np.mean(predictions == y)))
    assert metrics["clean_correct_samples"] == int(np.sum(predictions == y))
    assert 0.0 <= metrics["attack_success_rate"] <= 1.0
    assert metrics["max_linf"] <= 1.0 + 1e-6
    assert metrics["successful_attacks"] <= metrics["clean_correct_samples"]


def test_adversarial_finetune_changes_parameters_and_records_history() -> None:
    model = TinyCNN(seed=10)
    x, y = single_sample(seed=10)
    before = {key: value.copy() for key, value in model.state_dict().items()}
    history = adversarial_finetune(
        model,
        x,
        y,
        epsilon=0.05,
        epochs=3,
        batch_size=2,
        learning_rate=5e-3,
        seed=10,
    )
    assert len(history["loss"]) == 3
    assert len(history["clean_accuracy"]) == 3
    assert any(
        not np.array_equal(before[key], model.state_dict()[key]) for key in before
    )


def test_attacks_reject_bad_arguments() -> None:
    model = TinyMLP(seed=1)
    x, y = single_sample()
    with pytest.raises(ValueError):
        fgsm_attack(model, x, y, -0.1)
    with pytest.raises(ValueError):
        pgd_attack(model, x, y, 0.1, steps=0)
    with pytest.raises(ValueError):
        pgd_attack(model, x, y, 0.1, steps=3, step_size=0.0)
    with pytest.raises(ValueError):
        adversarial_finetune(model, x, y[:-1], epsilon=0.1, epochs=1)
