"""Gradient-based adversarial attacks and the cost of FGSM fine-tuning.

The reference CNN is highly accurate on the synthetic task, so it is a clean
subject for a worst-case sensitivity study: how much input perturbation is
needed to flip a confident prediction, and does adversarial fine-tuning move
that threshold?

Three perturbations are compared across an epsilon sweep:

* **FGSM** — one step along the sign of the input gradient;
* **PGD** — ten projected ascent steps, a stronger first-order attack;
* **random sign** — the same L-infinity radius but no gradient, a control that
  separates perturbation magnitude from gradient alignment.

Every epsilon is reported for two models: the standard reference CNN and a copy
fine-tuned on FGSM examples at a single epsilon. Because adversarial training
can produce gradient masking rather than genuine robustness, the experiment also
transfers FGSM perturbations computed on the standard model onto the robust
model. If the robust model survives transferred perturbations it has learned
something about the neighbourhood, not just a broken gradient.
"""

from __future__ import annotations

import time

import numpy as np

from mica.adversarial import (
    adversarial_finetune,
    attack_metrics,
    fgsm_attack,
    pgd_attack,
    random_sign_attack,
)
from mica.datasets import make_synthetic_images, train_test_split_arrays
from mica.experiment import ExperimentSpec, RunOutput, main
from mica.metrics import accuracy
from mica.plotting import plot_bars, plot_heatmap, plot_series
from mica.reference_models import load_reference_model

SPEC = ExperimentSpec(
    domain="17-robustness-testing",
    slug="adversarial-attacks",
    title="Gradient-based adversarial attacks and FGSM fine-tuning",
    description=(
        "Sweep FGSM, PGD and a random-sign control against the reference CNN, "
        "then measure the clean-versus-robust trade-off after FGSM fine-tuning."
    ),
    kind="desktop",
    default_seed=2026,
)


def _mean_metrics(rows: list[dict]) -> dict:
    """Average numeric attack metrics across seeds, keeping optional fields."""
    averaged: dict = {}
    for key in rows[0]:
        values = [row[key] for row in rows if row.get(key) is not None]
        if not values:
            averaged[key] = None
        elif all(
            isinstance(value, (int, float)) and not isinstance(value, bool)
            for value in values
        ):
            averaged[key] = float(np.mean(values))
        else:
            averaged[key] = values[0]
    averaged["seed_count"] = len(rows)
    return averaged


def run(context):
    config = context.config
    seed = context.seed
    model, metadata = load_reference_model(config.get("model", "image-tiny-cnn"))
    epsilons = [float(value) for value in config.get("epsilons", [0.0, 0.08, 0.16, 0.24])]
    if not epsilons or any(value < 0.0 for value in epsilons):
        raise ValueError("epsilons must be a non-empty list of non-negative values")
    if epsilons != sorted(epsilons):
        raise ValueError("epsilons must be sorted ascending")
    seeds = [int(value) for value in config.get("seeds", [seed])]
    if not seeds or any(value < 0 for value in seeds):
        raise ValueError("seeds must be a non-empty list of non-negative integers")

    pgd_steps = int(config.get("pgd_steps", 10))
    if pgd_steps < 1:
        raise ValueError("pgd_steps must be >= 1")

    images, labels = make_synthetic_images(
        int(config.get("n_per_class", 80)),
        noise=float(config.get("noise", 0.15)),
        seed=seed,
    )
    images = images[:, None, :, :]
    x_train, y_train, x_test, y_test = train_test_split_arrays(
        [images, labels],
        test_fraction=float(config.get("test_fraction", 0.25)),
        seed=seed,
    )

    attacks = {
        "fgsm": lambda target, x, y, epsilon: fgsm_attack(
            target, x, y, epsilon
        ),
        "pgd": lambda target, x, y, epsilon: pgd_attack(
            target, x, y, epsilon, steps=pgd_steps, seed=seed
        ),
    }

    measurements: list[dict] = []
    artifacts: list[str] = []

    # Standard model: one row per attack and epsilon.
    standard_rows: dict[tuple[str, float], dict] = {}
    for name, attack in attacks.items():
        for epsilon in epsilons:
            adversarial = attack(model, x_test, y_test, epsilon)
            metrics = attack_metrics(model, x_test, y_test, adversarial)
            row = {
                "model": "standard",
                "attack": name,
                "epsilon": epsilon,
                "seed": seed,
                **metrics,
            }
            measurements.append(row)
            standard_rows[(name, epsilon)] = metrics

    for epsilon in epsilons:
        adversarial = random_sign_attack(x_test, epsilon, seed=seed)
        metrics = attack_metrics(model, x_test, y_test, adversarial)
        measurements.append(
            {
                "model": "standard",
                "attack": "random-sign",
                "epsilon": epsilon,
                "seed": seed,
                **metrics,
            }
        )
        standard_rows[("random-sign", epsilon)] = metrics

    clean_accuracy = accuracy(
        np.argmax(model.forward(x_test, cache=False), axis=1), y_test
    )

    # Robust model: fine-tune on FGSM examples at one epsilon, once per seed.
    finetune_epsilon = float(config.get("finetune_epsilon", 0.12))
    fine_tune_seeds = seeds[: int(config.get("finetune_seed_count", 1))]
    robust_models = []
    fine_tune_seconds = []
    histories = []
    for run_seed in fine_tune_seeds:
        robust = model.copy()
        start = time.perf_counter()
        history = adversarial_finetune(
            robust,
            x_train,
            y_train,
            epsilon=finetune_epsilon,
            epochs=int(config.get("finetune_epochs", 20)),
            batch_size=int(config.get("batch_size", 16)),
            learning_rate=float(config.get("finetune_learning_rate", 5e-3)),
            seed=run_seed,
        )
        fine_tune_seconds.append(time.perf_counter() - start)
        histories.append(history)
        robust_models.append(robust)

    robust_accuracy = float(
        np.mean(
            [
                accuracy(
                    np.argmax(robust.forward(x_test, cache=False), axis=1), y_test
                )
                for robust in robust_models
            ]
        )
    )

    robust_rows: dict[tuple[str, float], dict] = {}
    for name, attack in attacks.items():
        for epsilon in epsilons:
            per_seed = []
            for robust in robust_models:
                adversarial = attack(robust, x_test, y_test, epsilon)
                metrics = attack_metrics(robust, x_test, y_test, adversarial)
                measurements.append(
                    {
                        "model": "robust",
                        "attack": name,
                        "epsilon": epsilon,
                        "seed": fine_tune_seeds[len(per_seed)],
                        **metrics,
                    }
                )
                per_seed.append(metrics)
            robust_rows[(name, epsilon)] = _mean_metrics(per_seed)

    for epsilon in epsilons:
        adversarial = random_sign_attack(x_test, epsilon, seed=seed)
        per_seed = [
            attack_metrics(robust, x_test, y_test, adversarial)
            for robust in robust_models
        ]
        robust_rows[("random-sign", epsilon)] = _mean_metrics(per_seed)
        measurements.append(
            {
                "model": "robust",
                "attack": "random-sign",
                "epsilon": epsilon,
                "seed": fine_tune_seeds[0],
                **per_seed[0],
            }
        )

    # Transfer: perturbations computed on the standard model, evaluated on the
    # robust model. This is the gradient-masking check.
    transfer_rows: dict[float, dict] = {}
    for epsilon in epsilons:
        adversarial = fgsm_attack(model, x_test, y_test, epsilon)
        per_seed = [
            attack_metrics(robust, x_test, y_test, adversarial)
            for robust in robust_models
        ]
        transfer_rows[epsilon] = _mean_metrics(per_seed)
        measurements.append(
            {
                "model": "robust-transfer",
                "attack": "standard-fgsm",
                "epsilon": epsilon,
                "seed": fine_tune_seeds[0],
                **per_seed[0],
            }
        )

    series = {
        f"standard {name}": [standard_rows[(name, eps)]["adversarial_accuracy"] for eps in epsilons]
        for name in ("fgsm", "pgd", "random-sign")
    }
    series.update(
        {
            f"robust {name}": [robust_rows[(name, eps)]["adversarial_accuracy"] for eps in epsilons]
            for name in ("fgsm", "pgd", "random-sign")
        }
    )
    artifacts.append(
        plot_series(
            epsilons,
            series,
            context.figure_path("accuracy-vs-epsilon.png"),
            title="Accuracy under an L-infinity perturbation budget",
            xlabel="epsilon (fraction of input range)",
            ylabel="accuracy",
        )
    )

    success_series = {
        f"standard {name}": [standard_rows[(name, eps)]["attack_success_rate"] for eps in epsilons]
        for name in ("fgsm", "pgd", "random-sign")
    }
    success_series.update(
        {
            f"robust {name}": [robust_rows[(name, eps)]["attack_success_rate"] for eps in epsilons]
            for name in ("fgsm", "pgd", "random-sign")
        }
    )
    artifacts.append(
        plot_series(
            epsilons,
            success_series,
            context.figure_path("attack-success-vs-epsilon.png"),
            title="Attack success rate among clean-correct samples",
            xlabel="epsilon (fraction of input range)",
            ylabel="attack success rate",
        )
    )

    # Per-epsilon summary matrix: PGD accuracy for standard, robust and transfer.
    matrix = np.array(
        [
            [standard_rows[("pgd", eps)]["adversarial_accuracy"] for eps in epsilons],
            [robust_rows[("pgd", eps)]["adversarial_accuracy"] for eps in epsilons],
            [transfer_rows[eps]["adversarial_accuracy"] for eps in epsilons],
        ]
    )
    artifacts.append(
        plot_heatmap(
            matrix,
            context.figure_path("pgd-accuracy-matrix.png"),
            title="PGD accuracy: standard, robust, transferred",
            xlabel="epsilon index (ascending)",
            ylabel="model",
            colorbar_label="accuracy",
        )
    )

    # A compact bar chart at the fine-tuning epsilon and at the strongest attack.
    strongest = epsilons[-1]
    labels = ["clean", "clean (robust)", f"PGD @ {finetune_epsilon:.2f}", f"PGD @ {strongest:.2f}"]
    values = [
        clean_accuracy,
        robust_accuracy,
        robust_rows[("pgd", finetune_epsilon)]["adversarial_accuracy"],
        robust_rows[("pgd", strongest)]["adversarial_accuracy"],
    ]
    artifacts.append(
        plot_bars(
            labels,
            values,
            context.figure_path("robustness-summary.png"),
            title="Accuracy at selected operating points",
            ylabel="accuracy",
            ylim=(0.0, 1.05),
        )
    )

    standard_pgd_at_finetune = standard_rows[("pgd", finetune_epsilon)]["adversarial_accuracy"]
    robust_pgd_at_finetune = robust_rows[("pgd", finetune_epsilon)]["adversarial_accuracy"]
    standard_pgd_at_strongest = standard_rows[("pgd", strongest)]["adversarial_accuracy"]
    robust_pgd_at_strongest = robust_rows[("pgd", strongest)]["adversarial_accuracy"]
    clean_cost = clean_accuracy - robust_accuracy

    metrics = {
        "clean_accuracy": {
            "value": clean_accuracy,
            "unit": "ratio",
            "direction": "higher",
        },
        "robust_clean_accuracy": {
            "value": robust_accuracy,
            "unit": "ratio",
            "direction": "higher",
        },
        "clean_accuracy_cost": {
            "value": clean_cost,
            "unit": "ratio",
            "direction": "lower",
        },
        "finetune_epsilon": {
            "value": finetune_epsilon,
            "unit": "fraction of input range",
            "direction": "neutral",
        },
        "max_epsilon": {
            "value": strongest,
            "unit": "fraction of input range",
            "direction": "neutral",
        },
        "standard_pgd_accuracy_at_finetune_epsilon": {
            "value": standard_pgd_at_finetune,
            "unit": "ratio",
            "direction": "higher",
        },
        "robust_pgd_accuracy_at_finetune_epsilon": {
            "value": robust_pgd_at_finetune,
            "unit": "ratio",
            "direction": "higher",
        },
        "standard_pgd_accuracy_at_max_epsilon": {
            "value": standard_pgd_at_strongest,
            "unit": "ratio",
            "direction": "higher",
        },
        "robust_pgd_accuracy_at_max_epsilon": {
            "value": robust_pgd_at_strongest,
            "unit": "ratio",
            "direction": "higher",
        },
        "robust_pgd_gain_at_finetune_epsilon": {
            "value": robust_pgd_at_finetune - standard_pgd_at_finetune,
            "unit": "ratio",
            "direction": "higher",
        },
        "robust_pgd_gain_at_max_epsilon": {
            "value": robust_pgd_at_strongest - standard_pgd_at_strongest,
            "unit": "ratio",
            "direction": "higher",
        },
        "standard_pgd_asr_at_max_epsilon": {
            "value": standard_rows[("pgd", strongest)]["attack_success_rate"],
            "unit": "ratio",
            "direction": "lower",
        },
        "robust_pgd_asr_at_max_epsilon": {
            "value": robust_rows[("pgd", strongest)]["attack_success_rate"],
            "unit": "ratio",
            "direction": "lower",
        },
        "random_sign_accuracy_at_max_epsilon": {
            "value": standard_rows[("random-sign", strongest)]["adversarial_accuracy"],
            "unit": "ratio",
            "direction": "higher",
        },
        "transferred_fgsm_accuracy_at_max_epsilon": {
            "value": transfer_rows[strongest]["adversarial_accuracy"],
            "unit": "ratio",
            "direction": "higher",
        },
        "confidence_when_wrong_at_max_epsilon": {
            "value": standard_rows[("pgd", strongest)]["wrong_prediction_confidence"],
            "unit": "probability",
            "direction": "lower",
        },
        "pgd_flip_confidence_at_max_epsilon": {
            "value": standard_rows[("pgd", strongest)]["confidence_on_flips"],
            "unit": "probability",
            "direction": "lower",
        },
        "fgsm_finetune_seconds": {
            "value": float(np.mean(fine_tune_seconds)),
            "unit": "s (desktop)",
            "direction": "lower",
        },
        "epsilons": {
            "value": len(epsilons),
            "unit": "points",
            "direction": "neutral",
        },
        "fine_tune_runs": {
            "value": len(robust_models),
            "unit": "runs",
            "direction": "neutral",
        },
    }
    for key in (
        "standard_pgd_accuracy_at_max_epsilon",
        "confidence_when_wrong_at_max_epsilon",
        "pgd_flip_confidence_at_max_epsilon",
    ):
        if metrics[key]["value"] is None:
            metrics[key]["value"] = 0.0

    notes = [
        "Perturbations are L-infinity bounded and clipped to the valid input range.",
        "PGD uses ten steps with step size 2.5*epsilon/steps and a seeded random start.",
        "The random-sign control has the same radius but no gradient information.",
        "FGSM fine-tuning uses one attack step per batch; it is a small-scale robustness demonstration, not a certified defence.",
        "Transferred FGSM perturbations test for gradient masking in the robust model.",
        "The task is saturated at 100% clean accuracy, so robustness is measured as accuracy retained under attack.",
        "Desktop evaluation only; no claim about physical-world or black-box attacks.",
        f"Reference model: {metadata['sha256'][:16]}... trained on synthetic 8x8 patterns.",
    ]

    return RunOutput(
        metrics=metrics,
        measurements=measurements,
        artifacts=artifacts,
        notes=notes,
        config={
            "model": config.get("model", "image-tiny-cnn"),
            "reference_model_sha256": metadata["sha256"],
            "n_per_class": int(config.get("n_per_class", 80)),
            "noise": float(config.get("noise", 0.15)),
            "test_samples": int(len(x_test)),
            "epsilons": epsilons,
            "pgd_steps": pgd_steps,
            "finetune_epsilon": finetune_epsilon,
            "finetune_epochs": int(config.get("finetune_epochs", 20)),
            "finetune_seeds": fine_tune_seeds,
            "history": {
                "final_loss": float(np.mean([history["loss"][-1] for history in histories])),
                "final_clean_accuracy": float(
                    np.mean([history["clean_accuracy"][-1] for history in histories])
                ),
            },
        },
    )


if __name__ == "__main__":
    main(SPEC, run, __file__)
