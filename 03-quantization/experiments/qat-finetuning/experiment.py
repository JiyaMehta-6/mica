"""Quantisation-aware fine-tuning versus post-training quantisation.

The reference CNN is already accurate on the synthetic task, so INT8 and even
INT4 post-training quantisation keep 100% label accuracy. Accuracy is therefore
not a useful discriminator here; the experiment uses the logit drift from the
FP32 model as the sensitive metric.

Three SGD schedules are compared at 8 and 4 weight bits. A conservative
schedule makes small steps and should barely move the already-correct model; an
aggressive schedule can adapt the weights to the 4-bit grid but may push 8-bit
weights away from their already-good rounding. All schedules use the same
straight-through estimator and fixed INT8 activation ranges, so the only change
is how far fine-tuning is allowed to move.
"""

from __future__ import annotations

import time

import numpy as np

from mica.datasets import make_synthetic_images, train_test_split_arrays
from mica.experiment import ExperimentSpec, RunOutput, main
from mica.metrics import accuracy
from mica.nn import SGD
from mica.plotting import plot_bars, plot_series
from mica.qat import (
    QATSettings,
    activation_quant_params,
    deploy_qat_model,
    train_qat,
)
from mica.quantization import (
    collect_layer_inputs,
    activation_params,
    quantization_error,
    quantize_weights_,
    quantized_forward,
)
from mica.reference_models import load_reference_model

SPEC = ExperimentSpec(
    domain="03-quantization",
    slug="qat-finetuning",
    title="Quantisation-aware fine-tuning versus post-training quantisation",
    description=(
        "Fine-tune the reference CNN with fake quantisation and a straight-"
        "through estimator at 8 and 4 weight bits, compare three SGD "
        "schedules, and measure logit drift against PTQ."
    ),
    kind="desktop",
    default_seed=2026,
)


def _evaluate(model, x, y):
    logits = model.forward(x, cache=False)
    return logits, accuracy(np.argmax(logits, axis=1), y)


def run(context):
    config = context.config
    seed = context.seed
    model, metadata = load_reference_model(config.get("model", "image-tiny-cnn"))
    settings_by_bits = {
        int(bits): QATSettings(weight_bits=int(bits), activation_bits=8)
        for bits in config.get("bits", [8, 4])
    }
    seeds = [int(value) for value in config.get("seeds", [seed])]
    if not seeds or any(value < 0 for value in seeds):
        raise ValueError("seeds must be a non-empty list of non-negative integers")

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
    calibration_size = int(config.get("calibration_size", 80))
    if not 1 <= calibration_size <= len(x_train):
        raise ValueError("calibration_size must fit inside the training split")
    calibration = x_train[:calibration_size]

    fp32_logits, fp32_accuracy = _evaluate(model, x_test, y_test)
    activation = activation_quant_params(model, calibration, bits=8)

    schedules = dict(config.get("schedules", {}))
    if not schedules:
        raise ValueError("at least one QAT schedule is required")
    for name, schedule in schedules.items():
        if int(schedule.get("epochs", 0)) < 1:
            raise ValueError(f"schedule {name!r} needs epochs >= 1")
        if float(schedule.get("learning_rate", 0.0)) <= 0.0:
            raise ValueError(f"schedule {name!r} needs a positive learning rate")

    measurements: list[dict] = []
    artifacts: list[str] = []

    ptq = {}
    for bits, settings in settings_by_bits.items():
        quantized = model.copy()
        weight_records = quantize_weights_(
            quantized, bits=bits, per_channel=settings.per_channel_weights
        )
        logits = quantized_forward(quantized, x_test, activation)
        error = quantization_error(fp32_logits, logits)
        ptq[bits] = {
            "bits": bits,
            "accuracy": accuracy(np.argmax(logits, axis=1), y_test),
            "logit_mae": error["mae"],
            "weight_mae": float(
                np.mean([record["weight_mae"] for record in weight_records])
            ),
        }
        measurements.append({"method": "ptq", **ptq[bits]})

    qat_rows: dict[tuple[int, str], list[dict]] = {}
    for bits, settings in settings_by_bits.items():
        for schedule_name, schedule in schedules.items():
            for run_seed in seeds:
                candidate = model.copy()
                start = time.perf_counter()
                history = train_qat(
                    candidate,
                    x_train,
                    y_train,
                    activation,
                    settings=settings,
                    epochs=int(schedule["epochs"]),
                    batch_size=int(config.get("batch_size", 16)),
                    seed=run_seed,
                    optimizer=SGD(
                        learning_rate=float(schedule["learning_rate"]),
                        momentum=float(schedule.get("momentum", 0.9)),
                    ),
                )
                training_seconds = time.perf_counter() - start
                deployed = deploy_qat_model(candidate, settings)
                logits = quantized_forward(deployed, x_test, activation)
                error = quantization_error(fp32_logits, logits)
                row = {
                    "method": "qat",
                    "bits": bits,
                    "schedule": schedule_name,
                    "seed": run_seed,
                    "learning_rate": float(schedule["learning_rate"]),
                    "epochs": int(schedule["epochs"]),
                    "accuracy": accuracy(np.argmax(logits, axis=1), y_test),
                    "logit_mae": error["mae"],
                    "logit_rmse": error["rmse"],
                    "final_train_loss": history["loss"][-1],
                    "training_seconds": training_seconds,
                }
                measurements.append(row)
                qat_rows.setdefault((bits, schedule_name), []).append(row)

    def aggregate(bits: int, schedule_name: str) -> dict:
        rows = qat_rows[(bits, schedule_name)]
        return {
            "accuracy_mean": float(np.mean([row["accuracy"] for row in rows])),
            "accuracy_std": float(np.std([row["accuracy"] for row in rows], ddof=1))
            if len(rows) > 1
            else 0.0,
            "logit_mae_mean": float(np.mean([row["logit_mae"] for row in rows])),
            "logit_mae_std": float(np.std([row["logit_mae"] for row in rows], ddof=1))
            if len(rows) > 1
            else 0.0,
            "training_seconds_mean": float(
                np.mean([row["training_seconds"] for row in rows])
            ),
            "runs": len(rows),
        }

    aggregates = {
        (bits, name): aggregate(bits, name)
        for bits in settings_by_bits
        for name in schedules
    }

    # A single figure per bit width keeps the comparison readable.
    for bits in settings_by_bits:
        labels = ["PTQ"] + list(schedules)
        values = [ptq[bits]["logit_mae"]] + [
            aggregates[(bits, name)]["logit_mae_mean"] for name in schedules
        ]
        errors = [0.0] + [
            aggregates[(bits, name)]["logit_mae_std"] for name in schedules
        ]
        artifacts.append(
            plot_bars(
                labels,
                values,
                context.figure_path(f"logit-mae-w{bits}.png"),
                title=f"Logit MAE after {bits}-bit weight quantisation",
                ylabel="mean absolute logit error",
                errors=errors,
            )
        )

    learning_rates = sorted(
        {
            float(schedule["learning_rate"])
            for schedule in schedules.values()
        }
    )
    series: dict[str, list[float]] = {}
    for bits in settings_by_bits:
        values = []
        for rate in learning_rates:
            matching = [
                aggregates[(bits, name)]["logit_mae_mean"]
                for name, schedule in schedules.items()
                if float(schedule["learning_rate"]) == rate
            ]
            values.append(float(np.mean(matching)))
        series[f"W{bits}A8 QAT"] = values
        series[f"W{bits}A8 PTQ"] = [ptq[bits]["logit_mae"]] * len(learning_rates)
    artifacts.append(
        plot_series(
            learning_rates,
            series,
            context.figure_path("logit-mae-vs-learning-rate.png"),
            title="QAT sensitivity to SGD learning rate",
            xlabel="learning rate",
            ylabel="mean absolute logit error",
        )
    )

    metrics: dict[str, dict] = {
        "fp32_accuracy": {
            "value": fp32_accuracy,
            "unit": "ratio",
            "direction": "higher",
        },
        "seeds": {
            "value": len(seeds),
            "unit": "runs",
            "direction": "neutral",
        },
        "schedules": {
            "value": len(schedules),
            "unit": "configurations",
            "direction": "neutral",
        },
    }
    for bits in settings_by_bits:
        prefix = f"w{bits}"
        metrics[f"ptq_{prefix}_accuracy"] = {
            "value": ptq[bits]["accuracy"],
            "unit": "ratio",
            "direction": "higher",
        }
        metrics[f"ptq_{prefix}_logit_mae"] = {
            "value": ptq[bits]["logit_mae"],
            "unit": "abs (logit)",
            "direction": "lower",
        }
        for name in schedules:
            result = aggregates[(bits, name)]
            metrics[f"qat_{prefix}_{name}_accuracy_mean"] = {
                "value": result["accuracy_mean"],
                "unit": "ratio",
                "direction": "higher",
            }
            metrics[f"qat_{prefix}_{name}_logit_mae_mean"] = {
                "value": result["logit_mae_mean"],
                "unit": "abs (logit)",
                "direction": "lower",
            }
            metrics[f"qat_{prefix}_{name}_logit_mae_std"] = {
                "value": result["logit_mae_std"],
                "unit": "abs (logit)",
                "direction": "lower",
            }
        best_name = min(
            schedules,
            key=lambda name: aggregates[(bits, name)]["logit_mae_mean"],
        )
        metrics[f"qat_{prefix}_best_schedule"] = {
            "value": best_name,
            "unit": "",
            "direction": "neutral",
        }
        metrics[f"qat_{prefix}_best_logit_mae"] = {
            "value": aggregates[(bits, best_name)]["logit_mae_mean"],
            "unit": "abs (logit)",
            "direction": "lower",
        }
        metrics[f"qat_{prefix}_best_reduction_vs_ptq"] = {
            "value": (
                ptq[bits]["logit_mae"]
                - aggregates[(bits, best_name)]["logit_mae_mean"]
            )
            / max(1e-12, ptq[bits]["logit_mae"]),
            "unit": "ratio",
            "direction": "higher",
        }

    conservative = "conservative" if "conservative" in schedules else next(iter(schedules))
    for bits in settings_by_bits:
        metrics[f"qat_w{bits}_{conservative}_change_vs_ptq"] = {
            "value": (
                aggregates[(bits, conservative)]["logit_mae_mean"]
                - ptq[bits]["logit_mae"]
            )
            / max(1e-12, ptq[bits]["logit_mae"]),
            "unit": "ratio",
            "direction": "lower",
        }

    metrics["mean_training_seconds"] = {
        "value": float(
            np.mean(
                [
                    result["training_seconds_mean"]
                    for result in aggregates.values()
                ]
            )
        ),
        "unit": "s (desktop)",
        "direction": "lower",
    }

    notes = [
        "Weights are per-channel symmetric; activations are symmetric per-tensor INT8 and fixed during QAT.",
        "QAT uses fake quantisation and a straight-through estimator; no integer kernel is run.",
        "SGD is used instead of Adam because Adam's normalised step moves already-saturated weights and inflates logits.",
        "The task is saturated at 100% accuracy, so logit drift is the discriminating metric, not accuracy.",
        "Hyperparameters are fixed configurations reported in full; no configuration was selected on the test split.",
        "Training time is desktop wall-clock, not an embedded training cost.",
        f"Reference model: {metadata['sha256'][:16]}... trained on synthetic 8x8 patterns.",
        "Desktop numerical simulation only; no latency, memory or energy claim.",
    ]

    return RunOutput(
        metrics=metrics,
        measurements=measurements,
        artifacts=artifacts,
        notes=notes,
        config={
            "bits": sorted(settings_by_bits),
            "seeds": seeds,
            "schedules": schedules,
            "calibration_size": calibration_size,
            "activation_bits": 8,
            "weight_scheme": "per-channel symmetric",
            "reference_model_sha256": metadata["sha256"],
            "ptq": ptq,
            "aggregates": {
                f"w{bits}_{name}": result
                for (bits, name), result in aggregates.items()
            },
        },
    )


if __name__ == "__main__":
    main(SPEC, run, __file__)
