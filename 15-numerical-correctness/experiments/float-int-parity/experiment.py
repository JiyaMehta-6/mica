"""Float versus fake-quantised forward passes on the reference CNN.

The model is calibrated on one synthetic image set and evaluated on another.
Every layer input is quantised and dequantised, and weights are quantised and
dequantised. The experiment reports per-layer error, final-logit error, task
agreement and the cost of an actual integer dense layer.

Fake quantisation keeps float arithmetic, so this measures numerical error, not
integer-kernel performance. The integer dense path is separate and explicitly
checks int32 accumulation overflow.
"""

from __future__ import annotations

import numpy as np

from mica.datasets import make_synthetic_images
from mica.experiment import ExperimentSpec, RunOutput, main
from mica.metrics import accuracy
from mica.numerics import quantization_parity
from mica.plotting import plot_bars, plot_histogram
from mica.quantization import integer_dense_forward, quantization_error
from mica.reference_models import load_reference_model

SPEC = ExperimentSpec(
    domain="15-numerical-correctness",
    slug="float-int-parity",
    title="Float versus int8 fake-quantised forward pass",
    description=(
        "Calibrate the reference CNN on synthetic images, compare float and "
        "int8-dequantised outputs layer by layer, and measure a true integer "
        "dense layer separately."
    ),
    kind="desktop",
    default_seed=2026,
)


def run(context):
    config = context.config
    bits = int(config.get("bits", 8))
    per_channel = bool(config.get("per_channel_weights", False))
    calibration_per_class = int(config.get("calibration_per_class", 120))
    evaluation_per_class = int(config.get("evaluation_per_class", 150))
    noise = float(config.get("data_noise", 0.15))
    calibration_seed = int(config.get("calibration_seed", 7))
    evaluation_seed = int(config.get("evaluation_seed", 99))

    model, metadata = load_reference_model(config.get("model", "image-tiny-cnn"))
    calibration_x, _ = make_synthetic_images(
        calibration_per_class, noise=noise, seed=calibration_seed
    )
    evaluation_x, evaluation_y = make_synthetic_images(
        evaluation_per_class, noise=noise, seed=evaluation_seed
    )
    # The image generator returns (n, 8, 8); the model expects a channel axis.
    calibration_x = calibration_x[:, None, :, :]
    evaluation_x = evaluation_x[:, None, :, :]

    parity = quantization_parity(
        model,
        calibration_x,
        evaluation_x,
        bits=bits,
        per_channel_weights=per_channel,
    )
    float_logits = parity["float_logits"]
    quantized_logits = parity["quantized_logits"]
    float_pred = np.argmax(float_logits, axis=1)
    quant_pred = np.argmax(quantized_logits, axis=1)
    float_accuracy = accuracy(float_pred, evaluation_y)
    quant_accuracy = accuracy(quant_pred, evaluation_y)

    # True integer arithmetic for the classifier only. The pooled features and
    # the classifier weights are quantised with one activation scale and
    # per-output-channel weight scales.
    pooled = np.asarray(evaluation_x, dtype=np.float32)
    for layer in model.layers[:-1]:
        pooled = layer.forward(pooled)
    classifier = model.layers[-1]
    float_classifier = classifier.forward(pooled)
    integer = integer_dense_forward(
        pooled,
        classifier.params["weight"],
        classifier.params["bias"],
    )
    integer_error = quantization_error(float_classifier, integer["output"])
    integer_agreement = float(
        np.mean(
            np.argmax(float_classifier, axis=1)
            == np.argmax(integer["output"], axis=1)
        )
    )

    layer_rows = [
        {"kind": "layer", **record} for record in parity["layer_records"]
    ]
    integer_row = {
        "kind": "integer_dense",
        "layer_index": len(model.layers) - 1,
        "layer": f"{classifier.name} (integer)",
        "output_shape": list(float_classifier.shape),
        "mae": integer_error["mae"],
        "rmse": integer_error["rmse"],
        "max_abs": integer_error["max_abs"],
        "relative_rmse": integer_error["relative_rmse"],
        "snr_db": integer_error["snr_db"],
        "cosine_similarity": integer_error["cosine_similarity"],
        "input_min": float(np.min(pooled)),
        "input_max": float(np.max(pooled)),
        "activation_scale": integer["activation_scale"],
    }

    layer_labels = [record["layer"] for record in parity["layer_records"]]
    figure_layers = plot_bars(
        layer_labels,
        [record["max_abs"] for record in parity["layer_records"]],
        context.figure_path("layer-max-abs-error.png"),
        title="Maximum absolute error per layer",
        ylabel="max |quantized − float|",
    )
    figure_logits = plot_histogram(
        (quantized_logits - float_logits).ravel(),
        context.figure_path("logit-error-histogram.png"),
        title="Final-logit error histogram",
        xlabel="quantized − float",
        bins=40,
        vline=0.0,
    )

    worst_layer = max(
        parity["layer_records"], key=lambda record: record["relative_rmse"]
    )
    logit_error = parity["logit_error"]
    metrics = {
        "model": {
            "value": config.get("model", "image-tiny-cnn"),
            "unit": "",
            "direction": "neutral",
        },
        "model_parameters": {
            "value": metadata.get("parameters"),
            "unit": "parameters",
            "direction": "neutral",
        },
        "bits": {"value": bits, "unit": "bits", "direction": "neutral"},
        "calibration_samples": {
            "value": int(len(calibration_x)),
            "unit": "samples",
            "direction": "neutral",
        },
        "evaluation_samples": {
            "value": int(len(evaluation_x)),
            "unit": "samples",
            "direction": "neutral",
        },
        "float_accuracy": {
            "value": float_accuracy,
            "unit": "fraction",
            "direction": "higher",
        },
        "quantized_accuracy": {
            "value": quant_accuracy,
            "unit": "fraction",
            "direction": "higher",
        },
        "accuracy_drop": {
            "value": float_accuracy - quant_accuracy,
            "unit": "fraction",
            "direction": "lower",
        },
        "logit_agreement": {
            "value": parity["logit_agreement"],
            "unit": "fraction",
            "direction": "higher",
        },
        "final_logit_max_abs": {
            "value": logit_error["max_abs"],
            "unit": "logits",
            "direction": "lower",
        },
        "final_logit_relative_rmse": {
            "value": logit_error["relative_rmse"],
            "unit": "fraction",
            "direction": "lower",
        },
        "final_logit_snr_db": {
            "value": logit_error["snr_db"],
            "unit": "dB",
            "direction": "higher",
        },
        "worst_layer_relative_rmse": {
            "value": worst_layer["relative_rmse"],
            "unit": "fraction",
            "direction": "lower",
        },
        "worst_layer": {
            "value": worst_layer["layer"],
            "unit": "",
            "direction": "neutral",
        },
        "integer_dense_max_abs": {
            "value": integer_error["max_abs"],
            "unit": "logits",
            "direction": "lower",
        },
        "integer_dense_relative_rmse": {
            "value": integer_error["relative_rmse"],
            "unit": "fraction",
            "direction": "lower",
        },
        "integer_dense_agreement": {
            "value": integer_agreement,
            "unit": "fraction",
            "direction": "higher",
        },
        "layers": {
            "value": len(parity["layer_records"]),
            "unit": "layers",
            "direction": "neutral",
        },
    }

    notes = [
        "The reference CNN is the committed image-tiny-cnn model; calibration and evaluation images are freshly generated synthetic patterns, not the training split.",
        "Calibration uses 360 images from seed 7 and evaluation 450 images from seed 99; both use the same generator and 0.15 pixel noise.",
        "Fake quantisation quantises then dequantises weights and every layer input, but keeps float arithmetic. It is not an integer-kernel latency measurement.",
        "Activation scales are per-tensor symmetric; weights use a single per-tensor scale unless per_channel_weights is enabled.",
        "The integer dense row uses int32 accumulation and per-output-channel weight scales with one global activation scale; it is a separate arithmetic path, not the same fake-quantised graph.",
        "Task accuracy on synthetic patterns is not evidence of deployment accuracy on real images.",
        "The quantisation error is expected to grow layer by layer, but a trained model can tolerate substantial logit error without changing the argmax.",
        "No overflow occurred in the integer dense path for this model; overflow detection is exercised in a dedicated unit test and the rounding-saturation experiment.",
    ]

    return RunOutput(
        metrics=metrics,
        measurements=layer_rows + [integer_row],
        artifacts=[figure_layers, figure_logits],
        notes=notes,
        config={
            "bits": bits,
            "per_channel_weights": per_channel,
            "calibration_samples": int(len(calibration_x)),
            "evaluation_samples": int(len(evaluation_x)),
            "data_noise": noise,
        },
    )


if __name__ == "__main__":
    main(SPEC, run, __file__)
