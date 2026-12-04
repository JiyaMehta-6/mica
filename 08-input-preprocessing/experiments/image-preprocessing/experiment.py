"""Compare image preprocessing pipelines on a fixed reference model.

Native 8x8 synthetic images are upsampled to 32x32 to represent a higher
resolution capture, then brought back to the model's 8x8 input with four
pipelines:

- bilinear resize (the expected path),
- nearest-neighbour resize (cheaper, aliased),
- centred crop without resampling (wrong field of view),
- bilinear resize followed by fixed int8 input quantisation.

Every pipeline is scored with the same weights and the same labels. The native
8x8 images are the reference for input error, logits and predictions.

The upsampling step is synthetic and lossless in information: it isolates the
downsampling and quantisation behaviour. It does not represent a real camera.
"""

from __future__ import annotations

import numpy as np

from mica.datasets import make_synthetic_images
from mica.experiment import ExperimentSpec, RunOutput, main
from mica.plotting import plot_bars
from mica.preprocessing import center_crop, resize_bilinear, resize_nearest
from mica.quantization import QuantParams
from mica.reference_models import load_reference_model

SPEC = ExperimentSpec(
    domain="08-input-preprocessing",
    slug="image-preprocessing",
    title="Image resize and int8 pipeline parity",
    description=(
        "Upsample synthetic images, downsample with bilinear, nearest and crop "
        "paths, quantise to int8, and compare accuracy and logits."
    ),
    kind="desktop",
    default_seed=2026,
)


def _accuracy(logits: np.ndarray, labels: np.ndarray) -> float:
    return float(np.mean(np.argmax(logits, axis=1) == labels))


def _resize_all(images: np.ndarray, function, size: tuple[int, int]) -> np.ndarray:
    return np.stack([function(image, size) for image in images], axis=0)


def run(context):
    config = context.config
    eval_seed = int(config.get("eval_seed", 777))
    eval_per_class = int(config.get("eval_per_class", 40))
    capture = int(config.get("capture_size", 32))
    target = int(config.get("target_size", 8))
    int8_scale = float(config.get("int8_scale", 1.0 / 255.0))

    images, labels = make_synthetic_images(
        n_per_class=eval_per_class,
        image_shape=(target, target),
        n_classes=3,
        seed=eval_seed,
    )
    model, metadata = load_reference_model("image-tiny-cnn")

    captured = _resize_all(images, resize_bilinear, (capture, capture))
    bilinear = _resize_all(captured, resize_bilinear, (target, target))
    nearest = _resize_all(captured, resize_nearest, (target, target))
    cropped = _resize_all(captured, center_crop, (target, target))

    input_params = QuantParams(scale=int8_scale, zero_point=-128)
    bilinear_int8 = input_params.dequantize(
        input_params.quantize(bilinear)
    ).astype(np.float32)

    pipelines = [
        ("native_float", images, "original 8x8 input"),
        ("bilinear_float", bilinear, "bilinear 32->8"),
        ("nearest_float", nearest, "nearest 32->8"),
        ("center_crop_float", cropped, "centered 8x8 crop"),
        ("bilinear_int8", bilinear_int8, "bilinear 32->8, int8 input"),
    ]

    native_logits = model.forward(images[:, None, :, :], cache=False)
    rows = []
    for name, pipeline_images, description in pipelines:
        logits = model.forward(
            pipeline_images.astype(np.float32)[:, None, :, :], cache=False
        )
        difference = pipeline_images.astype(np.float64) - images.astype(np.float64)
        rows.append(
            {
                "pipeline": name,
                "description": description,
                "accuracy": _accuracy(logits, labels),
                "logit_max_abs_diff_vs_native": float(
                    np.max(np.abs(logits - native_logits))
                ),
                "prediction_agreement_vs_native": float(
                    np.mean(
                        np.argmax(logits, axis=1)
                        == np.argmax(native_logits, axis=1)
                    )
                ),
                "input_rmse_vs_native": float(
                    np.sqrt(np.mean(difference * difference))
                ),
                "input_max_abs_error_vs_native": float(
                    np.max(np.abs(difference))
                ),
            }
        )

    by_name = {row["pipeline"]: row for row in rows}
    accuracy_figure = plot_bars(
        [row["pipeline"] for row in rows],
        [row["accuracy"] for row in rows],
        context.figure_path("pipeline-accuracy.png"),
        title="Accuracy by image preprocessing pipeline (desktop)",
        ylabel="accuracy",
    )
    error_figure = plot_bars(
        [row["pipeline"] for row in rows],
        [row["input_rmse_vs_native"] for row in rows],
        context.figure_path("input-error.png"),
        title="Input RMSE relative to the native 8x8 image",
        ylabel="RMSE (pixel value)",
    )

    metrics = {
        "images": {
            "value": int(images.shape[0]),
            "unit": "images",
            "direction": "neutral",
        },
        "capture_size": {
            "value": capture,
            "unit": "pixels",
            "direction": "neutral",
        },
        "target_size": {
            "value": target,
            "unit": "pixels",
            "direction": "neutral",
        },
        "native_accuracy": {
            "value": by_name["native_float"]["accuracy"],
            "unit": "fraction",
            "direction": "higher",
        },
        "bilinear_accuracy": {
            "value": by_name["bilinear_float"]["accuracy"],
            "unit": "fraction",
            "direction": "higher",
        },
        "bilinear_input_rmse": {
            "value": by_name["bilinear_float"]["input_rmse_vs_native"],
            "unit": "pixel value",
            "direction": "lower",
        },
        "bilinear_logit_drift": {
            "value": by_name["bilinear_float"]["logit_max_abs_diff_vs_native"],
            "unit": "logit units",
            "direction": "lower",
        },
        "nearest_accuracy": {
            "value": by_name["nearest_float"]["accuracy"],
            "unit": "fraction",
            "direction": "higher",
        },
        "nearest_input_rmse": {
            "value": by_name["nearest_float"]["input_rmse_vs_native"],
            "unit": "pixel value",
            "direction": "lower",
        },
        "nearest_logit_drift": {
            "value": by_name["nearest_float"]["logit_max_abs_diff_vs_native"],
            "unit": "logit units",
            "direction": "lower",
        },
        "crop_accuracy": {
            "value": by_name["center_crop_float"]["accuracy"],
            "unit": "fraction",
            "direction": "higher",
        },
        "crop_input_rmse": {
            "value": by_name["center_crop_float"]["input_rmse_vs_native"],
            "unit": "pixel value",
            "direction": "lower",
        },
        "crop_logit_drift": {
            "value": by_name["center_crop_float"]["logit_max_abs_diff_vs_native"],
            "unit": "logit units",
            "direction": "lower",
        },
        "int8_accuracy": {
            "value": by_name["bilinear_int8"]["accuracy"],
            "unit": "fraction",
            "direction": "higher",
        },
        "int8_input_rmse": {
            "value": by_name["bilinear_int8"]["input_rmse_vs_native"],
            "unit": "pixel value",
            "direction": "lower",
        },
        "int8_logit_drift": {
            "value": by_name["bilinear_int8"]["logit_max_abs_diff_vs_native"],
            "unit": "logit units",
            "direction": "lower",
        },
        "int8_agreement": {
            "value": by_name["bilinear_int8"]["prediction_agreement_vs_native"],
            "unit": "fraction",
            "direction": "higher",
        },
        "pipelines": {
            "value": len(rows),
            "unit": "pipelines",
            "direction": "neutral",
        },
    }

    notes = [
        "Native 8x8 images are upsampled to 32x32 and then downsampled; the capture step is synthetic and adds no new information.",
        "Bilinear resize uses half-pixel centres and edge clamping; nearest-neighbour uses floor((dst + 0.5) * in / out).",
        "The centre crop keeps the middle 8x8 pixels of the 32x32 image without resampling, so it changes the field of view.",
        "The int8 path uses a fixed [0, 1] input mapping with scale 1/255 and zero point -128, not per-tensor calibration.",
        "All pipelines use the same reference CNN weights and the same evaluation labels; the native pipeline is the comparison baseline.",
        "Accuracy is on a synthetic 3-class generator, not a real camera or vision benchmark.",
        "NumPy float32 inference on a desktop; no camera driver, ISP, DMA or integer inference kernel is involved.",
    ]

    return RunOutput(
        metrics=metrics,
        measurements=rows,
        artifacts=[accuracy_figure, error_figure],
        notes=notes,
        config={
            "eval_seed": eval_seed,
            "eval_per_class": eval_per_class,
            "capture_size": capture,
            "target_size": target,
            "int8_scale": int8_scale,
            "reference_model_sha256": metadata["sha256"],
            "dataset": "synthetic-images",
        },
    )


if __name__ == "__main__":
    main(SPEC, run, __file__)
