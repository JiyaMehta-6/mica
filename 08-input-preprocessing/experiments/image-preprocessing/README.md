# Image Resize and int8 Pipeline Parity

## Objective

Compare four ways of producing the model's 8×8 input from a 32×32 capture:
bilinear resize, nearest-neighbour resize, a centred crop, and bilinear resize
followed by int8 input quantisation. The native 8×8 image is the reference for
input error, logits and predictions.

## Background

A camera rarely delivers exactly the tensor a model expects. The deployment
pipeline must resize, possibly crop, and often quantise before inference. Three
different failures are possible:

- **Resampling error**: the resized image is not the native image, even if the
  field of view is correct.
- **Field-of-view error**: a crop removes content the model needs.
- **Quantisation error**: the input is stored with fewer bits.

The experiment isolates them by starting from the native 8×8 image, upsampling it
to 32×32, and then applying each path. The upsampled capture contains no new
information, so any difference is introduced by the path back to 8×8. This is a
controlled probe, not a camera simulation.

Bilinear resize maps output centres to input coordinates with
`(dst + 0.5) · in / out − 0.5` and clamps at the edges. Nearest-neighbour uses
`floor((dst + 0.5) · in / out)`. The crop keeps the middle 8×8 pixels. The int8
path maps `[0, 1]` to `[-128, 127]` with scale `1/255` and zero point `-128`,
then dequantises to float for the model.

## Method

| Item | Value |
|---|---|
| Data | 120 synthetic images (40/class), seed 777 |
| Native size | 8×8 |
| Capture size | 32×32, bilinear upsample of native |
| Model | `image-tiny-cnn`, fixed weights |
| Pipelines | native, bilinear, nearest, centre crop, bilinear+int8 |
| int8 mapping | scale 1/255, zero point −128 |
| Seed | 2026 |

## How to run

```bash
python -m mica run input-preprocessing --experiment image-preprocessing
```

Runtime is a few seconds. Outputs `results/latest.json`, `results/metrics.csv`,
`results/figures/pipeline-accuracy.png` and `results/figures/input-error.png`.

## Results

Measured 2026-12-04, run `20261204T105941Z-dc0a7d2d`, desktop, Python 3.14.7,
NumPy 2.5.5.

| Pipeline | Accuracy | Prediction agreement | Max logit drift | Input RMSE | Input max error |
|---|---:|---:|---:|---:|---:|
| native 8×8 | 1.000 | 1.000 | 0.0 | 0.0 | 0.0 |
| bilinear 32→8 | 1.000 | 1.000 | 4.75 | 0.0757 | 0.156 |
| nearest 32→8 | 1.000 | 1.000 | 4.88 | 0.0877 | 0.234 |
| centre crop | 0.425 | 0.425 | 23.30 | 0.533 | 1.000 |
| bilinear + int8 | 1.000 | 1.000 | 4.76 | 0.0757 | 0.157 |

Observations:

- **Upsample-then-downsample does not recover the native image.** Bilinear
  resize leaves an input RMSE of 0.0757 even though the 32×32 capture came from
  the native image. Interpolation is not an inverse operation: the upsample
  smooths the image and the downsample averages the smoothed result. Logits move
  by up to 4.75, but all 120 predictions stay correct.
- **Nearest-neighbour is slightly worse on input error but not on decisions.**
  Its RMSE is 0.0877 versus 0.0757 and its maximum error 0.234 versus 0.156. The
  blocky sampling changes pixels more, yet the class patterns survive.
- **The centre crop is the catastrophic failure.** Accuracy falls to 0.425 and
  only 42.5% of predictions match the native pipeline. The input RMSE is 0.533
  and the maximum error is 1.0, because only the central 8×8 of the 32×32 image
  is kept and the rest of the field of view is discarded. A
  field-of-view error is far more damaging than interpolation choice.
- **int8 adds almost nothing on top of resize error.** The bilinear+int8 input
  RMSE is 0.07573 versus 0.07569 for bilinear float, and the logit drift changes
  from 4.754 to 4.763. The 8-bit step (about 0.002) is small compared with the
  resize error already present.
- **Accuracy hides logit drift.** Bilinear and int8 both keep 100% accuracy, but
  their logits differ from native by nearly five units. A downstream threshold
  or confidence calibration would see that difference even though the argmax
  does not.

## Limitations

- **Synthetic images and a synthetic capture step.** Upsampling 8×8 to 32×32
  adds no detail. A real camera has noise, blur, exposure and a different
  spatial-frequency content.
- **One model, one input size, three classes.** The reference CNN is tiny and
  trained on the same generator. The crop failure is real for this task but the
  exact accuracy is not a general result.
- No colour pipeline, Bayer demosaic, white balance, gamma or lens distortion.
- The int8 mapping is a fixed `[0, 1]` range, not a calibrated per-camera range.
- Inference is float32 NumPy; the int8 input is dequantised before the model.
- Resize timing is not measured. The experiment is about parity and accuracy,
  not throughput or memory traffic.

## References

1. Keys, *Cubic Convolution Interpolation for Digital Image Processing*, IEEE
   TASSP 1981 (interpolation conventions).
2. TensorFlow Lite for Microcontrollers, *Image preprocessing* and
   *Quantization* documentation.
3. MICA [`src/mica/preprocessing.py`](../../../src/mica/preprocessing.py)
   (resize, crop and affine round-trip).
4. MICA [`shared/synthetic-data`](../../../shared/synthetic-data/) (image
   generator).
