# Versioned Model Package and Device Compatibility

## Objective

Turn the reference CNN into a deterministic deployment package with a
self-describing manifest, then check that package against seven device profiles.
The experiment separates three independent questions:

- Does the package fit in flash?
- Does its peak activation working set fit in RAM?
- Does the target support the operators and dtype it needs?

A device can pass one and fail another, so "it is a Cortex-M4" is not a
compatibility answer.

## Background

A deployable package is more than a weight file. A build system and a
bootloader both need to know:

- which weights these are, and that they arrived intact (a digest);
- the input/output shapes and dtype, so buffers are allocated correctly;
- the operator set and parameter count, so the runtime can accept or reject it;
- the flash and RAM it will consume, so a board can reject it before flashing.

The package here is a canonical JSON manifest followed by a deterministic
little-endian float32 parameter stream. Sorting array names and fixing the byte
order means identical weights always produce identical bytes and the same
SHA-256 digest.

## Method

| Item | Value |
|---|---|
| Model | `image-tiny-cnn`, 1,299 parameters, 21,619 MACs |
| Package version | 3 |
| Dtype | float32 |
| Parameter encoding | sorted names, rank, shape, little-endian float32 |
| Device profiles | 3 compatible, 4 rejected |
| Tamper trials | 64 random single-byte flips |
| Seed | 2026 |

Device profiles declare total flash/RAM, reserved flash/RAM for firmware and
RTOS, supported operators and supported dtypes. Reserved space is subtracted
before the budget check. Activation RAM uses the sequential-liveness estimate
from `mica.memory`: the maximum of input-plus-output bytes at each layer,
excluding allocator metadata and operator workspaces.

## How to run

```bash
python -m mica run deployment-portability-security --experiment model-packaging
```

Runtime is under a second. Outputs `results/latest.json`, `results/metrics.csv`,
`results/artifacts/manifest.json`, `results/artifacts/package.mpk` and one
figure.

## Results

Measured 2026-12-06, run `20261206T144313Z-3c396aac`, desktop, Python 3.14.7,
NumPy 2.5.5.

| Quantity | Value |
|---|---:|
| Raw parameter bytes | 5,196 |
| Encoded model payload | 5,355 |
| Canonical manifest | 376 |
| Package on disk | 5,732 |
| Estimated peak activation RAM | 2,304 |
| Operators | 4 |
| SHA-256 (payload) | `ce7d20ef11c27bb4…` |

| Device profile | Flash used | RAM used | Result |
|---|---:|---:|---|
| nRF52840 Nano 33 | 1.46% | 2.34% | Compatible |
| ESP32-S3 DevKit | 0.09% | 0.88% | Compatible |
| RP2040 Pico | 0.55% | 2.68% | Compatible |
| STM32F030F4 (16 KB flash, 4 KB RAM) | 139.9% | 112.5% | **Rejected: flash, RAM** |
| Cortex-M0 without `MEAN` | 2.19% | 7.03% | **Rejected: operators** |
| int8-only accelerator | 0.18% | 0.59% | **Rejected: dtype** |
| RAM-starved MCU (2 KB free) | 4.37% | 112.5% | **Rejected: RAM** |

Tamper sweep: **64 / 64** single-byte flips changed the payload digest, and the
serialise/decode round trip reproduced every parameter exactly.

Observations:

- **The model is tiny relative to any real board.** At 5.7 KB it uses under 3%
  of the available budget on the three compatible devices. The packaging
  problem here is metadata and correctness, not capacity.
- **The 16 KB part fails two checks at once.** Its package needs 5,731 bytes of
  flash and 2,304 bytes of RAM; it has 4,096 and 2,048 free. A smaller reserved
  area would not save it — the model simply does not fit.
- **Budget and capability are independent.** The operator-limited and int8-only
  boards have megabytes of flash and RAM but cannot execute this package. A
  runtime that skips an operator registry will fail at load time, not at compile
  time.
- **The reserved area dominates small-board budgets.** The compatible
  nRF52840 profile reserves 640 of 1,024 KB for firmware and 160 of 256 KB for
  RAM. Those assumptions are the difference between "fits" and "does not"; the
  model is only 5.7 KB.
- **The manifest is 6.6% of the package.** At this model size the metadata is a
  meaningful fraction; for a 1 MB model it would be negligible.
- **A digest detects corruption, not forgery.** Every random byte flip changes
  the SHA-256, but an attacker who replaces both payload and digest produces a
  consistent package. The signed-update experiment covers that gap.
- **Deterministic encoding is testable.** A decode/encode round trip reproduces
  all 1,299 parameters, so the package is not a one-way blob.

## Limitations

- **Estimated memory, not a linker map.** Peak activation RAM is a sequential
  liveness model and excludes allocator metadata, im2col buffers and operator
  workspaces. Real RAM use is higher.
- Reserved flash/RAM for firmware, bootloader and RTOS are declared assumptions
  per profile, not measurements.
- The operator map covers four names. Real TFLM/CMSIS-NN registries are larger
  and version-dependent.
- **No actual deployment.** No cross-compilation, TFLite conversion, linker map
  or on-device load. Compatibility is a metadata check.
- The int8-only profile rejects a float32 package; no quantised package was
  built for it.
- The digest is unkeyed. This experiment proves integrity against accidental
  corruption only.
- Seven hand-written profiles do not cover the space of real boards.
- Desktop only.

## References

1. TensorFlow Lite for Microcontrollers, *Model conversion and operator
   compatibility* (TFLM documentation).
2. Arm, *CMSIS-NN* operator documentation.
3. MICA [`src/mica/deployment.py`](../../../src/mica/deployment.py) (encoding,
   manifest and device checks).
4. MICA [`src/mica/memory.py`](../../../src/mica/memory.py) (activation
   accounting assumptions).
5. MICA
   [`20-deployment-portability-security/experiments/signed-update`](../signed-update/)
   (authenticity, not just integrity).
