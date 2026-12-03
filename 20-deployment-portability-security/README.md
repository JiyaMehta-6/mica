# 20 — Deployment, Portability & Security

## Scope

Getting a tested model onto a device safely: TFLite Micro, CMSIS-NN and ESP-NN
integration, cross-platform builds, model/firmware versioning, OTA updates,
firmware integrity, secure boot concepts, signed updates and rollback.

## Questions

- What must a deployment package contain for a build to be reproducible?
- How are model and firmware versions tied together and checked at boot?
- Does an update verify integrity before activation?
- What happens if an update is interrupted or incompatible?
- How is rollback performed without bricking the device?

## Planned experiments

| Experiment | Purpose | Kind |
|---|---|---|
| `model-packaging` | Versioned package with manifest, digests, shapes and compatibility metadata | Desktop |
| `signed-update` | SHA-256 + HMAC update verification and tamper tests; educational, not a production PKI | Desktop |
| `rollback` | A/B slot state machine with power-loss simulation and recovery | Desktop (simulation) |
| `tflm-port` | Minimal TFLM inference firmware with arena sizing and version checks | Phase 3 hardware |
| `portable-build` | CMake cross-build for Cortex-M and host tests of shared C code | Phase 3 |

## Measurement notes

Security experiments demonstrate mechanisms and failure modes; they are not a
security certification. Cryptographic examples use standard primitives with
documented parameters and clearly state key-management limitations. Hardware
builds record the exact SDK, compiler and board.

## Status

**Planned.** Scope documented; implementation follows the foundation release.
