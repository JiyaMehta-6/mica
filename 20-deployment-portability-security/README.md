# 20 — Deployment, Portability & Security

## Scope

Getting a tested model onto a device safely. This domain covers the packaging
and update mechanics that make a deployment reproducible and recoverable:

- a versioned package with a manifest, digest, shapes, operators and size
  budgets;
- SHA-256 plus HMAC-SHA256 verification and an anti-rollback version gate;
- a Merkle tree over firmware blocks for tamper localisation and logarithmic
  inclusion proofs;
- an A/B slot state machine that survives power loss, failed trial boots and
  repeated bad updates.

All four are `desktop` experiments. They exercise software state machines and
standard-library cryptography; they are not a secure-boot certification and do
not run on a board. TFLM/CMSIS-NN ports and cross-builds remain hardware-phase
work.

## Questions

- What must a deployment package contain for a build to be reproducible?
- Does a package fit a target's flash, RAM, operator and dtype constraints, and
  which constraint actually rejects it?
- Does an update verify integrity and authenticity before activation, and which
  stage catches which attack?
- What happens if an update is interrupted, fails its self-test, or is replayed?
- Can a verifier identify *which* block of a firmware image changed, and what
  does that localisation cost?
- How is rollback performed without bricking the device, and can a later update
  still succeed?

## Experiments

| Experiment | Purpose | Kind | Status |
|---|---|---|---|
| [`model-packaging`](experiments/model-packaging/) | Versioned manifest, deterministic payload, digest, device compatibility | Desktop | Implemented |
| [`signed-update`](experiments/signed-update/) | Size/digest/HMAC/version gate across 11 valid and tampered cases | Desktop | Implemented |
| [`merkle-attestation`](experiments/merkle-attestation/) | Merkle proofs and tamper localisation over chunked firmware, compared with a flat digest | Desktop | Implemented |
| [`rollback`](experiments/rollback/) | A/B slot rollback under power loss, failed self-tests and repeated bad updates | Desktop | Implemented |

Shared helpers live in
[`src/mica/deployment.py`](../../src/mica/deployment.py): deterministic array
encoding, canonical manifests, SHA-256, HMAC-SHA256 with constant-time
comparison, device budget checks, an ordered update-verification gate and the
`ABUpdater` state machine. Merkle-tree construction, proofs and audits live in
[`src/mica/attestation.py`](../../src/mica/attestation.py).

## Measured summary

Run on 2026-12-06, Python 3.14.7, NumPy 2.5.5, all `desktop`.

**Model packaging** (`20261206T144313Z-3c396aac`): the reference model becomes a
**5,732-byte** package — 5,355 bytes of payload, 376 bytes of manifest — with a
**2,304-byte** peak activation estimate and four operators. Three of seven
device profiles are compatible. The 16 KB STM32 profile fails both flash
(139.9% of available) and RAM (112.5%); a Cortex-M0 without `MEAN` fails only
the operator check, an int8-only accelerator fails only the dtype check, and a
2 KB-free board fails only RAM. All **64 / 64** random single-byte tamper trials
changed the digest, and the encode/decode round trip reproduced every parameter.

**Signed update** (`20261206T144026Z-2dc63c2c`): one valid package is accepted
and **10 / 10** invalid variants are rejected. Truncation is caught by the size
check, a payload flip and a zeroed digest field by the digest, a bad signature,
wrong key and metadata tampering by HMAC, and replay/downgrade by the version
gate. SHA-256 takes 11.8 µs and full verification 25.3 µs on the desktop for a
5,732-byte package, or 463.3 MiB/s of hashing.

**Rollback** (`20261206T144055Z-3ba12ac2`): across six scenarios and 22 trials,
the **bootable fraction is 1.000** and **0 trials brick**. Power loss after any
of 0–8 written chunks leaves a bootable device; a failed self-test rolls back to
the golden slot; two interrupted confirmations retire the new image; five
consecutive bad updates still end on the golden version 1; and a later good
update confirms version 3.

**Merkle attestation** (`20261207T103148Z-0559c337`): 144 single-byte tamper
trials across 4 KB, 16 KB and 64 KB images are all rejected by the inclusion
proof and exactly localised by the leaf audit. A flat SHA-256 digest also
detects all 144 changes but localises **0 / 144**. A 64-block image uses a
192-byte, 6-sibling proof to verify one block — 1.17% of the image — and
verification is roughly flat at 12–19 µs while full-image hashing grows from
9.6 µs to 133 µs. The largest tree (256 blocks) builds in 1,134 µs.

## What the experiments establish

- A deployment package should be self-describing. Digest, shapes, dtype,
  operator set and size budgets let a board reject an incompatible package
  before flashing, independently of any one budget.
- Flash/RAM capacity and runtime capability are separate gates. A board with
  megabytes free can still be unable to execute the model.
- Integrity, authenticity and freshness are three different checks. A digest
  catches corruption, a keyed signature catches forgery, and a monotonic counter
  catches replay. Each is necessary; none substitutes for the others.
- A signature must cover metadata, not only the payload, or version, shape and
  extra-field attacks pass.
- An A/B bootloader that never overwrites the confirmed slot is bootable under
  every interruption tested. A trial-attempt limit turns power-loss streaks into
  a deterministic rollback.
- Rollback can still make progress: after a failed update, a later valid update
  confirms normally.
- Bootability alone is not enough: the final slot and version distinguish a
  device that recovered from one that is stuck on the old image.
- Detection and localisation are different guarantees. A flat digest says that
  something changed; a Merkle audit says which block, for a logarithmic-size
  proof and a stored tree.
- A Merkle root is only as trustworthy as its storage. Without a signature or
  immutable boot ROM, an attacker can replace the root with the data.

## Important limits

- **No hardware.** No cross-compilation, TFLite conversion, linker map, flash
  write, boot ROM or board was used. Budgets are metadata plus an activation
  model; boot states are a state machine.
- Activation RAM is a sequential-liveness estimate, excluding allocator
  metadata and operator workspaces. Reserved firmware/RAM per profile are
  declared assumptions.
- The operator map covers four names; real runtimes have larger, versioned
  registries.
- HMAC uses a shared demo key and is not a production update scheme. A real
  device needs public-key verification, key provisioning, rotation and
  revocation.
- No secure element, boot ROM verification, certificate chain or protection
  against physical counter rollback, fault injection or side channels.
- The rollback simulation ignores flash erase/program timing and wear, metadata
  double-buffering and partial-sector corruption.
- The tamper and update case sets are curated, not exhaustive fuzzing.
- The Merkle experiment hashes deterministic pseudo-random bytes, not compiled
  firmware, and the root is assumed to be provisioned securely. Its timings are
  desktop `hashlib` calls, not MCU or hardware-SHA costs.
- Desktop only.

## Status

**Implemented (desktop).** Four experiments with committed results, figures,
artifacts and regression tests. The `tflm-port` and `portable-build`
experiments remain planned for the hardware phase, where a real SDK, compiler
and board can be recorded.
