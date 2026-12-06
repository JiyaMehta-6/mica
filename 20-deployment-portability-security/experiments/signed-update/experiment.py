"""Digest, signature and anti-rollback checks for a model update.

A model package is signed with HMAC-SHA256 over its canonical manifest. The
verification pipeline runs four checks in order:

1. payload size matches the manifest;
2. SHA-256 of the payload matches the manifest digest;
3. the HMAC signature over the manifest matches;
4. the package version is greater than the device's anti-rollback counter.

Ten cases are then built: one valid update and nine invalid variants covering a
flipped payload byte, truncation, a corrupted signature, the wrong key, replay,
downgrade, and tampering with the version, shape, digest or an extra manifest
field. Every invalid case must be rejected, and the valid case accepted.

The shared demo key is stored in the config and is *not* secret. HMAC is
symmetric; a production device would hold a public key and verify an Ed25519 or
ECDSA signature. This is a `desktop` experiment about mechanisms and failure
modes, not a production secure-boot design.
"""

from __future__ import annotations

import json
import time
from copy import deepcopy

from mica.deployment import (
    build_package,
    canonical_manifest_bytes,
    package_bytes,
    sha256_hex,
    sign_manifest,
    tamper_byte,
    verify_update,
)
from mica.experiment import ExperimentSpec, RunOutput, main
from mica.plotting import plot_grouped_bars
from mica.reference_models import load_reference_model

SPEC = ExperimentSpec(
    domain="20-deployment-portability-security",
    slug="signed-update",
    title="Signed model update: digest, HMAC and anti-rollback",
    description=(
        "Sign a package manifest with HMAC-SHA256 and test ten valid and "
        "tampered update cases through size, digest, signature and version "
        "checks."
    ),
    kind="desktop",
    default_seed=2026,
)


def _flip_hex(hex_digest: str) -> str:
    replacement = "1" if hex_digest[-1] == "0" else "0"
    return hex_digest[:-1] + replacement


def run(context):
    config = context.config
    model, _ = load_reference_model(config.get("model", "image-tiny-cnn"))
    current_version = int(config.get("current_version", 3))
    new_version = int(config.get("new_version", current_version + 1))
    key = str(config.get("signing_key", "")).encode("utf-8")
    wrong_key = str(config.get("wrong_key", "wrong")).encode("utf-8")
    repeats = int(config.get("timing_repeats", 500))
    if not key:
        raise ValueError("signing_key must be non-empty")
    if new_version <= current_version:
        raise ValueError("new_version must be greater than current_version")
    if repeats < 1:
        raise ValueError("timing_repeats must be >= 1")

    blob, manifest = build_package(
        model, name="image-tiny-cnn", version=new_version
    )
    signature = sign_manifest(key, manifest)
    package = package_bytes(manifest, blob)

    # A correctly signed package whose version is not newer (replay/downgrade).
    replay_manifest = deepcopy(manifest)
    replay_manifest["version"] = current_version
    replay_signature = sign_manifest(key, replay_manifest)

    downgrade_manifest = deepcopy(manifest)
    downgrade_manifest["version"] = current_version - 1
    downgrade_signature = sign_manifest(key, downgrade_manifest)

    version_tamper = deepcopy(manifest)
    version_tamper["version"] = new_version + 1

    shape_tamper = deepcopy(manifest)
    shape_tamper["output_shape"][0] = int(shape_tamper["output_shape"][0]) + 1

    extra_field_tamper = deepcopy(manifest)
    extra_field_tamper["note"] = "unsigned"

    digest_tamper = deepcopy(manifest)
    digest_tamper["model_sha256"] = "0" * 64

    cases = [
        {
            "case": "valid_update",
            "blob": blob,
            "manifest": manifest,
            "signature": signature,
            "expected": True,
        },
        {
            "case": "payload_byte_flip",
            "blob": tamper_byte(blob, len(blob) // 2),
            "manifest": manifest,
            "signature": signature,
            "expected": False,
        },
        {
            "case": "payload_truncated",
            "blob": blob[:-8],
            "manifest": manifest,
            "signature": signature,
            "expected": False,
        },
        {
            "case": "signature_flip",
            "blob": blob,
            "manifest": manifest,
            "signature": _flip_hex(signature),
            "expected": False,
        },
        {
            "case": "wrong_key",
            "blob": blob,
            "manifest": manifest,
            "signature": sign_manifest(wrong_key, manifest),
            "expected": False,
        },
        {
            "case": "version_replay",
            "blob": blob,
            "manifest": replay_manifest,
            "signature": replay_signature,
            "expected": False,
        },
        {
            "case": "version_downgrade",
            "blob": blob,
            "manifest": downgrade_manifest,
            "signature": downgrade_signature,
            "expected": False,
        },
        {
            "case": "version_field_tamper",
            "blob": blob,
            "manifest": version_tamper,
            "signature": signature,
            "expected": False,
        },
        {
            "case": "shape_field_tamper",
            "blob": blob,
            "manifest": shape_tamper,
            "signature": signature,
            "expected": False,
        },
        {
            "case": "extra_field_tamper",
            "blob": blob,
            "manifest": extra_field_tamper,
            "signature": signature,
            "expected": False,
        },
        {
            "case": "digest_field_tamper",
            "blob": blob,
            "manifest": digest_tamper,
            "signature": signature,
            "expected": False,
        },
    ]

    rows = []
    for case in cases:
        result = verify_update(
            case["blob"],
            case["manifest"],
            case["signature"],
            key,
            current_version=current_version,
        )
        checks = result["checks"]
        accepted = bool(result["accepted"])
        rows.append(
            {
                "kind": "update_case",
                "case": case["case"],
                "expected_accepted": int(case["expected"]),
                "accepted": int(accepted),
                "size_ok": int(checks["size_ok"]),
                "digest_ok": int(checks["digest_ok"]),
                "signature_ok": int(checks["signature_ok"]),
                "version_ok": int(checks["version_ok"]),
                "rejection_reason": result["reason"] or "accepted",
            }
        )

    invalid_rows = [row for row in rows if row["expected_accepted"] == 0]
    rejected_invalid = sum(
        1 for row in invalid_rows if row["accepted"] == 0
    )
    valid_rows = [row for row in rows if row["expected_accepted"] == 1]
    valid_accepted = sum(1 for row in valid_rows if row["accepted"] == 1)

    start = time.perf_counter_ns()
    for _ in range(repeats):
        sha256_hex(package)
    hash_seconds = (time.perf_counter_ns() - start) / 1e9
    hash_mean_us = hash_seconds / repeats * 1e6
    hash_mbps = (len(package) * repeats / hash_seconds) / (1024 * 1024)

    start = time.perf_counter_ns()
    for _ in range(repeats):
        verify_update(blob, manifest, signature, key, current_version=current_version)
    verify_mean_us = (time.perf_counter_ns() - start) / 1e9 / repeats * 1e6

    labels = [row["case"] for row in rows]
    figure = plot_grouped_bars(
        labels,
        {
            "digest check": [row["digest_ok"] for row in rows],
            "signature check": [row["signature_ok"] for row in rows],
            "version check": [row["version_ok"] for row in rows],
            "accepted": [row["accepted"] for row in rows],
        },
        context.figure_path("update-check-outcomes.png"),
        title="Which checks pass for each update case",
        ylabel="pass (1) / fail (0)",
    )

    signed_path = context.artifact_path("signed-manifest.json")
    signed_path.write_text(
        json.dumps(
            {
                "manifest": manifest,
                "signature_hmac_sha256": signature,
                "manifest_sha256": sha256_hex(canonical_manifest_bytes(manifest)),
                "package_sha256": sha256_hex(package),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    metrics = {
        "current_device_version": {
            "value": current_version,
            "unit": "version",
            "direction": "neutral",
        },
        "new_version": {
            "value": new_version,
            "unit": "version",
            "direction": "neutral",
        },
        "signature_algorithm": {
            "value": "HMAC-SHA256",
            "unit": "",
            "direction": "neutral",
        },
        "key_bits": {"value": 256, "unit": "bits", "direction": "neutral"},
        "package_bytes": {
            "value": len(package),
            "unit": "bytes",
            "direction": "lower",
        },
        "cases": {
            "value": len(rows),
            "unit": "cases",
            "direction": "neutral",
        },
        "invalid_cases": {
            "value": len(invalid_rows),
            "unit": "cases",
            "direction": "neutral",
        },
        "invalid_rejected": {
            "value": rejected_invalid,
            "unit": "cases",
            "direction": "higher",
        },
        "invalid_rejection_rate": {
            "value": rejected_invalid / max(len(invalid_rows), 1),
            "unit": "fraction",
            "direction": "higher",
        },
        "valid_accepted": {
            "value": valid_accepted,
            "unit": "cases",
            "direction": "higher",
        },
        "sha256_us": {
            "value": hash_mean_us,
            "unit": "us",
            "direction": "lower",
        },
        "sha256_mbps": {
            "value": hash_mbps,
            "unit": "MiB/s",
            "direction": "higher",
        },
        "verify_us": {
            "value": verify_mean_us,
            "unit": "us",
            "direction": "lower",
        },
        "timing_repeats": {
            "value": repeats,
            "unit": "repeats",
            "direction": "neutral",
        },
    }

    notes = [
        "The signed message is the canonical JSON manifest (sorted keys, compact separators); the payload digest is a field inside that manifest, so both metadata and payload are covered.",
        "Verification order is size, digest, signature, version. The first failing check is reported as the rejection reason.",
        "The signature is HMAC-SHA256 with a shared demo key from config.json. HMAC is symmetric and this key is not secret, so a production design must use a public-key signature instead.",
        "version_replay and version_downgrade are correctly signed packages with stale versions; they fail only the anti-rollback check.",
        "version_field_tamper, shape_field_tamper and extra_field_tamper leave the payload intact but change the canonical manifest, so the signature fails.",
        "digest_field_tamper changes the manifest digest to all zeros; the digest check fails before the signature check is reached.",
        "The timing loop hashes and verifies a package of a few kilobytes on a desktop CPU. It is not a microcontroller timing measurement and is dominated by Python call overhead at this size.",
        "The anti-rollback counter assumes a trusted monotonic version store. Rollback of the counter itself (physical attack) is out of scope.",
        "No key rotation, key revocation, secure element, boot ROM verification or public-key infrastructure is modelled.",
        "This is a desktop experiment.",
    ]

    return RunOutput(
        metrics=metrics,
        measurements=rows,
        artifacts=[figure, signed_path],
        notes=notes,
        config={
            "current_version": current_version,
            "new_version": new_version,
            "cases": len(rows),
            "timing_repeats": repeats,
        },
    )


if __name__ == "__main__":
    main(SPEC, run, __file__)
