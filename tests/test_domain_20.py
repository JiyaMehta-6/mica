from __future__ import annotations

import json

import numpy as np
import pytest

from mica.attestation import MerkleTree, audit_report, verify_proof
from mica.deployment import (
    ABUpdater,
    build_package,
    canonical_manifest_bytes,
    check_device,
    decode_arrays,
    encode_arrays,
    hmac_sha256_hex,
    package_bytes,
    sha256_hex,
    sign_manifest,
    tamper_byte,
    verify_signature,
    verify_update,
)
from mica.paths import REPO_ROOT
from mica.reference_models import load_reference_model

DOMAIN = REPO_ROOT / "20-deployment-portability-security"
KEY = b"mica-demo-signing-key-not-secret"


def load_result(slug: str) -> dict:
    path = DOMAIN / "experiments" / slug / "results" / "latest.json"
    assert path.exists(), f"missing committed result: {path}"
    return json.loads(path.read_text(encoding="utf-8"))


def test_sha256_and_hmac_vectors() -> None:
    assert (
        sha256_hex(b"abc")
        == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )
    # RFC 4231 test case 2.
    assert (
        hmac_sha256_hex(b"Jefe", b"what do ya want for nothing?")
        == "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
    )
    manifest = {"what": "do ya want for nothing?"}
    signature = sign_manifest(b"Jefe", manifest)
    assert signature == sign_manifest(b"Jefe", dict(manifest))
    assert len(signature) == 64
    assert verify_signature(b"Jefe", manifest, signature)
    assert not verify_signature(b"Jefe", manifest, "00" * 32)


def test_encode_decode_roundtrip() -> None:
    arrays = {
        "b": np.arange(6, dtype=np.float32).reshape(2, 3),
        "a": np.array([1.5, -2.0], dtype=np.float32),
        "scalar": np.array(3.25, dtype=np.float32),
    }
    encoded = encode_arrays(arrays)
    decoded = decode_arrays(encoded)
    assert set(decoded) == set(arrays)
    for name, value in arrays.items():
        assert decoded[name].dtype == np.float32
        np.testing.assert_array_equal(decoded[name], value)

    # Sorting makes the encoding independent of insertion order.
    reordered = {"a": arrays["a"], "scalar": arrays["scalar"], "b": arrays["b"]}
    assert encode_arrays(reordered) == encoded

    with pytest.raises(ValueError):
        decode_arrays(b"NOTMICA")
    with pytest.raises(ValueError):
        decode_arrays(encoded[:-3])


def test_tamper_is_detected() -> None:
    data = b"abcdef"
    changed = tamper_byte(data, 0)
    assert data == b"abcdef"
    assert changed != data
    assert changed[0] ^ data[0] == 1
    with pytest.raises(ValueError):
        tamper_byte(data, 6)


def test_build_package_manifest() -> None:
    model, _ = load_reference_model()
    blob, manifest = build_package(model, name="image-tiny-cnn", version=2)
    assert manifest["format"] == "mica-package/1"
    assert manifest["version"] == 2
    assert manifest["parameters"] == 1299
    assert manifest["input_shape"] == [1, 1, 8, 8]
    assert manifest["output_shape"] == [1, 3]
    assert manifest["operators"] == ["CONV_2D", "FULLY_CONNECTED", "MEAN", "RELU"]
    assert manifest["model_bytes"] == len(blob) == 5355
    assert manifest["model_sha256"] == sha256_hex(blob)
    assert manifest["parameter_bytes"] == 5196
    assert manifest["arena_bytes"] == 2304

    package = package_bytes(manifest, blob)
    assert package.endswith(blob)
    assert package.startswith(canonical_manifest_bytes(manifest) + b"\n")

    with pytest.raises(ValueError):
        build_package(model, name="", version=1)
    with pytest.raises(ValueError):
        build_package(model, name="x", version=0)
    with pytest.raises(ValueError):
        build_package(model, name="x", version=1, dtype="int4")


def test_check_device_profiles() -> None:
    model, _ = load_reference_model()
    _, manifest = build_package(model, name="image-tiny-cnn", version=1)
    base = {
        "flash_kb": 1024,
        "ram_kb": 256,
        "reserved_flash_kb": 640,
        "reserved_ram_kb": 160,
        "operators": ["CONV_2D", "FULLY_CONNECTED", "RELU", "MEAN"],
        "dtypes": ["float32", "int8"],
    }
    compatible = check_device(manifest, {**base, "name": "fits"})
    assert compatible["compatible"]
    assert compatible["failed"] == []
    assert compatible["flash_required_bytes"] == 5731
    assert compatible["ram_required_bytes"] == 2304
    assert compatible["ram_available_bytes"] == 96 * 1024

    tiny = check_device(
        manifest,
        {
            **base,
            "name": "tiny",
            "flash_kb": 16,
            "ram_kb": 4,
            "reserved_flash_kb": 12,
            "reserved_ram_kb": 2,
        },
    )
    assert not tiny["compatible"]
    assert set(tiny["failed"]) == {"flash", "ram"}

    no_mean = check_device(
        manifest, {**base, "name": "no-mean", "operators": ["CONV_2D", "RELU"]}
    )
    assert no_mean["failed"] == ["operators"]
    assert no_mean["checks"][2]["unsupported"] == ["FULLY_CONNECTED", "MEAN"]

    int8_only = check_device(
        manifest, {**base, "name": "int8", "dtypes": ["int8"]}
    )
    assert int8_only["failed"] == ["dtype"]

    with pytest.raises(ValueError):
        check_device(
            manifest, {key: value for key, value in base.items() if key != "dtypes"}
        )


def test_verify_update_rejects_tampering() -> None:
    model, _ = load_reference_model()
    blob, manifest = build_package(model, name="image-tiny-cnn", version=2)
    signature = sign_manifest(KEY, manifest)

    accepted = verify_update(
        blob, manifest, signature, KEY, current_version=1
    )
    assert accepted["accepted"]
    assert accepted["reason"] is None

    flipped = verify_update(
        tamper_byte(blob, 10), manifest, signature, KEY, current_version=1
    )
    assert not flipped["accepted"]
    assert flipped["reason"] == "digest_ok"
    assert not flipped["checks"]["digest_ok"]
    assert flipped["checks"]["signature_ok"]

    truncated = verify_update(
        blob[:-1], manifest, signature, KEY, current_version=1
    )
    assert truncated["reason"] == "size_ok"

    bad_signature = verify_update(
        blob, manifest, signature[:-1] + ("0" if signature[-1] != "0" else "1"),
        KEY, current_version=1,
    )
    assert bad_signature["reason"] == "signature_ok"

    replay = verify_update(
        blob, manifest, signature, KEY, current_version=2
    )
    assert replay["reason"] == "version_ok"


def test_ab_updater_invariants() -> None:
    system = ABUpdater(chunks=4, max_trial_boots=2)
    assert system.bootable()
    assert system.boot()["boot"] == "A"

    # Incomplete write is ignored and the confirmed slot boots.
    system.begin_update(2)
    system.write_all(2)
    assert system.boot()["boot"] == "A"

    # Complete write, failed trial, rollback to A.
    system.begin_update(2)
    system.write_all()
    failed = system.boot(self_test_passes=False)
    assert failed["event"] == "rolled_back"
    assert failed["boot"] == "A"
    assert system.status["rollbacks"] == 1
    assert system.bootable()

    # A later good update confirms B.
    system.begin_update(3)
    system.write_all()
    confirmed = system.boot(self_test_passes=True)
    assert confirmed["event"] == "confirmed_trial"
    assert confirmed["boot"] == "B"
    assert system.boot()["version"] == 3

    with pytest.raises(ValueError):
        system.begin_update(4, target="A")  # A is confirmed and must not be erased
    with pytest.raises(ValueError):
        system.begin_update(0)


def test_ab_updater_interrupted_confirmation() -> None:
    system = ABUpdater(chunks=2, max_trial_boots=2)
    system.begin_update(2)
    system.write_all()

    first = system.interrupted_trial()
    assert first["event"] == "trial_interrupted"
    assert first["boot"] == "B"

    second = system.interrupted_trial()
    assert second["event"] == "rollback_after_interrupt"
    assert second["boot"] == "A"
    assert system.status["rollbacks"] == 1
    assert system.bootable()


def test_model_packaging_result() -> None:
    result = load_result("model-packaging")
    metrics = result["metrics"]
    assert result["environment"]["kind"] == "desktop"
    assert metrics["parameters"]["value"] == 1299
    assert metrics["model_bytes"]["value"] == 5355
    assert metrics["parameter_bytes"]["value"] == 5196
    assert metrics["arena_bytes"]["value"] == 2304
    assert metrics["manifest_bytes"]["value"] == 376
    assert metrics["package_bytes"]["value"] == 5732
    assert (
        metrics["package_sha256"]["value"]
        == "ce7d20ef11c27bb49dd3bf92a46d9af125cf941b9b84434056b4a31164883293"
    )
    assert metrics["devices_checked"]["value"] == 7
    assert metrics["devices_compatible"]["value"] == 3
    assert metrics["devices_rejected"]["value"] == 4
    assert metrics["tamper_trials"]["value"] == 64
    assert metrics["tamper_detected_rate"]["value"] == pytest.approx(1.0)
    assert metrics["roundtrip_ok"]["value"] == 1

    rows = {row["device"]: row for row in result["measurements"]}
    assert len(rows) == 7
    assert rows["nrf52840-nano33"]["compatible"] == 1
    assert rows["stm32f030f4"]["failed_checks"] == "flash,ram"
    assert rows["cortexm0-no-mean"]["failed_checks"] == "operators"
    assert rows["int8-only-accelerator"]["failed_checks"] == "dtype"
    assert rows["ram-starved-mcu"]["failed_checks"] == "ram"
    assert rows["stm32f030f4"]["flash_fraction"] > 1.0
    assert rows["ram-starved-mcu"]["ram_fraction"] > 1.0
    assert rows["esp32-s3-devkit"]["flash_fraction"] < 0.01


def test_signed_update_result() -> None:
    result = load_result("signed-update")
    metrics = result["metrics"]
    assert result["environment"]["kind"] == "desktop"
    assert metrics["cases"]["value"] == 11
    assert metrics["invalid_cases"]["value"] == 10
    assert metrics["invalid_rejected"]["value"] == 10
    assert metrics["invalid_rejection_rate"]["value"] == pytest.approx(1.0)
    assert metrics["valid_accepted"]["value"] == 1
    assert metrics["package_bytes"]["value"] == 5732
    assert metrics["sha256_us"]["value"] > 0.0
    assert metrics["sha256_mbps"]["value"] > 10.0
    assert metrics["verify_us"]["value"] > 0.0

    rows = {row["case"]: row for row in result["measurements"]}
    assert len(rows) == 11
    assert rows["valid_update"]["accepted"] == 1
    assert rows["payload_byte_flip"]["rejection_reason"] == "digest_ok"
    assert rows["payload_truncated"]["rejection_reason"] == "size_ok"
    assert rows["signature_flip"]["rejection_reason"] == "signature_ok"
    assert rows["wrong_key"]["rejection_reason"] == "signature_ok"
    assert rows["version_replay"]["rejection_reason"] == "version_ok"
    assert rows["version_downgrade"]["rejection_reason"] == "version_ok"
    assert rows["version_field_tamper"]["rejection_reason"] == "signature_ok"
    assert rows["shape_field_tamper"]["rejection_reason"] == "signature_ok"
    assert rows["extra_field_tamper"]["rejection_reason"] == "signature_ok"
    assert rows["digest_field_tamper"]["rejection_reason"] == "digest_ok"


def test_rollback_result() -> None:
    result = load_result("rollback")
    metrics = result["metrics"]
    assert result["environment"]["kind"] == "desktop"
    assert metrics["chunks"]["value"] == 8
    assert metrics["power_loss_points"]["value"] == 9
    assert metrics["scenarios"]["value"] == 6
    assert metrics["total_trials"]["value"] == 22
    assert metrics["bootable_fraction"]["value"] == pytest.approx(1.0)
    assert metrics["bricked_trials"]["value"] == 0
    assert metrics["rollback_events"]["value"] == 8
    assert metrics["scenarios_with_rollback"]["value"] == 4
    assert metrics["failed_self_test_final_version"]["value"] == 1
    assert metrics["recovery_final_version"]["value"] == 3
    assert metrics["repeated_failed_final_version"]["value"] == 1

    rows = {row["scenario"]: row for row in result["measurements"]}
    assert len(rows) == 6
    assert rows["valid_update"]["final_boot"] == "B"
    assert rows["valid_update"]["final_version"] == 2
    assert rows["power_loss_during_write"]["trials"] == 9
    assert rows["power_loss_during_write"]["bootable_rate"] == pytest.approx(1.0)
    assert rows["failed_self_test"]["final_boot"] == "A"
    assert rows["failed_self_test"]["rollbacks_total"] == 1
    assert rows["repeated_failed_updates"]["trials"] == 5
    assert rows["repeated_failed_updates"]["rollbacks_total"] == 5
    assert rows["failed_then_recovered"]["final_boot"] == "B"
    assert rows["failed_then_recovered"]["final_version"] == 3


def test_merkle_tree_proofs_and_localisation() -> None:
    blocks = [b"block-0!", b"block-1!", b"block-2!", b"block-3!"]
    tree = MerkleTree.build(blocks)
    assert tree.block_count == 4
    assert tree.block_size == 8
    assert tree.depth == 2
    assert len(tree.root) == 64
    assert tree.root == tree.levels[-1][0]

    for index, block in enumerate(blocks):
        proof = tree.proof(index)
        assert proof["index"] == index
        assert proof["root"] == tree.root
        assert len(proof["siblings"]) == tree.depth
        assert verify_proof(block, proof)
        # A changed block fails verification against the unchanged root.
        assert not verify_proof(block + b"x", proof)
        assert not verify_proof(b"block-9!", proof)

    tampered = list(blocks)
    tampered[2] = b"block-X!"
    assert tree.audit(tampered) == [2]
    report = audit_report(tree, tampered)
    assert report["changed_blocks"] == [2]
    assert report["changed_count"] == 1
    assert report["localised"] is True
    assert report["matches_root"] is False
    assert audit_report(tree, blocks)["matches_root"] is True

    with pytest.raises(ValueError):
        MerkleTree.build([])
    with pytest.raises(ValueError):
        MerkleTree.build([b"aa", b"bbb"])
    with pytest.raises(ValueError):
        MerkleTree.build([b"", b""])
    with pytest.raises(IndexError):
        tree.proof(4)
    with pytest.raises(ValueError):
        verify_proof(blocks[0], {"index": 0})
    with pytest.raises(ValueError):
        verify_proof(blocks[0], {**tree.proof(0), "directions": []})
    with pytest.raises(ValueError):
        tree.audit(blocks[:-1])


def test_merkle_tree_odd_block_count() -> None:
    blocks = [b"alpha---", b"beta----", b"gamma---"]
    tree = MerkleTree.build(blocks)
    assert tree.block_count == 3
    assert tree.depth == 2
    for index, block in enumerate(blocks):
        proof = tree.proof(index)
        assert verify_proof(block, proof), index
    # The last leaf is paired with itself on an odd level.
    assert tree.proof(2)["siblings"][0] == tree.leaf_hashes[2]


def test_merkle_attestation_result() -> None:
    result = load_result("merkle-attestation")
    metrics = result["metrics"]
    assert result["environment"]["kind"] == "desktop"
    assert metrics["block_counts"]["value"] == 3
    assert metrics["block_size_bytes"]["value"] == 256
    assert metrics["largest_image_bytes"]["value"] == 65536
    assert metrics["tamper_trials"]["value"] == 144
    assert metrics["tamper_detected"]["value"] == 144
    assert metrics["tamper_detection_rate"]["value"] == pytest.approx(1.0)
    assert metrics["false_accepts"]["value"] == 0
    assert metrics["localised_trials"]["value"] == 144
    assert metrics["localisation_rate"]["value"] == pytest.approx(1.0)
    assert metrics["flat_digest_detected"]["value"] == 144
    assert metrics["flat_digest_localised"]["value"] == 0
    assert metrics["intact_block_accept_rate"]["value"] == pytest.approx(1.0)
    assert metrics["middle_proof_siblings"]["value"] == 6
    assert metrics["middle_proof_bytes"]["value"] == 192
    assert metrics["largest_proof_fraction_of_image"]["value"] == pytest.approx(
        256.0 / 65536.0
    )

    trees = {
        row["block_count"]: row
        for row in result["measurements"]
        if row["record_type"] == "tree"
    }
    assert set(trees) == {16, 64, 256}
    assert trees[16]["depth"] == 4 and trees[16]["proof_siblings"] == 4
    assert trees[64]["depth"] == 6 and trees[64]["proof_bytes"] == 192
    assert trees[256]["depth"] == 8 and trees[256]["proof_bytes"] == 256
    assert trees[16]["intact_accepted"] == trees[16]["intact_total"] == 16
    assert trees[64]["intact_accepted"] == trees[64]["intact_total"] == 64
    assert trees[256]["intact_accepted"] == trees[256]["intact_total"] == 256
    assert trees[256]["tamper_trials"] == 64
    assert trees[256]["image_bytes"] == 256 * 256
    for row in trees.values():
        assert row["tamper_detected"] == row["tamper_trials"]
        assert row["false_accepts"] == 0
        assert row["localised"] == row["tamper_trials"]
        assert row["flat_digest_detected"] == row["tamper_trials"]
        assert row["verify_us"] > 0.0
        assert row["prove_us"] > 0.0
        assert row["build_us"] > row["verify_us"]

    tamper_rows = [
        row for row in result["measurements"] if row["record_type"] == "tamper"
    ]
    assert len(tamper_rows) == 144
    assert all(row["proof_accepted"] == 0 for row in tamper_rows)
    assert all(row["audit_localised"] == 1 for row in tamper_rows)
    assert all(row["audit_changed_count"] == 1 for row in tamper_rows)
