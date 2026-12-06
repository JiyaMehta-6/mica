"""Deployment packaging, update signing and A/B rollback simulation.

This module covers the mechanics that make a model package deployable and
recoverable:

* deterministic serialisation of model parameters, so the same weights always
  produce the same bytes and digest;
* a manifest with size, shape, operator and dtype metadata, and a device
  compatibility check against flash/RAM budgets and operator support;
* SHA-256 digests and HMAC-SHA256 signatures over the manifest, with
  constant-time comparison and an anti-rollback version check;
* an A/B slot state machine that models power loss during write, a failed
  trial boot, interrupted confirmation and rollback to the last confirmed slot.

The cryptography is standard library ``hashlib``/``hmac`` with a documented
shared demo key. It demonstrates mechanisms and failure modes; it is not a
production key-management or secure-boot design.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import struct
from dataclasses import dataclass, field

import numpy as np

from .memory import estimate_peak_activation_bytes
from .nn.model import Sequential

_OP_NAMES = {
    "Conv2D": "CONV_2D",
    "Dense": "FULLY_CONNECTED",
    "ReLU": "RELU",
    "GlobalAveragePool": "MEAN",
}


def encode_arrays(arrays: dict[str, np.ndarray]) -> bytes:
    """Deterministic little-endian float32 encoding of named arrays.

    The name, rank and shape of every array are stored before its payload, so
    the byte stream is unambiguous. Names are sorted, making the encoding
    independent of dict insertion order.
    """
    parts = [b"MICA1"]
    for name in sorted(arrays):
        array = np.ascontiguousarray(arrays[name], dtype="<f4")
        encoded_name = name.encode("utf-8")
        parts.append(struct.pack("<I", len(encoded_name)))
        parts.append(encoded_name)
        parts.append(struct.pack("<B", array.ndim))
        if array.ndim:
            parts.append(struct.pack("<" + "I" * array.ndim, *array.shape))
        parts.append(array.tobytes(order="C"))
    return b"".join(parts)


def decode_arrays(data: bytes) -> dict[str, np.ndarray]:
    """Inverse of :func:`encode_arrays`; used to verify round trips."""
    if not data.startswith(b"MICA1"):
        raise ValueError("not a MICA array stream")
    offset = len(b"MICA1")
    arrays: dict[str, np.ndarray] = {}
    while offset < len(data):
        if offset + 4 > len(data):
            raise ValueError("truncated array name length")
        (name_length,) = struct.unpack_from("<I", data, offset)
        offset += 4
        if offset + name_length > len(data):
            raise ValueError("truncated array name")
        name = data[offset : offset + name_length].decode("utf-8")
        offset += name_length
        if offset >= len(data):
            raise ValueError("truncated rank")
        (rank,) = struct.unpack_from("<B", data, offset)
        offset += 1
        if offset + 4 * rank > len(data):
            raise ValueError("truncated shape")
        shape = struct.unpack_from("<" + "I" * rank, data, offset) if rank else ()
        offset += 4 * rank
        elements = int(np.prod(shape)) if shape else 1
        expected = elements * 4
        if offset + expected > len(data):
            raise ValueError(f"truncated payload for {name!r}")
        array = np.frombuffer(data, dtype="<f4", count=elements, offset=offset)
        arrays[name] = array.reshape(shape).astype(np.float32)
        offset += expected
    return arrays


def sha256_hex(data: bytes) -> str:
    """Lower-case hexadecimal SHA-256 digest."""
    return hashlib.sha256(data).hexdigest()


def canonical_manifest_bytes(manifest: dict) -> bytes:
    """Canonical JSON used as the signed message and the manifest on disk."""
    return json.dumps(
        manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")


def hmac_sha256_hex(key: bytes, data: bytes) -> str:
    """HMAC-SHA256 signature as lower-case hexadecimal."""
    if not isinstance(key, (bytes, bytearray)) or not key:
        raise ValueError("key must be non-empty bytes")
    return hmac.new(key, data, hashlib.sha256).hexdigest()


def sign_manifest(key: bytes, manifest: dict) -> str:
    """Sign the canonical manifest bytes."""
    return hmac_sha256_hex(key, canonical_manifest_bytes(manifest))


def verify_signature(key: bytes, manifest: dict, signature_hex: str) -> bool:
    """Constant-time signature check; false for any malformed input."""
    if not isinstance(signature_hex, str):
        return False
    expected = sign_manifest(key, manifest)
    return hmac.compare_digest(expected, signature_hex.lower())


def model_operators(model: Sequential) -> list[str]:
    """Sorted operator names required by a model."""
    names = {
        _OP_NAMES.get(type(layer).__name__, type(layer).__name__.upper())
        for layer in model.layers
    }
    return sorted(names)


def build_package(
    model: Sequential,
    *,
    name: str,
    version: int,
    dtype: str = "float32",
    created_by: str = "mica",
) -> tuple[bytes, dict]:
    """Serialise a model and return ``(model_bytes, manifest)``."""
    if not name:
        raise ValueError("name must not be empty")
    if version < 1:
        raise ValueError("version must be >= 1")
    if dtype not in ("float32", "int8"):
        raise ValueError("dtype must be float32 or int8")

    arrays = model.state_dict()
    blob = encode_arrays(arrays)
    arena = estimate_peak_activation_bytes(model)
    parameter_bytes = int(sum(array.size * 4 for array in arrays.values()))
    manifest = {
        "format": "mica-package/1",
        "name": name,
        "version": int(version),
        "created_by": created_by,
        "dtype": dtype,
        "input_shape": list(model.input_shape),
        "output_shape": list(model.output_shape),
        "parameters": int(model.parameter_count()),
        "macs": int(model.macs()["total_macs"]),
        "operators": model_operators(model),
        "parameter_bytes": parameter_bytes,
        "arena_bytes": int(arena["peak_bytes"]),
        "model_bytes": len(blob),
        "model_sha256": sha256_hex(blob),
    }
    return blob, manifest


def package_bytes(manifest: dict, model_blob: bytes) -> bytes:
    """On-disk package: canonical manifest, newline, then the model payload."""
    return canonical_manifest_bytes(manifest) + b"\n" + model_blob


def check_device(manifest: dict, device: dict) -> dict:
    """Check a manifest against a device profile.

    ``device`` fields: ``flash_kb``, ``ram_kb``, ``reserved_flash_kb``,
    ``reserved_ram_kb``, ``operators`` and ``dtypes``. Reserved space models
    firmware, the bootloader and the RTOS that the model cannot use.
    """
    for key in (
        "flash_kb",
        "ram_kb",
        "reserved_flash_kb",
        "reserved_ram_kb",
        "operators",
        "dtypes",
    ):
        if key not in device:
            raise ValueError(f"device profile missing {key!r}")
    available_flash = int(device["flash_kb"] * 1024 - device["reserved_flash_kb"] * 1024)
    available_ram = int(device["ram_kb"] * 1024 - device["reserved_ram_kb"] * 1024)
    flash_required = int(manifest["model_bytes"]) + len(
        canonical_manifest_bytes(manifest)
    )
    ram_required = int(manifest["arena_bytes"])
    unsupported_ops = sorted(set(manifest["operators"]) - set(device["operators"]))
    dtype_ok = manifest["dtype"] in device["dtypes"]

    checks = [
        {
            "name": "flash",
            "required_bytes": flash_required,
            "available_bytes": available_flash,
            "passed": flash_required <= available_flash,
        },
        {
            "name": "ram",
            "required_bytes": ram_required,
            "available_bytes": available_ram,
            "passed": ram_required <= available_ram,
        },
        {
            "name": "operators",
            "required": list(manifest["operators"]),
            "unsupported": unsupported_ops,
            "passed": not unsupported_ops,
        },
        {
            "name": "dtype",
            "required": manifest["dtype"],
            "supported": list(device["dtypes"]),
            "passed": dtype_ok,
        },
    ]
    failed = [check["name"] for check in checks if not check["passed"]]
    return {
        "device": device.get("name", "unnamed"),
        "compatible": not failed,
        "failed": failed,
        "checks": checks,
        "flash_required_bytes": flash_required,
        "flash_available_bytes": available_flash,
        "ram_required_bytes": ram_required,
        "ram_available_bytes": available_ram,
    }


def verify_update(
    model_blob: bytes,
    manifest: dict,
    signature_hex: str,
    key: bytes,
    *,
    current_version: int,
) -> dict:
    """Run size, digest, signature and anti-rollback checks in order."""
    checks = {
        "size_ok": int(manifest.get("model_bytes", -1)) == len(model_blob),
        "digest_ok": manifest.get("model_sha256") == sha256_hex(model_blob),
        "signature_ok": verify_signature(key, manifest, signature_hex),
        "version_ok": int(manifest.get("version", -1)) > int(current_version),
    }
    reason = next((name for name, ok in checks.items() if not ok), None)
    return {
        "accepted": reason is None,
        "checks": checks,
        "reason": reason,
    }


def tamper_byte(data: bytes, index: int) -> bytes:
    """Flip the low bit of one byte, returning a new buffer."""
    if not 0 <= index < len(data):
        raise ValueError("index is out of range")
    mutable = bytearray(data)
    mutable[index] ^= 0x01
    return bytes(mutable)


# --- A/B update state machine -------------------------------------------------


EMPTY = "empty"
INCOMPLETE = "incomplete"
PENDING = "pending"
CONFIRMED = "confirmed"
INVALID = "invalid"


@dataclass
class Slot:
    label: str
    state: str = EMPTY
    version: int = 0
    trial_attempts: int = 0


@dataclass
class ABUpdater:
    """Two-slot bootloader with a confirmed fallback and trial boots.

    Invariant: the system never erases or overwrites the last confirmed slot
    while staging an update. A slot becomes ``pending`` only after its whole
    image is written; a pending slot is ``confirmed`` after a successful trial
    boot, or made ``invalid`` after an explicit self-test failure or too many
    interrupted trial boots. Boot selection always falls back to the newest
    confirmed slot, so the device remains bootable.
    """

    chunks: int = 8
    max_trial_boots: int = 2
    slots: dict[str, Slot] = field(
        default_factory=lambda: {
            "A": Slot("A", CONFIRMED, 1),
            "B": Slot("B", EMPTY, 0),
        }
    )
    status: dict[str, int] = field(
        default_factory=lambda: {
            "writes": 0,
            "rollbacks": 0,
            "boots": 0,
            "trial_boots": 0,
        }
    )
    _staged_version: int = 0
    _written: int = 0

    def __post_init__(self) -> None:
        if self.chunks < 1:
            raise ValueError("chunks must be >= 1")
        if self.max_trial_boots < 1:
            raise ValueError("max_trial_boots must be >= 1")

    def begin_update(self, version: int, target: str = "B") -> None:
        if version < 1:
            raise ValueError("version must be >= 1")
        if target not in self.slots:
            raise ValueError("target must be A or B")
        if self.slots[target].state == CONFIRMED:
            raise ValueError("refusing to overwrite a confirmed slot")
        slot = self.slots[target]
        slot.state = INCOMPLETE
        slot.version = int(version)
        slot.trial_attempts = 0
        self._staged_version = int(version)
        self._written = 0

    def write_chunk(self) -> None:
        slot = self._staged_slot()
        if slot.state != INCOMPLETE:
            raise ValueError("no update in progress")
        self._written += 1
        self.status["writes"] += 1
        if self._written >= self.chunks:
            slot.state = PENDING

    def write_all(self, count: int | None = None) -> None:
        total = self.chunks if count is None else int(count)
        if not 0 <= total <= self.chunks:
            raise ValueError("count must lie in [0, chunks]")
        for _ in range(total):
            self.write_chunk()

    def _staged_slot(self) -> Slot:
        candidates = [
            slot for slot in self.slots.values() if slot.state == INCOMPLETE
        ]
        if len(candidates) != 1:
            raise ValueError("expected exactly one incomplete slot")
        return candidates[0]

    def _retire_exhausted(self) -> None:
        for slot in self.slots.values():
            if slot.state == PENDING and slot.trial_attempts >= self.max_trial_boots:
                slot.state = INVALID
                self.status["rollbacks"] += 1

    def _select(self) -> Slot | None:
        self._retire_exhausted()
        pending = [
            slot for slot in self.slots.values() if slot.state == PENDING
        ]
        if pending:
            # The newest pending image is tried first.
            return max(pending, key=lambda slot: slot.version)
        confirmed = [
            slot for slot in self.slots.values() if slot.state == CONFIRMED
        ]
        if confirmed:
            return max(confirmed, key=lambda slot: slot.version)
        return None

    def bootable(self) -> bool:
        return self._select() is not None

    def boot(self, *, self_test_passes: bool = True) -> dict:
        """Boot the selected slot and process a pending trial image."""
        slot = self._select()
        if slot is None:
            return {"bootable": False, "boot": None, "version": 0, "event": "bricked"}
        self.status["boots"] += 1
        if slot.state == CONFIRMED:
            return {
                "bootable": True,
                "boot": slot.label,
                "version": slot.version,
                "event": "confirmed",
            }

        # Selected slot is pending, so this is a trial boot.
        self.status["trial_boots"] += 1
        if self_test_passes:
            slot.state = CONFIRMED
            slot.trial_attempts = 0
            return {
                "bootable": True,
                "boot": slot.label,
                "version": slot.version,
                "event": "confirmed_trial",
            }

        slot.state = INVALID
        self.status["rollbacks"] += 1
        fallback = self._select()
        return {
            "bootable": fallback is not None,
            "boot": fallback.label if fallback else None,
            "version": fallback.version if fallback else 0,
            "event": "rolled_back",
        }

    def interrupted_trial(self) -> dict:
        """Record a power loss while a pending image is being trialled."""
        slot = self._select()
        if slot is None or slot.state != PENDING:
            return {"bootable": self.bootable(), "boot": None, "event": "no_trial"}
        slot.trial_attempts += 1
        if slot.trial_attempts >= self.max_trial_boots:
            slot.state = INVALID
            self.status["rollbacks"] += 1
            fallback = self._select()
            return {
                "bootable": fallback is not None,
                "boot": fallback.label if fallback else None,
                "version": fallback.version if fallback else 0,
                "event": "rollback_after_interrupt",
            }
        return {
            "bootable": True,
            "boot": slot.label,
            "version": slot.version,
            "event": "trial_interrupted",
        }
