"""Testing and golden-data helpers shared by domain experiments."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np


def assert_allclose(
    actual: Any,
    expected: Any,
    *,
    rtol: float = 1e-6,
    atol: float = 1e-8,
    message: str = "",
) -> None:
    """Assert numerical closeness with a useful failure message."""
    try:
        np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol)
    except AssertionError as error:
        prefix = f"{message}: " if message else ""
        raise AssertionError(prefix + str(error)) from error


def sha256_file(path: Path, *, chunk_size: int = 1 << 20) -> str:
    """Return the SHA-256 digest of a file without loading it all at once."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_arrays(arrays: Mapping[str, np.ndarray]) -> str:
    """Return a stable digest for a mapping of named arrays."""
    digest = hashlib.sha256()
    for name in sorted(arrays):
        array = np.ascontiguousarray(arrays[name])
        digest.update(name.encode("utf-8"))
        digest.update(str(array.dtype).encode("utf-8"))
        digest.update(str(array.shape).encode("utf-8"))
        digest.update(array.tobytes())
    return digest.hexdigest()


def save_golden(path: Path, arrays: Mapping[str, np.ndarray], **metadata: Any) -> None:
    """Save arrays and metadata to an ``.npz`` golden file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {name: np.asarray(value) for name, value in arrays.items()}
    payload["__metadata__"] = np.asarray(json.dumps(metadata, sort_keys=True))
    np.savez_compressed(path, **payload)


def load_golden(path: Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Load arrays from a golden file, separating metadata."""
    with np.load(Path(path), allow_pickle=False) as data:
        metadata: dict[str, Any] = {}
        arrays: dict[str, np.ndarray] = {}
        for name in data.files:
            if name == "__metadata__":
                metadata = json.loads(str(data[name].item()))
            else:
                arrays[name] = data[name]
    return arrays, metadata
