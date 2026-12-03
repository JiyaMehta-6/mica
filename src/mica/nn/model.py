"""Sequential model container with parameter accounting and persistence."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .layers import Layer, count_macs, count_parameters


class Sequential:
    """A linear stack of layers with explicit shape tracking."""

    def __init__(self, layers: Iterable[Layer], input_shape: tuple[int, ...]) -> None:
        self.layers = list(layers)
        self.input_shape = tuple(input_shape)
        self._validate_shapes()
        self._last_output: np.ndarray | None = None

    def _validate_shapes(self) -> None:
        shape = self.input_shape
        for layer in self.layers:
            shape = layer.output_shape(shape)
        self.output_shape = shape

    def forward(self, x: np.ndarray, *, cache: bool = True) -> np.ndarray:
        if not cache:
            for layer in self.layers:
                x = layer.forward(x)
            return x
        x = np.asarray(x, dtype=np.float32)
        for layer in self.layers:
            x = layer.forward(x)
        self._last_output = x
        return x

    def backward(self, dout: np.ndarray) -> np.ndarray:
        gradient = dout
        for layer in reversed(self.layers):
            gradient = layer.backward(gradient)
        self._last_output = None
        return gradient

    def train(self) -> "Sequential":
        return self

    def eval(self) -> "Sequential":
        return self

    @property
    def parameters(self) -> list[np.ndarray]:
        return [value for layer in self.layers for value in layer.params.values()]

    @property
    def gradients(self) -> list[np.ndarray]:
        return [value for layer in self.layers for value in layer.grads.values()]

    def parameter_count(self) -> int:
        return count_parameters(self.layers)

    def macs(self, input_shape: tuple[int, ...] | None = None) -> dict[str, Any]:
        return count_macs(self.layers, input_shape or self.input_shape)

    def predict_proba(self, x: np.ndarray, batch_size: int = 256) -> np.ndarray:
        if len(x) <= batch_size:
            logits = self.forward(x, cache=False)
            return _softmax(logits)
        chunks = [
            _softmax(self.forward(x[start : start + batch_size], cache=False))
            for start in range(0, len(x), batch_size)
        ]
        return np.concatenate(chunks, axis=0)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(x), axis=1)

    def state_dict(self) -> dict[str, np.ndarray]:
        return {
            f"layer{index}.{name}": value
            for index, layer in enumerate(self.layers)
            for name, value in layer.params.items()
        }

    def load_state_dict(self, state: dict[str, np.ndarray]) -> None:
        expected = self.state_dict()
        missing = set(expected) - set(state)
        extra = set(state) - set(expected)
        if missing or extra:
            raise ValueError(f"state mismatch: missing={sorted(missing)} extra={sorted(extra)}")
        for index, layer in enumerate(self.layers):
            for name, value in layer.params.items():
                loaded = np.asarray(state[f"layer{index}.{name}"], dtype=np.float32)
                if loaded.shape != value.shape:
                    raise ValueError(
                        f"shape mismatch for layer{index}.{name}: "
                        f"expected {value.shape}, got {loaded.shape}"
                    )
                layer.params[name] = loaded

    def save(
        self,
        path: Path,
        *,
        architecture: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {f"param_{key}": value for key, value in self.state_dict().items()}
        payload["__architecture__"] = np.asarray(
            json.dumps(architecture or {}, sort_keys=True)
        )
        payload["__metadata__"] = np.asarray(json.dumps(metadata or {}, sort_keys=True))
        payload["__input_shape__"] = np.asarray(self.input_shape, dtype=np.int64)
        np.savez_compressed(path, **payload)
        return path

    @classmethod
    def load(cls, path: Path, layers: Iterable[Layer]) -> tuple["Sequential", dict, dict]:
        with np.load(Path(path), allow_pickle=False) as data:
            if "__input_shape__" not in data:
                raise ValueError("not a MICA model file: missing __input_shape__")
            input_shape = tuple(int(value) for value in data["__input_shape__"])
            architecture = json.loads(str(data["__architecture__"].item()))
            metadata = json.loads(str(data["__metadata__"].item()))
            state = {
                key.removeprefix("param_"): data[key]
                for key in data.files
                if key.startswith("param_")
            }
        model = cls(layers, input_shape)
        model.load_state_dict(state)
        return model, architecture, metadata

    def summary(self) -> list[dict[str, Any]]:
        report = self.macs()
        return report["layers"]

    def copy(self) -> "Sequential":
        clone = copy.deepcopy(self)
        clone._last_output = None
        return clone

    def __repr__(self) -> str:
        lines = [f"Sequential(input_shape={self.input_shape})"]
        for index, layer in enumerate(self.layers):
            lines.append(
                f"  [{index}] {layer.name:<20} params={layer.parameter_count():>7}"
            )
        lines.append(
            f"  total parameters: {self.parameter_count()} | MACs: {self.macs()['total_macs']}"
        )
        return "\n".join(lines)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / np.sum(exponentials, axis=1, keepdims=True)
