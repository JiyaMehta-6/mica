"""Deterministic Merkle-tree attestation for chunked firmware.

A Merkle tree hashes fixed-size blocks as leaves and combines pairs upwards to a
single root. A verifier that holds only the root can check one block with a
logarithmic-size proof, and a verifier that also holds the intermediate level
hashes can localise which block changed.

This module is intentionally small and standard-library only. It provides
integrity and localisation, not authenticity: if an attacker can replace the
stored root, the tree proves nothing. Pair the root with a signature or with
immutable boot-ROM storage.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Sequence


def sha256_bytes(data: bytes) -> bytes:
    return hashlib.sha256(data).digest()


def _combine(left: bytes, right: bytes) -> bytes:
    return sha256_bytes(left + right)


@dataclass(frozen=True)
class MerkleTree:
    """A binary Merkle tree with duplicated last leaves on odd levels."""

    leaf_hashes: tuple[str, ...]
    levels: tuple[tuple[str, ...], ...]
    block_size: int
    block_count: int

    @classmethod
    def build(cls, blocks: Sequence[bytes]) -> "MerkleTree":
        if not blocks:
            raise ValueError("at least one block is required")
        sizes = {len(block) for block in blocks}
        if len(sizes) != 1:
            raise ValueError("all blocks must have the same size")
        block_size = sizes.pop()
        if block_size < 1:
            raise ValueError("blocks must not be empty")
        leaves = tuple(sha256_bytes(bytes(block)).hex() for block in blocks)
        levels = [leaves]
        current = list(leaves)
        while len(current) > 1:
            if len(current) % 2 == 1:
                current.append(current[-1])
            current = [
                _combine(bytes.fromhex(current[index]), bytes.fromhex(current[index + 1])).hex()
                for index in range(0, len(current), 2)
            ]
            levels.append(tuple(current))
        return cls(
            leaf_hashes=leaves,
            levels=tuple(tuple(level) for level in levels),
            block_size=block_size,
            block_count=len(blocks),
        )

    @property
    def root(self) -> str:
        return self.levels[-1][0]

    @property
    def depth(self) -> int:
        return len(self.levels) - 1

    def proof(self, index: int) -> dict:
        """Inclusion proof for one block index."""
        if not 0 <= index < self.block_count:
            raise IndexError(f"block index {index} out of range")
        siblings = []
        directions = []
        position = index
        for level in self.levels[:-1]:
            sibling_index = position ^ 1
            if sibling_index < len(level):
                siblings.append(level[sibling_index])
            else:
                # Odd node count: the last node is paired with itself.
                siblings.append(level[position])
            directions.append("right" if position % 2 == 0 else "left")
            position //= 2
        return {
            "index": index,
            "block_count": self.block_count,
            "block_size": self.block_size,
            "leaf_hash": self.leaf_hashes[index],
            "siblings": siblings,
            "directions": directions,
            "root": self.root,
        }

    def audit(self, blocks: Sequence[bytes]) -> list[int]:
        """Return indices whose current bytes no longer match the stored tree."""
        if len(blocks) != self.block_count:
            raise ValueError("block count does not match the tree")
        changed = []
        for index, block in enumerate(blocks):
            if sha256_bytes(bytes(block)).hex() != self.leaf_hashes[index]:
                changed.append(index)
        return changed


def verify_proof(block: bytes, proof: dict) -> bool:
    """Verify one block against the root and proof metadata."""
    required = (
        "index",
        "block_count",
        "leaf_hash",
        "siblings",
        "directions",
        "root",
    )
    for key in required:
        if key not in proof:
            raise ValueError(f"proof missing {key!r}")
    if not 0 <= int(proof["index"]) < int(proof["block_count"]):
        raise ValueError("proof index out of range")
    if len(proof["siblings"]) != len(proof["directions"]):
        raise ValueError("sibling and direction counts differ")
    if sha256_bytes(bytes(block)).hex() != proof["leaf_hash"]:
        return False

    current = bytes.fromhex(proof["leaf_hash"])
    for sibling_hex, direction in zip(
        proof["siblings"], proof["directions"], strict=True
    ):
        sibling = bytes.fromhex(sibling_hex)
        if direction == "right":
            current = _combine(current, sibling)
        elif direction == "left":
            current = _combine(sibling, current)
        else:
            raise ValueError(f"unknown proof direction {direction!r}")
    return current.hex() == proof["root"]


def audit_report(tree: MerkleTree, blocks: Sequence[bytes]) -> dict:
    """Compare blocks with the stored leaf hashes and summarise the result."""
    changed = tree.audit(blocks)
    return {
        "root": tree.root,
        "block_count": tree.block_count,
        "changed_blocks": changed,
        "changed_count": len(changed),
        "localised": len(changed) == 1,
        "matches_root": len(changed) == 0,
    }
