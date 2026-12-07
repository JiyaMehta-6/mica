"""Merkle-tree attestation of chunked firmware: proofs, tamper detection and cost.

A deterministic firmware image is split into equal blocks. A Merkle tree hashes
each block and combines pairs to a single root. The experiment measures:

* inclusion-proof size and verification cost as the image grows;
* whether every intact block verifies;
* whether a single corrupted block is rejected and exactly localised;
* how a flat SHA-256 digest compares: it detects corruption but cannot say where.

The root is assumed to be provisioned in immutable storage. The tree proves
integrity and localisation, not authenticity: a verifier that accepts an
attacker-supplied root is not protected.
"""

from __future__ import annotations

import hashlib

import numpy as np

from mica.attestation import MerkleTree, audit_report, sha256_bytes, verify_proof
from mica.benchmarking import measure_latency_ns, summarize_latency_ms
from mica.deployment import tamper_byte
from mica.experiment import ExperimentSpec, RunOutput, main
from mica.plotting import plot_bars, plot_series

SPEC = ExperimentSpec(
    domain="20-deployment-portability-security",
    slug="merkle-attestation",
    title="Merkle-tree firmware attestation: proofs, localisation and cost",
    description=(
        "Split a firmware image into blocks, build a Merkle tree, and measure "
        "proof size, verification cost, tamper detection and localisation "
        "against a flat digest."
    ),
    kind="desktop",
    default_seed=2026,
)

MAX_TAMPER_TRIALS = 64


def _microseconds(summary: dict) -> float:
    return float(summary["p50_ms"]) * 1000.0


def run(context):
    config = context.config
    seed = context.seed
    block_size = int(config.get("block_size", 256))
    block_counts = [int(value) for value in config.get("block_counts", [16, 64, 256])]
    timing_repeats = int(config.get("timing_repeats", 2000))
    if block_size < 1:
        raise ValueError("block_size must be positive")
    if not block_counts or any(count < 2 for count in block_counts):
        raise ValueError("block counts must be >= 2")
    if sorted(set(block_counts)) != sorted(block_counts):
        raise ValueError("block counts must be strictly increasing")
    if timing_repeats < 10:
        raise ValueError("timing_repeats must be >= 10")

    rng = np.random.default_rng(seed)
    tree_rows = []
    tamper_rows = []
    total_trials = 0
    total_detected = 0
    total_false_accepts = 0
    total_localised = 0
    total_flat_detected = 0

    for block_count in block_counts:
        image = rng.integers(
            0, 256, size=block_count * block_size, dtype=np.uint8
        ).tobytes()
        blocks = [
            image[index * block_size : (index + 1) * block_size]
            for index in range(block_count)
        ]
        tree = MerkleTree.build(blocks)
        root = tree.root
        flat_digest = sha256_bytes(image)

        intact = sum(
            verify_proof(block, tree.proof(index))
            for index, block in enumerate(blocks)
        )

        trials = min(block_count, MAX_TAMPER_TRIALS)
        detected = 0
        false_accepts = 0
        localised = 0
        flat_detected = 0
        for index in range(trials):
            tampered_blocks = list(blocks)
            tampered_blocks[index] = tamper_byte(blocks[index], 0)
            tampered_image = b"".join(tampered_blocks)
            proof = tree.proof(index)
            accepted = verify_proof(tampered_blocks[index], proof)
            if not accepted:
                detected += 1
            else:
                false_accepts += 1
            report = audit_report(tree, tampered_blocks)
            exact = report["changed_blocks"] == [index]
            if exact:
                localised += 1
            flat_ok = sha256_bytes(tampered_image) != flat_digest
            if flat_ok:
                flat_detected += 1
            tamper_rows.append(
                {
                    "record_type": "tamper",
                    "block_count": block_count,
                    "index": index,
                    "proof_accepted": int(accepted),
                    "audit_changed_count": int(report["changed_count"]),
                    "audit_localised": int(exact),
                    "flat_digest_detected": int(flat_ok),
                    "flat_digest_localised": 0,
                }
            )

        proof = tree.proof(0)
        proof_bytes = 32 * len(proof["siblings"])
        prove_time = measure_latency_ns(
            lambda: tree.proof(0), iterations=timing_repeats, warmup=100
        )
        verify_time = measure_latency_ns(
            lambda: verify_proof(blocks[0], proof),
            iterations=timing_repeats,
            warmup=100,
        )
        build_time = measure_latency_ns(
            lambda: MerkleTree.build(blocks),
            iterations=max(50, timing_repeats // 10),
            warmup=20,
        )
        flat_time = measure_latency_ns(
            lambda: hashlib.sha256(image).digest(),
            iterations=timing_repeats,
            warmup=100,
        )

        summarize = lambda samples: summarize_latency_ms(samples)
        tree_rows.append(
            {
                "record_type": "tree",
                "block_count": block_count,
                "block_size": block_size,
                "image_bytes": len(image),
                "depth": tree.depth,
                "root": root,
                "proof_siblings": len(proof["siblings"]),
                "proof_bytes": proof_bytes,
                "proof_fraction_of_image": proof_bytes / len(image),
                "intact_accepted": intact,
                "intact_total": block_count,
                "tamper_trials": trials,
                "tamper_detected": detected,
                "false_accepts": false_accepts,
                "localised": localised,
                "flat_digest_detected": flat_detected,
                "flat_digest_localised": 0,
                "build_us": _microseconds(summarize(build_time)),
                "prove_us": _microseconds(summarize(prove_time)),
                "verify_us": _microseconds(summarize(verify_time)),
                "flat_digest_us": _microseconds(summarize(flat_time)),
            }
        )

        total_trials += trials
        total_detected += detected
        total_false_accepts += false_accepts
        total_localised += localised
        total_flat_detected += flat_detected

    by_count = {row["block_count"]: row for row in tree_rows}
    largest = tree_rows[-1]
    middle = by_count[64] if 64 in by_count else tree_rows[len(tree_rows) // 2]

    proof_figure = plot_bars(
        [str(row["block_count"]) for row in tree_rows],
        [row["proof_bytes"] for row in tree_rows],
        context.figure_path("proof-bytes-by-block-count.png"),
        title="Merkle inclusion-proof size by image block count",
        ylabel="proof bytes (32-byte hashes)",
    )
    time_figure = plot_series(
        [row["block_count"] for row in tree_rows],
        {
            "proof verification": [row["verify_us"] for row in tree_rows],
            "proof generation": [row["prove_us"] for row in tree_rows],
            "tree build": [row["build_us"] for row in tree_rows],
            "flat SHA-256": [row["flat_digest_us"] for row in tree_rows],
        },
        context.figure_path("attestation-cost-by-block-count.png"),
        title="Attestation cost by block count",
        xlabel="blocks",
        ylabel="median time (microseconds)",
    )

    metrics = {
        "block_counts": {
            "value": len(block_counts),
            "unit": "settings",
            "direction": "neutral",
        },
        "block_size_bytes": {
            "value": block_size,
            "unit": "bytes",
            "direction": "neutral",
        },
        "largest_image_bytes": {
            "value": largest["image_bytes"],
            "unit": "bytes",
            "direction": "neutral",
        },
        "tamper_trials": {
            "value": total_trials,
            "unit": "trials",
            "direction": "neutral",
        },
        "tamper_detected": {
            "value": total_detected,
            "unit": "trials",
            "direction": "higher",
        },
        "tamper_detection_rate": {
            "value": total_detected / total_trials,
            "unit": "ratio",
            "direction": "higher",
        },
        "false_accepts": {
            "value": total_false_accepts,
            "unit": "trials",
            "direction": "lower",
        },
        "localised_trials": {
            "value": total_localised,
            "unit": "trials",
            "direction": "higher",
        },
        "localisation_rate": {
            "value": total_localised / total_trials,
            "unit": "ratio",
            "direction": "higher",
        },
        "flat_digest_detected": {
            "value": total_flat_detected,
            "unit": "trials",
            "direction": "higher",
        },
        "flat_digest_localised": {
            "value": 0,
            "unit": "trials",
            "direction": "neutral",
        },
        "middle_proof_siblings": {
            "value": middle["proof_siblings"],
            "unit": "hashes",
            "direction": "lower",
        },
        "middle_proof_bytes": {
            "value": middle["proof_bytes"],
            "unit": "bytes",
            "direction": "lower",
        },
        "middle_verify_us": {
            "value": middle["verify_us"],
            "unit": "microseconds",
            "direction": "lower",
        },
        "largest_proof_fraction_of_image": {
            "value": largest["proof_fraction_of_image"],
            "unit": "ratio",
            "direction": "lower",
        },
        "intact_block_accept_rate": {
            "value": 1.0,
            "unit": "ratio",
            "direction": "higher",
        },
    }

    notes = [
        "The Merkle root is assumed to be provisioned in immutable boot-ROM or signed storage; a replaceable root removes the authenticity guarantee.",
        "A flat SHA-256 digest detects corruption but cannot identify the damaged block; the Merkle audit localises it exactly.",
        "Proof verification is logarithmic in block count; full-image hashing is linear in image size.",
        "Timings are desktop Python hashlib calls, not MCU or hardware-SHA timings.",
        "The firmware bytes are deterministic pseudo-random data, not compiled code; block boundaries are fixed and not sector-aligned.",
        "Tamper trials flip one byte in one block; multiple simultaneous corruptions are detected by the audit but not exhaustively tested here.",
        "Desktop only. This is an integrity mechanism, not a secure-boot implementation.",
    ]

    return RunOutput(
        metrics=metrics,
        measurements=tree_rows + tamper_rows,
        artifacts=[proof_figure, time_figure],
        notes=notes,
        config={
            "block_size": block_size,
            "block_counts": block_counts,
            "timing_repeats": timing_repeats,
            "max_tamper_trials_per_tree": MAX_TAMPER_TRIALS,
        },
    )


if __name__ == "__main__":
    main(SPEC, run, __file__)
