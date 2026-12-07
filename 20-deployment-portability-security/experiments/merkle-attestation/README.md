# Merkle-Tree Firmware Attestation: Proofs, Localisation and Cost

## Objective

Answer a question a flat digest cannot: **which block of the firmware changed?**
A deterministic image is split into equal blocks and hashed into a Merkle tree.
The experiment measures inclusion-proof size, verification cost, intact-block
acceptance, single-block tamper detection and exact localisation, and compares
the result with a flat SHA-256 digest.

The root is assumed to be provisioned in immutable storage. The tree provides
integrity and localisation; it does not provide authenticity by itself.

## Background

A Merkle tree hashes each block as a leaf and combines pairs upwards:

```text
leaf_i   = SHA-256(block_i)
node     = SHA-256(left || right)
root     = top node
```

An inclusion proof for block `i` contains the sibling hash at every level plus
the direction (left or right). Verification recomputes the path from the block
to the root in `log2(n)` hashes. A verifier that stores the full tree can also
compare every leaf and name the changed block.

A flat SHA-256 digest over the whole image is smaller to store (32 bytes) and
linear to compute, but when it mismatches it says only “something changed”.

## Method

| Item | Value |
|---|---|
| Block size | 256 bytes |
| Block counts | 16, 64, 256 |
| Largest image | 65,536 bytes |
| Tamper operation | flip one byte in one block |
| Tamper trials | 16 + 64 + 64 = 144 |
| Timing repeats | 2,000 per operation (200 for tree build) |
| Firmware data | deterministic pseudo-random bytes, seed 2026 |
| Measurement | desktop |

The 256-block image is capped at 64 tamper trials so the result rows stay
reviewable; the 16- and 64-block images are exhaustively single-block tested.

## How to run

```bash
python -m mica run deployment-portability-security --experiment merkle-attestation
```

Runtime is a few seconds because of the timing repeats. Outputs
`results/latest.json`, `results/metrics.csv` and two figures.

## Results

Measured 2026-12-07, run `20261207T103148Z-0559c337`, desktop, Python 3.14.7.

### Integrity and localisation

| Metric | Value |
|---|---:|
| Tamper trials | 144 |
| Merkle proof rejected | **144 / 144** |
| Merkle false accepts | **0** |
| Exact block localised by audit | **144 / 144** |
| Flat digest detected change | 144 / 144 |
| Flat digest localised block | **0 / 144** |

### Proof size and cost

| Blocks | Image | Depth | Siblings | Proof bytes | Proof / image | Verify | Generate | Build | Flat SHA-256 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 4,096 B | 4 | 4 | 128 B | 3.125% | 11.9 µs | 2.1 µs | 61.3 µs | 9.6 µs |
| 64 | 16,384 B | 6 | 6 | 192 B | 1.172% | 18.7 µs | 2.6 µs | 291.9 µs | 37.9 µs |
| 256 | 65,536 B | 8 | 8 | 256 B | 0.391% | 16.6 µs | 2.4 µs | 1,133.7 µs | 133.0 µs |

Observations:

- **Detection is not the differentiator.** Both the Merkle proof and the flat
  digest reject every one of the 144 tampered images. The difference is what
  happens next: the flat digest cannot say which block changed.
- **The audit localises every single-block corruption exactly.** Comparing the
  stored leaf hashes identifies the changed index with no search and no false
  positives. In an OTA flow, that turns “the image is bad” into “re-download
  block 37”.
- **Proof size grows logarithmically.** Going from 16 to 256 blocks adds four
  siblings, from 128 to 256 bytes. The proof is 3.1% of a 4 KB image but only
  0.39% of a 64 KB image.
- **Verification cost is roughly flat in this range.** One proof needs 4–8 hash
  pairs, so the measured 12–19 µs is dominated by Python and `hashlib` overhead
  rather than block count. Full-image hashing scales linearly: 9.6 µs at 4 KB,
  133 µs at 64 KB.
- **Tree construction is linear.** Building all leaves and internal nodes costs
  61 µs at 16 blocks, 292 µs at 64 and 1,134 µs at 256. This is the cost of
  preparing or re-attesting an image, not the per-block verification cost.
- **A 32-byte root replaces a 32-byte digest.** Storage is the same; the tree
  buys localisation and logarithmic per-block proofs at the cost of building and
  storing intermediate hashes if the verifier needs to audit the whole image.

## Limitations

- **The root must be trusted.** If an attacker can replace the stored root along
  with the blocks, the tree proves nothing. Pair it with a signature, secure
  boot ROM or one-time-programmed root.
- No signature, key management or certificate chain is implemented here;
  Domain 20's `signed-update` covers a keyed manifest signature.
- Tamper trials flip one byte in one block. Multiple simultaneous changes are
  detected by the audit, but the trial set is not exhaustive over multi-block
  corruption patterns.
- Blocks are fixed 256-byte slices of pseudo-random data, not sector-aligned
  flash regions or real compiled firmware.
- Timings are desktop Python `hashlib` calls. They are not MCU, DMA or
  hardware-SHA measurements, and microsecond results are sensitive to host load.
- The full-tree audit assumes the verifier stores every leaf and internal hash.
  A root-only verifier can verify a proof but cannot localise without extra
  stored metadata or a search.
- No memory footprint, flash wear or update-protocol interaction is measured.
- Desktop only.

## References

1. Merkle, *A Certified Digital Signature*, CRYPTO, 1989.
2. NIST, *FIPS 180-4: Secure Hash Standard*, 2015.
3. Google, *Android A/B Updates* (verified boot and slot metadata context).
4. MICA [`src/mica/attestation.py`](../../../src/mica/attestation.py)
   (`MerkleTree`, `verify_proof`, `audit_report`).
5. MICA
   [`20-deployment-portability-security/experiments/signed-update`](../signed-update/)
   (authenticity for the root and package manifest).
