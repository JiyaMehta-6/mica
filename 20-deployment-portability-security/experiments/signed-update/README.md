# Signed Model Update: Digest, HMAC and Anti-Rollback

## Objective

A device should refuse an update that is corrupted, forged, or older than what
it already runs. This experiment builds one valid package and nine invalid
variants and runs them through a four-stage gate:

1. payload size matches the manifest;
2. SHA-256 of the payload matches the manifest digest;
3. the HMAC-SHA256 signature over the canonical manifest matches;
4. the package version is greater than the device's anti-rollback counter.

The result is a detection table: which stage catches which failure, and which
failures would slip through if a stage were omitted.

## Background

A digest alone answers "did these bytes change?" It does not answer "who made
them?" An attacker can replace the payload and recompute the digest. A signature
over the manifest binds the digest to a key, so changing either the payload or
the metadata invalidates it.

Version checking is separate again. A correctly signed but old package is a
replay or downgrade attack; only a monotonic counter rejects it.

The signature here is HMAC-SHA256, a symmetric construction. It demonstrates
the verification mechanics with a shared key. A production device should hold a
public key and verify an Ed25519 or ECDSA signature, so a compromised device
cannot mint new updates. The demo key is in `config.json` and is **not** secret.

## Method

| Item | Value |
|---|---|
| Model | `image-tiny-cnn` |
| Device version | 3 |
| New version | 4 |
| Signature | HMAC-SHA256 over canonical manifest JSON |
| Key | 256-bit demo shared key |
| Cases | 11 (1 valid, 10 invalid) |
| Timing repeats | 500 |
| Seed | 2026 |

The canonical manifest is compact JSON with sorted keys. The signed message
includes the payload digest, version, shapes, dtype, operator set and sizes.

## How to run

```bash
python -m mica run deployment-portability-security --experiment signed-update
```

Runtime is about a second. Outputs `results/latest.json`, `results/metrics.csv`,
`results/artifacts/signed-manifest.json` and one figure.

## Results

Measured 2026-12-06, run `20261206T144026Z-2dc63c2c`, desktop, Python 3.14.7,
NumPy 2.5.5. Package size is 5,732 bytes.

| Case | Accepted | Caught by |
|---|---|---|
| Valid update | **yes** | — |
| Payload byte flip | no | digest |
| Payload truncated | no | size |
| Signature bit flip | no | signature |
| Wrong signing key | no | signature |
| Version replay (v3) | no | version |
| Version downgrade (v2) | no | version |
| Version field tampered | no | signature |
| Shape field tampered | no | signature |
| Extra manifest field | no | signature |
| Digest field tampered | no | digest |

**10 / 10** invalid cases were rejected and the valid update was accepted.

| Metric | Value |
|---|---:|
| SHA-256 of package | 11.8 µs |
| SHA-256 throughput | 463.3 MiB/s |
| Full verification | 25.3 µs |

These timings are desktop Python calls on a 5,732-byte package. They are not
microcontroller timings and are dominated by interpreter overhead at this size.

Observations:

- **Each stage catches a different failure.** Truncation is caught before any
  hashing; a payload flip is caught by the digest; a forged signature is caught
  by HMAC; a stale version is caught only by the counter. Removing any stage
  leaves a class of bad update accepted.
- **The signature must cover metadata, not just the payload.** Changing the
  version, an output shape or adding a field leaves the payload valid but
  changes the canonical manifest, so the signature fails. If only the payload
  were signed, all three metadata attacks would pass.
- **A digest is not authentication.** The payload byte flip and truncation are
  detected, but both would also be detected by an attacker who recomputes the
  digest. Only the keyed signature stops that.
- **Replay needs a version store.** A correctly signed v3 package passes size,
  digest and signature. It is rejected solely because the device counter is 3
  and the update must be strictly greater. Without that counter the attack
  succeeds.
- **The valid case passes all four checks**, so the gate is not rejecting
  everything by accident.
- **Check order is deliberate.** The first failure is reported: a truncated
  package stops at size, a zeroed digest field stops at digest, and a metadata
  change reaches the signature check.
- **Hashing is fast relative to update work.** At this size the digest is
  negligible; on a real MCU the cost grows with package size but is still small
  compared with flash erase and write.

## Limitations

- **Symmetric demo key.** HMAC is not a production update scheme: anyone with
  the device key can sign. Real designs verify a public-key signature with a
  device-held public key.
- No key rotation, revocation, secure element, boot ROM verification, key
  provisioning or certificate chain.
- No protection against physically rolling back the version counter, fault
  attacks or side-channel leakage.
- Timing is desktop Python for a few-kilobyte package; it is not MCU throughput
  and excludes flash access.
- Eleven cases cover common failures but not fuzzing, length-extension style
  attacks (not applicable to HMAC), malformed JSON, resource exhaustion or
  partial writes.
- The manifest parser is trusted to be memory-safe; real parsers need bounds and
  type checks.
- Desktop only.

## References

1. Krawczyk, Bellare and Canetti, *HMAC: Keyed-Hashing for Message
   Authentication*, RFC 2104, 1997.
2. NIST, *FIPS 180-4: Secure Hash Standard*, 2015.
3. NIST, *FIPS 186-5: Digital Signature Standard*, 2023.
4. MICA [`src/mica/deployment.py`](../../../src/mica/deployment.py)
   (canonical manifest, HMAC and verification gate).
5. MICA
   [`20-deployment-portability-security/experiments/rollback`](../rollback/)
   (what happens after a rejected or interrupted update).
