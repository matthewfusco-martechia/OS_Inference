# Paired prediction custody check

This is a pre-registration source variant of [ProjectPairedHost](../ProjectPairedHost/README.md). It exercises the same two synthetic 8K G64 requests, exact 22-prediction controls and independent preparations, then the single ordinal-23 prediction under both orders. Only the private host, reader extension and Release receipt helper change. The numerical kernel, public mapping, budget, actor lease, supervisor wire format, cancellation points, probe entry, ACK and launch list stay fixed. No production access or deployment claim follows.

## CPU review

Run from the project-cycle2 source checkout with Python 3.10 or later.

~~~sh
D=Research/ProjectPairedCustody
python3 -I -B -S "$D/test_custody.py" -v
python3 -I -B -S "$D/stage.py" --root . | shasum -a 256
~~~

The second command renders the in-memory source manifest and hashes its canonical bytes including the final LF. Both commands need the published synthetic anchors and reviewed source tree only. No output directory, model, SDK, lock or live trace is opened. These tests do not compile the overlay.

| Input or artifact | SHA-256 |
|---|---|
| Prior Host stage.py | 713e4404e68f688e91c557c9d83c8e02d39b5ae7eefaeb0e0a6c2e2cac213398 |
| Prior Host manifest | 9b6c8f1fcf08752cead6ba46c8b6af9e66669562cd7307e654f106f55d3a8f0c |
| Owners.swift.in | 689b663a509d18009af2c28a8e093c753f65cbd595aa4a7ac67d8980e30ea8ee |
| Custody stage.py | 597e634cf41241e5f7c40e6328ae42c24103bd67b846e1ac099c48e4a44ef518 |
| Generated 25-file inventory | ee6df9b1fc719cc6bbad16845bd2eb8bed26c826288eded269627a28e21887f8 |
| Custody stage.json | 1ce215988c6b8dbecf8de61e8d69b541f70ea12395019d71e4d9b43af9624ffb |
| [Release anchor plan](../../docs/prefill/project-cycle2/evidence/fit-8192-01/data/plan.json) | 44c618b627e7d9c1dfda161a2c3c0a5664e24c44d5123be9792031c674730bbe |
| Twenty Release digests, sorted compact JSON plus LF | 322c7186e8e97793b08a15c0334066ad659a7c46b63793a18cc44d05f6fbe6d0 |
| [Original event verifier](../ProjectPairedPilot/verify.py) | 33ea6d67b078a31acaa7bda46ccf5e52f86d826b3f488a3fe060635cb49611f5 |

### What changes

* Each of 480 anonymous writer planes gets a per-slot inactive marker. AB uses 0x6a for A and 0x6b for B. BA uses 0x95 and 0x94 respectively. They differ at every bit for a given slot. An omission at the same active location in both orders must leave distinct marker bits and diverging active hashes, subject to the digest comparison. The original serial AB fixes the two expected 8,214-row digests. Require BA and both paired normals, plus each accepted lane of each cancellation control, to reproduce them. Never compare a refused row as though it was accepted. A veto has no committed commands and must leave the entire inactive region intact. A single-order omission coinciding with the correct value can remain invisible. Identical systematic wrong writes remain possible.
* Pin committed A before generating committed B. Under the existing serial lock, retain the same approved lease, ProjectMapping and NativeHandle through all work. For each committed and independently prepared branch retain its actual 240 private MLXArray objects via Swift value references and save only numeric context identities. Require the same history, geometry, object references and handle bits. Check all 960 private object and handle identities once for collisions. The deliberate public mapping and its model owner are shared and checked separately by reference. No new tensor, data view, payload copy or native storage is created by this guard. The private sets and handle arrays cost host metadata. Existing validity checks now include custody from native open through submit, result delivery and final verified closure. An error fails closed without retry. The final audit repeats identity after all unmaps.
* Bind the twenty linked Release object contents at both build edges, on binary inspection and in portable replay. Keep the externally pinned source and binary receipts. This evidence assumes a trustworthy local build environment. It cannot authenticate the toolchain or rule out transient replacement between checks.

The original plan still charges 1,108,869,120 bytes of KV including 117,964,800 bytes of future chat reserve, plus 23,101,440 bytes of explicit paired scratch. The peak check must still include all other physical allocations. No budget credit arises from references or unmaps. Wrapper and handle identity supplements active-byte checks. These checks do not prove the MLX allocator never changed an internal backing or that a temporary alias never existed. Host metadata and custody work occur inside measured intervals. No performance inference is appropriate.

## Coordinator integration before registration

Use a new registration linked to this helper, its stage metadata and the original verifier. In the coordinator's new collector import ProjectPairedCustody/stage.py instead of the earlier helper. Bind HOST to the Custody stage.py digest and STAGE to the Custody stage.json digest above. The dry command without the shasum pipe supplies the new stage-meta.json bytes. Use release=A["release_reference"]() for the synthetic build receipt. Invented valid-looking object digests are rejected. Keep independent binary and object pins and all power, memory, wall, lock, swap and held-reader checks.

Only the supervising operator may run the following later steps. Choose a fresh isolated slot and use a matching reviewed Release directory.

~~~sh
D=Research/ProjectPairedCustody
XCODE="$(cd ../qwen-prefill/Apps/BaselineBench/.build/xcode && pwd -P)"
OUT="$PWD/.build/second/paired-custody-engine-01"
python3 -I -B -S "$D/stage.py" --root . --out "$OUT"
python3 -I -B -S "$D/stage.py" --root . --out "$OUT" --check
bash "$LOCK" bash "$OUT/scripts/project/build.sh" "$XCODE" paired serial
python3 -I -B -S "$D/stage.py" --root . --out "$OUT" --check --xcode "$XCODE"
P="$OUT/.build/project/paired/project-probe"
~~~

Both arms use P. In the full ten-process supervisor require the original two serial controls, two normal paired attempts, two vetoes, two cancellations and two revocations in the existing AB then BA order. The receipt schema adds no fields. The exact source and binary pins distinguish the custody variant. Require all 440 old-control and 452 replacement callbacks, 10 submitted and 10 drained commands, zero publication, zero retries, exact per-slot IDs, hashes and status masks. Require every process to return 720 wrappers, unmap 480 private planes and pass the existing held-reader ACK before continuation. A refusal, control mismatch, incomplete run, source drift or resource failure ends the experiment. Retain the first failure. No result here tests full answers, concurrent writers on a production reader, genuine asynchronous sender revocation or admission of future work.
