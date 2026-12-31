# Active cache verification for the four Elm and Ash edits

**Disabled.** The CPU verifier reproduced six archived state records in three pairs. Each pair matched at prefill, on the unchanged prompt prefix after decode, and at the final cursor. The paired Elm diagnostic contains no state records for the four document-1 edits. Its active equivalence remains unknown.

## Public controls

The hypothesis was that the same ordered-plane serialization can verify the published G64 and K32 receipts when the row size and key grouping are taken from the actual reader. Every supplied digest, both recomputed roots and all state metadata must agree within each pair. The table shows the first eight hex digits of each matching root.

| Public record pair | Rows before and after | Prefill | Final |
| --- | --- | --- | --- |
| [G64 reference and packed, 00–01](../../Review/Research/ProjectControl8K/README.md) | 8,192 and 8,255 | 23f53ed1 | 43b0c1ab |
| [K32 packed and reference, 02–03](../../Review/Research/ProjectControl8K/README.md) | 8,192 and 8,255 | 2b8b3cf8 | 33cc0abc |
| [K32 baseline repeats, 01–02](../../Review/Research/ProjectActiveKV/README.md) | 32,704 and 32,767 | b6362b56 | 48d4b81b |

Each root covers 240 ordered plane digests. Replay compares 1,440 paired plane digests in total. It cannot reconstruct the original GPU bytes. The 8K G64 observations establish a serialization precedent only. None of these three pairs covers a 32K G64 read or the four known edits. No accuracy, timing, state reuse or additional task credit follows.

## Replay

Run from the repository root.

```sh
python3 -I -B -S Research/ElmState/state.py
python3 -I -B -S Research/ElmState/test_state.py
```

The first command reads the pinned public controls and the diagnostic plan and prints full roots and helper hashes. Eight tests cover control replay, scope, state metadata, missing or changed planes, a rehashed mismatch, padding and the disabled source. A synthetic byte change in the last head's first appended row changes only the final hash. A change one byte earlier also changes the prefill hash.

## How to use the verifier

Call `elm(index, control, observed)` only with the corresponding separately authenticated off and on states from [ElmProbe](../ElmProbe/README.md). Indices 8–15 select four previously scored document-1 prompt digests, each with its original G64 or K32 profile. Keep all eight controls first and retain the separate prediction, greedy winner and failure gates. A prior baseline cannot substitute for either state. A mismatched pair remains a failure even if each record independently has valid roots.

The [Swift state formatter](../../Review/Research/ProjectActiveKV/ActiveKV.swift) uses six planes per layer across 40 layers and eight heads. In KC, KS, KB, VC, VS, VB order, G64 uses 64, 4, 4, 64, 4, 4 bytes per head per row. K32 uses 64, 8, 8, 64, 4, 4. Both keep V64. The logical row sizes are 46,080 and 48,640 bytes respectively. For 32K, advance each head by the full pitch of 33,792 rows and hash only the first 32,704 rows or 32,767 rows after 63 appends. The final prediction has no cache row.

The in-memory `hook(group)` reuses the [existing control specialization](../../Review/Research/ProjectControl8K/stage.py) of ActiveKV and [FastAudit](../../Review/Research/ProjectFastAudit/FastAudit.swift). It narrows prompt identities to the four registered compact JSON hashes without trailing LF, sets 32K geometry, and forces the entry guard off. The original helper checks shape, dtype, strides, disjoint ranges, tensor and native pointer identity and stable addresses. Its boundaries are after tensor evaluation before native generation, then after the synchronous native drain while tensors remain alive.

These two helper sources have no call site or build authority here. The exact paired builds still need authenticated integration and device verification of the native cursor and buffer layout. No model, source build, device test or protected confirmation input is involved in this replay.
