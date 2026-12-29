# Mixed cache state audit

**Decision — disabled.** This provides source and a CPU replay check for the [four-layer value proposal](../LongContextRecovery/README.md). There is no executable, device permission or measured mixed result. No host or frozen study was edited.

## Reproduce from the Intelligence root

~~~sh
D=Research/MixedStateAudit
python3 -I -B -S "$D/test_audit.py" -v
python3 -I -B -S "$D/check.py" | shasum -a 256
python3 -I -B -S "$D/bind.py" | shasum -a 256
~~~

The expected LF-terminated output digests are `a45e440a25906761f0950eb9b2fdb1a46695641c0212ff608fabb4c4569452cd` and `51dfc55a4de272ed5c0c281c28d04346d5cc449b927a377f201e91c0a5941e1b`, respectively. `bind.sources()` reconstructs five translation units in memory from the frozen receipt `700898e27dc67ae58b5781186b51e81c687d7f7ac46ac335d9b3769a71edb2b2` and the matching reviewed session API. Both Metal outputs remain unchanged. Source pins are in `bind.PINS` and `check.SOURCES`. All test changes to historical records occur in memory.

## Match the control first

`check.anchors()` verifies two pinned results per question, compares the 64 IDs against the original score records and replays every archived [v1 logical digest](../../Review/Research/ProjectActiveKV/logical.py). The table lists the two result indices under each public evidence directory. The second dictionary label refers to an already scored control.

| Question in test order | Evidence | Indices | K32 through stop |
|---|---|---|---|
| baseline | audit-k32-01 | 01, 02 | Exact |
| held_out_dictionary | lh-01 | 00, 01 | Exact |
| original | choice-01 | 02, 03 | Missing last field |
| sham | choice-01 | 00, 01 | Elm in Birch's seventh slot, eighth slot empty |
| exchange | choice-01 | 04, 05 | Exact |

For any separately approved pilot, require fresh K32 before mixed on each identical input. The primary supervisor must independently bind the plan, binary, stage, model and exact raw prompt SHA-256. The baseline includes LF and the station files use compact JSON. Require queue ownership, process and memory checks, zero reuse, no fallback and 64 callbacks. Keep the official scorer and all stopped, failed or missing attempts. Do not proceed after a failed control or an incomplete recovery.

The Swift package property `session.mixedState` is available only on successful return. Supply each authenticated measurement as `{"ids": result.ids, "state": session.mixedState}` to the offline adapter. Call `validate(name, control)` before considering the separate mixed arm, then `validate(name, control, candidate)`. Structural or identity drift raises `ValueError`. The `control` and `candidate` entries separate through-stop equality from the first changed ID over all 64. A false `candidate.through_stop_exact` is a scored hold. The extra veto cannot override an official failure. The adapter never grants eligibility.

## What the hashes cover

* `mapping(profile)` enumerates descriptor, compact tensor index, layer, role, bytes per head row and dtype. K32 uses 240 tensor owners. Mixed uses 232. Descriptors 34, 35, 94, 95, 154, 155, 214 and 215 have tensor index −1 and require null pointers with zero length. The first BF16 V plane is descriptor 33, tensor 33. Descriptor 36 is tensor 34.
* Each digest reads active rows for each head separately at physical pitch 33,792. K32 keeps v1 framing. The mixed prompt reuses that framing for the first 33 comparable planes only, all six planes of layers 0–4 and the three keys of layer 5. All other mixed planes and the root bind the mixed layout. After feedback, predictions can differ, so the final cross-profile planes have no equality requirement.
* Swift checks shape, dtype, stride, exact allocation, 16 KiB alignment, disjoint ranges, stable owners and borrowed addresses. It keeps scoped byte views alive through synchronous native drain. It checks finite BF16 words and 2,016 newly written dense head rows across four layers, eight heads and 63 consumed predictions. Each starts at zero and must contain a nonzero magnitude after drain. A genuine all-zero row would withhold evidence. Neither addresses nor private contents enter the receipt.
* The native check requires 63 queued steps and an exact 32,767-row consumed prefix. The reader confirms its identity with the original prompt plus generated IDs. The last prediction is never a consumed row. The 32,704-row snapshot must reproduce exactly after decode. Final hashes include all active rows. Signed zeroes retain distinct bits.

The Python verifier can validate the recorded digests and pinned anchors. It cannot reconstruct missing memory, attest hardware, or establish that a later kernel read a particular operand. Before any device test, independently typecheck the pinned Swift and native interfaces, verify MLX mutable backing and the lifetime of nested borrows at 240 planes, and require separate write and real attention-read witnesses. A matching state alone supplies no throughput, memory-peak, warm-session or quality claim.
