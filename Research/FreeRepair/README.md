# Sparse exact prompt values during native decode

**Source candidate only. Physical work stays on hold.** This directory contains an in-memory source generator for the actual K32/V64 MLX reader and native Metal tail, plus an additional replay veto. It has no builder, model loader, launcher or registration path. The generated source is uncompiled.

## Decision

Keep the four-layer mixed experiment first. It changes dense values in selected layers during prompt processing and decode. If its first five answers pass, the same profile still needs the five retention controls. A sweep of the first five alone cannot protect all eight existing strict passes. A failed control or a resource failure is inconclusive for accuracy.

The reviewed RecoveryFrontier result is 61/64 fields and 8/10 strict under K32/V64. Its first five have 33/36 and 3/5 strict. Sham first misses at prediction 42. Original and sham stop at 48. A route that first changes behavior after 42 cannot repair both. For sham, the [earlier-value study](../../Review/docs/prefill/project-cycle2/evidence/ev-01/verified.json) changed 9,522,389,776 of 9,795,502,080 earlier-prefill V operands at 585 calls, changed no K operands and retained all 64 proposals, stop 48 and 6/8 fields. That experiment changed prefill only. This independent source generator does not read the earlier-value records. The synthetic no-op test independently demonstrates that a large count of changed operands cannot confer quality credit.

Keep this source dormant unless the mixed path lacks a verified whole-request win **and** an independent controlled contrast first establishes decoder-side V sensitivity at a common correct prefix. An earlier-prefill negative, a change first appearing in the forced tail, a cast sensitivity or a V32 loss alone cannot establish that. Neither V32 diagonal comparisons nor the prior four-layer dense route independently isolate the present intervention. No additional prompt is needed to decide whether the experiment merits a separate registration.

## Native change

The stock packing, K and V planes, prompt arithmetic, all 585 earlier history reads and all 40 final singleton reads remain in the original diagonal. The reader continuously checks 680 appends. For each actual group of 64 projected BF16 V elements, the C++ selector reads the evaluated D-plane nibbles, BF16 scale and bias. It stores the exact source bits at the lowest channel with maximal positive absolute FP32 reconstruction error. All-exact groups store zero. The independently packed P tape is rechecked in reverse channel order with a different unpack and fused expression in shadow and observed. With a finite normal scale, multiplication by a four-bit integer fits exactly in FP32 unless it overflows. Reject unsafe arithmetic and mismatched selections. One correction leaves the other 63 coordinates alone. A finite lower per-coordinate error cannot guarantee a better weighted sum. The pinned cancellation example makes a stock result of 0.5 shift to 0.625 at a target of 0.5.

The new Metal path changes V immediately after the original unpack in the grouped attention kernel. A SIMD group reads two side words for each prompt head-row and passes each word to its half of the lanes. Only the selected component receives the widened original BF16 scalar. This starts on the first native feedback call, after prediction zero. It covers prompt rows 0 through 32,703 including the singleton. All 63 calls use ordinary generated prior and current values. There is no correction of a generated row, supplied response, output mask or label-dependent branch. The 64th prediction is never fed back. Any later queries and generated K/V can change after the intervention. No equality of attention weights across those later layers is implied.

The separate 82.5 MiB request-owned mapping has 1,088 poison rows per head beyond the active prompt, no writable alias in the native ABI and a full before/after SHA-256. Existing tensor and padding checks stay in force. The 240 native plane descriptors retain their original layout. A side view is a separate 241st input in non-reference arms. Its hash belongs to a separate profile. No reuse, persistence, shared dispatch or cancellation result follows from these checks.

## Source-only reproduction

From this folder in the canonical workspace run

    python3 -I -B -S test_repair.py
    python3 -I -B -S stage.py | shasum -a 256

Tests block data-file opens, subprocesses and socket actions. They generate code and synthetic records. They do not execute Swift, C++ or Metal. All hashes here use compact sorted JSON with a final LF for structured data.

| Binding | SHA-256 |
|---|---|
| ValueBacking parent manifest | 0d9cf7e3d0b9694d883a826346a3cbcb112a036ffe4cf128876154cc470fc0f8 |
| Parent 13-file digest map, independently checked | 8c7397c924a25b5f0084ebf2a62d3c4c3cad6966829dfc2965b03eefa82b8bcb |
| Generated 13-file digest map | 765f6ffca50584ef15c1939e8bcf25cb2261958bec094a5c5b694ff202f52562 |
| Disabled candidate manifest | b6268b8d76deb7a22f4cc535b197457184a60caa7a0ed0587d6f201d3abefd7d |
| Required project-release inventory | f3ca968e2cc2ba4a29bf74b7bbef517c19f3d0f2971be7edc0f065ab4840eaf6 |

The source-only adapter reconstructs the five committed prompt hashes from two pinned public source tables. It never calls the parent answer loader to generate source. It requires both the exact upstream ownership receipt and the independently checked predecessor file map before applying any edit. The generator returns `stage.compose() -> (files, manifest)` with relative names, bytes, fixed four native translation units, Swift link recipe, 20 Release object roles, module map digest, environment deltas and schedule. A future owner must authenticate the manifest externally, recompose and check every file, reuse the verified project-release inventory and exact model identity, and refuse any substituted dependency. The command checks already approved prompt-file identities including newline variants, checkpoint role, offline flags and exclusive fresh reader. A separate owner must authenticate the ten files and physical aliases before and after each slot. No model, fixture or actual answer data enter the source manifest.

## Comparison and replay

Register only the five historical names in the manifest, in order. The historical dictionary has already been scored. No remaining-five or new corpus access is authorized. Each question uses fresh processes in the following order.

| Arm | Required evidence |
|---|---|
| reference | Original K32/V64 trajectory and historical active states, no side allocation |
| shadow | Same all 64 IDs and every active plane, side selection confirmed against P, unchanged stock reads |
| change | Same first prediction, 240 prompt planes, P tape, source and singleton hashes. Apply the identical side mapping and require an exact stopped answer |
| observed | Repeat change with actual read samples, independent selection and packed write checks. Match all 64 IDs, side inventory and final state |

A first failure consumes its slot and ends the prefix. Technical failures and scored misses have separate reasons. No retry, skipped arm, hidden option or launch after failure. No treatment may earn credit before both equivalent controls and its observed repeat pass. The reported changed-operand counters and forced predictions never add quality credit.

For a future authorized supervisor, `verify.assess(rows, stage_pin, shard_sizes)` runs the pinned historical control loader and adds a veto on an already authenticated, scored prefix. This API must be behind the owner's authorizations. It grants none. The synthetic tests pass a tiny isolated bank directly to `_assess`. A successful row carries index, stage, name, role, prompt SHA in `prompt`, private parsed packet, primary score, process_peak, ledger_peak and elapsed_ns. Parse the bounded single-line packet with the authenticated ValueBacking reader before constructing the row. The primary dictionary requires exact, positions, visible ID count, stop ID, assisted and foreign from the original scorer and privacy pass. A technical failure carries only the five identifiers and a signed RecoveryFrontier failure code. The owner must treat any rejection as a spent failure and preserve the outer evidence.

Require canonical digits and separators with the original exact stop, raw slots and positions through the first stop. Earlier stops and all forced-tail discrepancies remain visible. The diagnostic at index 43 adds the already emitted argmax to its rank table after drain if the token is outside the prior alternatives. This matters on a short answer with forced continuation. Any unknown visible digit piece withholds independent approval. The first five cannot make the ten-question frontier complete. Keep all registration, approval, exit, AC, single lease, timeout, sample, swap, process and source checks external and fail closed. Output belongs only in a private supervisor pipe.

## Cost and blockers

One full write pass visits 1,339,555,840 coordinates. The two audited arms repeat that traversal for independent confirmation. The 20,930,560 active words add 5,274,501,120 logical read bytes over 63 calls, independent of physical caching. Coverage and mismatch counters occupy 40,320 bytes in the existing observer slack. Requiring actual reads does not measure latency or prove a speed gain.

The conditional two-layer accounting floor is 2,537.421875 MiB including 82.5 MiB for the mapping, 6.25 MiB of incremental future reserve, two temporary verification sets, observer and guards. It leaves 22.578125 MiB before extra allocation. A third overlapping layer or another side mapping would exceed 2,560 MiB under this model. `verify.charge(packet, role, sizes)` requires the extra Metal wrap on every built side and keeps observed native excess. It takes the greater of the modeled floor and the original four-window measured bound plus side and reserve. Require externally attested shard lengths, complete window and lifetime coverage, process and MLX peak below 12 GiB, and a charged upper bound at most 2,560 MiB. Physical checks must reject unverified lifetimes, uncovered allocations and aliasing. Synthetic windows prove only the rejection rules. The source cannot establish real Metal execution, package compatibility, peak lifetime, memory service cost, accuracy or eligibility. Outstanding approvals and a genuine decoder-sensitive control remain blockers even if compilation later succeeds.
