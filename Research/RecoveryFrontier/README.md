# How early must a free 32K repair act?

**Keep K32/V64 as the comparator.** A general repair has to change the sham decision at zero-based prediction 42 and the original at 48 while keeping eight already correct answers. Changing only whether to stop cannot do both. All results here are historical or synthetic. No command starts an engine, reads prompts, changes a score or authorizes new inputs.

From the repository root run

    python3 -I -B -S Research/RecoveryFrontier/frontier.py
    python3 -I -B -S Research/RecoveryFrontier/repair.py
    python3 -I -B -S Research/RecoveryFrontier/test_frontier.py -v

The evaluator uses the checked-in study sources and Review evidence. The evaluator has no path for supplying a new question or model.

## Observations

| Scope | Original positions | Raw slots | Strict with stop | Reached stop |
|---|---:|---:|---:|---:|
| G64 | 36/64 | 45/64 | 4/10 | 7/10 |
| K32/V64 | 61/64 | 61/64 | 8/10 | 10/10 |
| K32 first five in the mixed proposal | 33/36 | 33/36 | 3/5 | 5/5 |
| K32 remaining five | 28/28 | 28/28 | 5/5 | 5/5 |
| K32 three orders on one document | 21/24 | 21/24 | 1/3 | 3/3 |

The last three rows overlap. Count each complete prepared-file SHA-256 once per policy. K32-02 and order-01 overlap on the original question, where all 64 predictions must agree. The three orders and the four related project requests are dependent observations. The two historical names starting with held_out refer only to previously scored requests from the original core. The long chat is 32,704 IDs, distinct from the short private ticket.

The evaluator authenticates the public indexes, plans and selected results, checks both profiles and reuses the frozen FieldStability interpretation for the signed G64 vocabulary. It uses the reviewed strict core answers and the registered station permutations to confirm the ordered targets. No new prompt or target is sampled. The original scorer first stops at 151643 or 151645, extracts isolated six-digit runs for positional credit and compares whitespace-split visible text against the exact list. Completion also needs a stop. The 64-ID captures include forced work after a stop. They cannot establish natural execution time.

MixedStateAudit supplies five independently repeated K32 state anchors. Fast-K32-02 adds agent A, agent B and the archive dictionary, with another matching original logbook pair. All 240 plane hashes per prompt and final snapshot and the immutable prefix are checked in each pair. These are reported logical hashes. No original bytes are regenerated. Two questions lack historical state in this join, the second previously answered logbook and long chat. Require a fresh K32 reference and a separate stock-arithmetic shadow for both, with exact historical IDs, and preserve the distinction.

## Fixed-prefix ceilings

Assume the first k freely emitted K32 IDs are already fixed, including any first stop. Permit the rest to vary within the plain decimal and space vocabulary and the original 64-ID cap. The table gives simultaneous mathematical upper bounds. There is no policy, forced history or proposed suffix behind the numbers.

| Fixed IDs k | Official positions | Raw slots | Strict with stop |
|---|---:|---:|---:|
| 0–42 | 64 | 64 | 10 |
| 43–48, keep six-digit width | 63 | 63 | 9 |
| 43–48, ignore one malformed run | 64 | 62 | 9 |
| 49–64 | 61 | 61 | 8 |

Sham has the correct first six fields, then Elm in Birch’s slot and a stop at 48. Once its wrong first digit is committed, slot seven cannot become correct. With 48 IDs held, one extra digit can make that run seven digits long. The original extractor skips it. A separator, two six-digit fields separated by one space and a stop then use the remaining 15 IDs exactly. The last two raw slots both fail. The adversarial test uses artificial numbers only. This explains how even 64 official fields can hide a wrong answer. After 49 IDs both recorded misses have already stopped. None of these ceilings can be earned by scoring the audit tail.

## Priority before another experiment

1. Give the fixed four-layer mixed trial its registered first five. If it passes, check the **same** profile on the other five before changing precision again. Require 64/64 original and raw fields plus 10/10 strict with stop. A failed control, interrupted process or missing reserve ledger cannot be read as a quality result.
2. CastObserver examines two isolated calls under original conditioning. If both first errors move to the requested next ID and the passing comparisons hold, prioritize a separate all-call FP32 numerator test. A local winner change alone says nothing about free continuation. Call 47 on sham already follows a mistake. Value owner tests the two diagonals and the shared-prefix digit at 43. Both historical diagonals failed the original strict task. The diagonals cannot localize a prefill versus decoder effect. A separate crossed replay is required for that inference.
3. Only consider the sparse V proposal below if no earlier whole-reader success resolves the task, the ordinary controls are exact, and a genuine decoder-side V effect at a common, correct prefix is supported by an independently approved contrast. A cast-only sensitivity or a V32 digit loss on its own does not satisfy this condition. Do not choose an arm from sample-specific successes or assemble fields from several answers. The current decision is to hold new physical work.

## Adaptive V hypothesis

Preserve K32/V64 through all prompt attention, the final singleton, all packed writes and the first prediction. During original MLX packing, examine each group of 64 projected BF16 values and the **actual** packed fields. Store the BF16 word with largest absolute native FP32 reconstruction error, breaking ties by lowest local channel. An all-exact group stores zero. Otherwise bit 31 marks a replacement, bits 21–16 encode the local coordinate, bits 15–0 encode its BF16 word, and all other bits stay zero. The two groups per KV head-row use eight bytes. Selection has no access to the question identity, labels, output token IDs, margins or correctness.

Use the correction only on immutable prompt V reads for every native call in all 40 layers. Read the word for half-head lane // 16 after osc_unpack4 in the five-query kernel. Replace only the addressed component, widened exactly. Preserve stock K, softmax, numerator conversion, reduction, all generated rows including the current append, and argmax. New states require their own profile, even though the original K32 tensors remain separately hashable. No reuse, persistence or chat dispatch is proposed.

This changes sparse value operands across **all** prompt rows, including the singleton. OlderValues targets the earlier rows of six complete layers. Mixed changes prefill and decode for four dense layers. KeyCorrection modifies historical keys. Here the initial prefill must remain bitwise identical. After the first altered attention result, later layer queries and generated K/V can diverge. Equality of a prompt digest cannot establish identical later attention weights.

The CPU check combines consecutive pairs of established synthetic 32-wide groups. For each repeated half it checks the affine convention against the earlier scalar oracle. On 80 artificial V64 groups, one correction per group reduces total squared reconstruction error by **5.0584%**. It never increases any one coordinate error on identical operands. A two-row counterexample gives the exact equal-weight value 0.5 in stock arithmetic and 0.625 after correction because an earlier cancellation disappears. Better answer quality cannot be inferred. Real MLX packed fields, Metal operands, code generation and all costs need independent measurement.

| Accounting at 33,792 prompt pitch | MiB |
|---|---:|
| Prompt correction mapping | 82.5 |
| Additional 2,560-row reserve | 6.25 |
| Two temporary verification sets | 10.5 |
| Extra witnesses and guards, proposed maximum | 1 |
| Stock conditional charge, two concurrent layers | 2,437.09375 |
| Combined conditional charge | 2,537.34375 |
| Remaining below 2,560 MiB | 22.65625 |

A third overlapping layer costs 2,887.703125 MiB in total and fails. These are modeled charges with page rounding, the existing 512-row native tail, stock guards and minimum native allocation sizes. No correction tail is read or written. Require one side allocation, poison through the unused 1,088 rows per head, measured lifetimes, all actual backing including wrapped excess and peak workspace. A second full mapping cannot fit at two-layer overlap. Forbid a full extra dense V owner. The side read adds 5,274,501,120 logical bytes across 63 decode calls assuming one traversal per KV head. Packing examines 1,339,555,840 coordinates. No speed or memory result is established.

## Prospective comparison

After independent approval only, use the existing five-case order followed after review by agent B, agent A, archive dictionary, second logbook and long chat. Four fresh single-process slots per question are reference, shadow building the corrections with stock arithmetic, corrected decode, then observed corrected decode. Stop at the first hold. The maximum is 20 processes for each stage. Historical results retain all failures. No retries, dropped orders, alternate selectors or automatic release. Leave reserved evaluation inputs closed.

Before any physical test require canonical model, registration and source bindings, explicit unassisted flags, the original scorer and privacy scan, AC, exclusive queue, zero swap, all approved idle, sample, timeout and exit guards, observed MLX and process peaks below 12 GiB and a verified KV charge including private reserve. Independently verify correction writes against pre-pack bits and actual V64 fields, immutable active and padded memory, and real native read witnesses. Count replacements once per corrected coordinate per KV group per call, before fan-out to the five query heads. Require 63 native steps. Prediction 63 is never fed back.

The pure Python API is an **additional veto** after that external replay. Pass an ordered prefix to frontier.assess(records). Each projected dictionary supplies index, name, role, prompt (full SHA-256), profile 'k32-v64-prompt-vfix1', ids, kv in the original logical v1 format, primary and side. The primary fields are exact, positions, visible (ID count), stop (ID or null), assisted and foreign. The last two must be false. Only the approved plain numeric vocabulary is interpreted independently. Unknown pieces hold for primary review. Side is null for reference. Other arms supply sha256, after, groups, changed and applied. The digest must bind the same canonical correction data before and after the run. A consumed technical failure instead supplies only the five identifiers and a failure code from the module. Malformed, reordered or continued-after-failure input is rejected.

Control and shadow must match every historical ID and each other’s complete active state. Compare historical roots wherever available. Candidate and observer must also agree on all 64 IDs and their own two snapshots. For every arm require the same prompt planes, immutable prefix after decode and initial prediction as stock. Equal consumed histories require equal first-layer final tensors. An unexpected collision on different histories withholds evidence too. Across different policies a change after the first stop is visible but carries zero answer credit. Across equivalent paths it fails parity. Preserve the original strict grade even if the additional exact numeric and stop-ID veto fails.

The summary keeps observed scores, checked pairs, technical failures, scored misses and untouched cases separate. The API never authenticates a physical launch or decides eligibility. Any later deployment would still require matched performance, independent safety checks and a separate decision under the original qualification process.
