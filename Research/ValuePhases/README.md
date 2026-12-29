# Which phase changed the free digit at index 43?

**The existing observations cannot separate the two phases.** On one previously scored logbook question, the K32/V64 and K32/V32 readers generated the same 43 leading IDs. At index 43 the same two digits occupied ranks one and two in reverse order. The BF16 logit for the correct digit minus that for the repeated station was +5.25 with V64 and −4.00 with V32. The observed joint change was −9.25. Neither reader completed the task correctly.

| Published control | Original | Sham | Exchange |
|---|---|---|---|
| G64 | 4/8, capped | 4/8, capped | 4/8, capped |
| K32/V64 | 7/8, stop 48 | 6/8, stop 48 | 8/8, stop 55 |
| K32/V32 | 7/8, stop 55 | unavailable | unavailable |

K32/V64 got Birch and omitted Elm. At 48, stopping led a space by 3.375 after 48 correct IDs. K32/V32 repeated Cedar in place of Birch and later supplied Elm. Its history at 48 already differs. The V32 control remains diagnostic only. It also lost strict completion on the project baseline and agent B in the earlier groups comparison. Keep the official scores. Count one document and one question for this digit contrast. Additional observers, repeated controls and forced work beyond the first stop add no examples.

## Offline check

Run these commands from `Research/ValuePhases` in the repository.

~~~sh
python3 -I -B -S diagnostic.py
python3 -I -B -S test_diagnostic.py -v
~~~

The reader hashes eight fixed public verified.json summaries before parsing any result. It checks the two profiles against K32-02, groups-comparison, order-01, choice-01 and digit-01. K32's prompt and final roots also match the earlier choice observer. V32's state roots come from its own off/on pair in digit-01. Earlier V32 groups data supplied output identity only. No path argument, new prompt, model, tokenizer, native worker or device is needed.

The dictionary supplies a separate traversal control. Across lh-01, hsk-01 and hsv-01, the rounded layer-major arms matched their references on 64 IDs, all eight fields, stop 55 and both active roots. Joint BF16 and K-only lost two fields. V-only retained all 64 IDs despite changing both roots. This is one dictionary. Its rounded traversal kept a separate last singleton. The proposed streaming singleton needs fresh proof on the logbook with both widths.

## A bounded prospective test

Use one authenticated binary, ordinary greedy feedback and the unchanged public original question only. P chooses historical V precision in prompt attention. D chooses the V representation exposed to native decode, including its reads of the prompt, earlier generated IDs and the current appended row. Keep K32, positions, current BF16 prompt operands, stop policy and the original 64-ID audit constant. A width denotes the whole path including its packer, cache updates and reader kernel. If different implementations are needed, a change identifies a phase of that route. It cannot isolate individual quantization instructions.

| Independent processes | P | D | Requirement |
|---|---:|---:|---|
| 0, 1 | 64 | 64 | Reproduce digit-01 K32 off/on |
| 2, 3 | 32 | 32 | Reproduce digit-01 V32 off/on |
| 4, 5 | 32 | 64 | Change prompt attention alone from K32 |
| 6, 7 | 64 | 32 | Change the native representation alone from K32 |

Use observer off then on in each row. Both diagonals must reproduce all 64 free greedy proposals including the audit tail, the two active digests for their own width, and the recorded top two scores at 43. Reject incomplete pairs, incorrect controls, missing observations and unverified memory. Never supply answer tokens. Freeze both crosses before execution. Preserve adverse outcomes, including any shift before 43, and allow no retry. No study in this folder can launch these jobs or authorize them.

1. Stream one layer at a time. For each actual V projection, write P and D independently from the same BF16 source. Requantizing P to D would confound the comparison. Retain the D-format tape and release the one-layer P tape only after the singleton. Keep all actual buffers disjoint from mutable decoder storage. Use the same strategy on diagonals.
2. Process the first 32,703 rows as 15 × 2,044 plus 2,043. All 40 layers append, with 39 first-span and 585 history attention calls. Layer 39 still stores keys and values. At each layer also evaluate the row at 32,703 as the ordinary singleton against its 32,703 earlier rows. Require 40 singleton queries. Preserve each layer's singleton result for the next layer. If changed traversal, strides, kernels or lifetime cannot reproduce both original controls, stop.
3. Hash the active P planes in the original per-layer canonical format before discarding each layer. Compare to its own P control at 32,704 rows. Also check equal K-stream, raw V-source and singleton-output digests for a fixed P, and equal packed first-layer D digest for a fixed D. Recheck the D prompt slice after native completion. Compare both D snapshots within each off/on pair. No archived mixed-state root exists.
4. MLX emits prediction 0. Native decode consumes 63 generated IDs, starting at row 32,704. Its 2,520 layer calls include 82,414,080 prompt, 78,120 prior-generated and 2,520 current logical row visits before counting the eight KV heads. Native step 42 consumes ID 42 at position 32,746. The observer may inspect the complete BF16 logits after argmax to recheck ranking. No intervention feeds back into that command. Prediction 63 is never consumed.

The mixed four-layer test changes both phases, earlier-value tests earlier chunks on a different precision path, generated-history changes prior generated rows, and coefficient fitting changes prompt writes. The existing matched, crossed or borrowed histories supply some IDs. This contrast uses the already observed free V-width reversal. It does not depend on a mixed reader victory or provide a new assisted continuation.

## Reading future receipts

`contrast.py` exposes `summarize(rows)` for an independently authenticated, complete eight-row list. The synthetic envelope constructor in `test_diagnostic.py` specifies the required fields and order. The code tests the analysis contract only. A future primary verifier must independently attest the source, prompt digest, memory ownership and guards, resource traces, exact score and data provenance before normalization. It must preserve failed starts and adverse answers. Missing or corrupt summaries raise ValueError. No physical crossed records exist here.

The primary observer must compare intended P and D writes on every active V channel against independent direct packing of the same raw input. The native counters cover 63 appended rows per layer. Require actual sampled pre-accumulation V reads for each listed nonempty call, four channels per KV head. Preserve direct-span/current BF16 behavior. Recheck the 240 descriptors, bounds, immutable prompt, active rows, finite operands, poison padding, source lifetimes and feedback. Omitted buffers or missing singleton and native coverage veto the result. A count alone cannot prove hardware execution.

At 43, compare the same two score alternatives only on identical free histories. Let a, b, c, d be the signed margins in table order. Effects relative to K32 are c−a and d−a. The residual b−c−d+a measures interaction on this margin. All four choice patterns fit the published diagonals.

| Which crosses switch winner? | Conditional reading |
|---|---|
| P only | Prompt route alone suffices here |
| D only | Decoder route alone suffices here |
| Both | Each single change suffices here |
| Neither | The joint setting is needed among these tested settings |

A tie, third winner or different earlier ID leaves the directional question open. At 48 only an identical 48-ID prefix supports a comparison with K32's premature stop. Preserve the actual stop separately. No joint stop effect, performance, service, new-data or deployment credit follows.

## Feasibility limits

Retaining a full second V cache would exceed 2,850 MiB with workspace and chat reserve. Streaming instead models 2,357.516 MiB with D64 and 2,447.516 MiB with D32. The latter leaves 112.484 MiB under 2,560 MiB. The larger ledger includes a 1,650 MiB prompt mapping at pitch 33,792, a 25 MiB native tail, a future 125 MiB private reserve, a 610.5 MiB workspace allowance, a 20.625 MiB temporary P tape, 15.094 MiB of guards, 1 MiB of counters and a 311,296-byte observer. Every item uses whole 16 KiB pages.

These are proposed budgets. Instrument all backing allocations and overlapping lifetimes separately, including comparisons and temporary views. Reject any unexplained storage, cap breach, missing sample, sleep, loss of power or lock, swap, unexpected fallback, or process peak at or above 12 GiB. Real allocator behavior and whether the new singleton traversal can exactly reproduce both diagonals remain untested.
