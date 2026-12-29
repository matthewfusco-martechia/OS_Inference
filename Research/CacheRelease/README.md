# Can late G64 attention release its dense operands earlier?

**Disabled source proposal for one-shot M5 Pro 32K only.** No executable, build, input, device observation, launch permission or memory credit is produced here.

## Why this is testable

The separate footprint-02 summary for both questions places the first lifetime task peak at the prepared observation. The current process peak exceeded the corresponding original by 246.984 MiB on dictionary and 238.969 MiB on logbook. Prepared MLX active differed by at most 256 bytes. Both had 1,485 MiB allocated KV. Prepared cached memory rose about 202 MiB, and the interval high rose about 148 MiB. Each counter has its own scope. The high is reset between phases. Adding peaks or subtracting a cache snapshot from the process maximum would be invalid. Those figures are supplied context only. The code does not open that capture.

The independent source of evidence is the published, *stopped* chunk-01 series at the tighter 32,768 pitch. `opportunity.py` validates exact published bytes for both stopped summaries, the plan and all six finished events. It never reads a prompt. At layer-40 host submissions the three unmodified controls show these average changes over chunks 12→15, measured separately in MiB per chunk.

| Control | Active | Cached | Current task footprint | Lifetime task rise after chunk 8 |
| --- | ---: | ---: | ---: | ---: |
| 00 dictionary | 15.979 | 23.948 | 39.927 | 355.172 |
| 03 logbook | 15.979 | 23.948 | 39.927 | 355.172 |
| 05 dictionary | 15.979 | 23.948 | 39.932 | 359.063 |

A full BF16 K+V conversion grows by 2,044 × 4,096 bytes, or 7.984375 MiB per chunk. The observed slopes closely track two, three and five times that amount. These are asynchronous observations. They do **not** identify individual buffers, prove exact overlap counts or establish the same slopes for the current 33,792 pitch. The unchanged tight prefix through chunk 8 leaves a possible 355–359 MiB late window in the task watermark. Those figures do not describe sampled process savings. Earlier synchronized rows 01, 02 and 04 show zero later rise and cannot supply another 250 MiB in that window. Chunk-01 stopped for busy conditions and chunk-02 for swap. Neither qualifies.

## The intervention

Use only the fresh `m5attnl` G64 resident-fused path from the reviewed LaunchFootprint inventory. Leave the first eight chunks, packed writes, query and scale preparation, final K/V-only layer, held token, native decode, FFN, observer and existing fallback intact. The original pitch and active cursors remain 33,792 and 32,767 rows. The K and V owners are unchanged across all 240 planes, at 1,557,135,360 allocated bytes. The child has no sharing, paused branch or actual chat reserve. A possible future 2,560-row reserve adds a separate 117,964,800 bytes to an independent KV ledger. No release or scheduling decision follows for any other reader.

For each of 312 history calls in chunks 9–16, create four ordered pairs of kernels. Each pair expands just two KV heads, reduces ten Q heads and writes one fourth of the token-major output. The next expansion and reduction consume a one-word MLX result from the previous reduction. Its value is the next group number, independent of Q, K, V and predictions. The graph orders the groups without a host wait, manual storage alias, cache clear, cap or change to the existing synchronization schedule. There is no shared mutable scratch or assumption that MLX actually recycles the old allocation in time. A final concatenation along the head axis precedes the original transpose.

Only the dense row stride and output pitches change inside the resident body. The generator inverts those edits byte-for-byte. The original full key length, BF16 affine expansion, original BF16 live rows, K16 arithmetic order, 64×32 query/key tiles, barriers, masks and stores survive. The query base advances by the original stride. Every call still covers 1,280 query threadgroups. There are 1,872 additional converter and reducer submissions together plus 312 concatenations at the graph level. No speed assumption is made.

A last-chunk dense pair is 133,951,488 bytes. Each group pair is 33,487,872 bytes. A full extra query output may cost up to 20,930,560 bytes per join. With one stripe outstanding per original pair and one extra join per pair, three changed pairs would save only 227.58 MiB of useful payload at the final width. Four would save 303.43 MiB. These are sensitivity examples, not observed concurrent counts. If all four subpairs and outputs stay live, even the simple per-layer payload comparison **grows** by 20.125 MiB with 16 KiB rounding, including the scale, four bound vectors and five scalar tickets. The allocator can behave worse. The intervention fails if the end-to-end measured peak fails to move.

Earlier TightCache removed only 45 MiB of logical capacity. ChunkDrain changed synchronous waits. The prior RestorePeak idea targeted split attention on the ordinary joined v9 cache. This experiment directly changes the shape and dependency graph of the accelerated resident expansion. It does not apply to K32, a shared edit or a retained chat, and does not implicitly stack any earlier variant.

## Offline checks

Run from this directory with the repository’s Review tree in place.

    python3 -I -B -S test_release.py -v
    python3 -I -B -S overlay.py | shasum -a 256
    python3 -I -B -S opportunity.py | shasum -a 256

Expected outputs are 9 passing tests, `239898052c6067d971b185876f294b8b8d4232c40321ec46f389ee87b82ff74f` and `10d924d8ba65d2db319517f21c9bbae8fa7939055c0499fe7e66991c7a66f124`. CPU tests cover the generated source, all eight row partitions including the odd tail, every head and channel at packed/live seams, independent input strides, GQA indexing, exact arithmetic-source recovery, fallback, missing or altered markers and the stopped controls. They do not test compiler acceptance, Metal ordering, peak savings, physical buffer identity or BF16 results.

Extending the byte-verified 28-file historical LaunchFootprint Swift source inventory in memory changed three files. The resulting digest map had SHA-256 09922c6d982c849577415ab872815ebda3b688061876413b1e50f32b8a4242cc. That historical kit is separate from the CPU checks above. This confirms source composition only.

## Separate operator and host prerequisites

Any later device study needs an independently reviewed plan, source and product inventories, an external pin and the existing exclusive supervisor. No script here can invoke them.

1. `overlay.operator()` returns the three generated Swift sources as a dictionary of bytes for a **separate synthetic** review. Use the original pinned MLX and M5 Pro environment and the trusted queue/power checks. Only `OS_CACHE_RELEASE=check` and no CLI arguments select that program. Require successful exit, empty stderr and `overlay.check_operator(stdout_bytes)` for all eight affected positions. The prerequisite compares 418,609,152 BF16 dense operand words against the regular expansion and MLX dequantization with original live rows, plus 83,717,120 final words against the original resident operator and the causal MLX reference. The actual chained path runs before the independent slice comparisons. A failure, missing row or fallback stops here.
2. A separate trusted controller must first reauthenticate the **complete** LaunchFootprint parent stage `9506292961cfa33309902b34cd8a159d15817a0446f6c16a08f31978b11c28c6`, its linked objects and inputs. Pass only its full original Swift byte dictionary to `overlay.extend(files)`. The original source-set digest must be `bcc198534f689884f6be4a6fb5bd1cc58118eeea243701b2ec9a5e42216dbaed`. Reissue the file inventory for a **new isolated** product retaining every parent compiler and object check. Exactly three files in `sourcets32` change. The CLI here hashes the public template for TimedState with its original placeholders. It does not claim full host composition or a binary fingerprint.
3. Register one new executable, fixed original G64 32,704-ID prompts and all existing launch, state, quality and AC checks. Compare each question in both orders. Proposed sequence is dictionary whole→stripe, logbook stripe→whole, dictionary stripe→whole, logbook whole→stripe. All 64 predictions are charged on every child. Require the original queue/power flags and policy, `OS_LAUNCH_FOOTPRINT=1`, original timed-state flags and one explicit `OS_CACHE_RELEASE=whole` or `stripe`. Other values reject. Counter witnesses are `CACHE_RELEASE whole 585 0 0` and `CACHE_RELEASE stripe 585 312 1248`, each immediately before the original TIMED_STATE line. Counts describe constructed graphs. Hash the original complete stderr first. `overlay.strip_witness(raw, arm)` removes that one line only for independent original-protocol verification. It supplies no other verification. Keep the original clocks and observer cost.
4. Retain every attempted job and the first failure. Stop on any missing or invalid control, altered outcome, missing sample, pressure/AC failure, swap, fallback, missing graph count, changed route or digest. Preserve both original wrong G64 scores, dictionary 0/8 and logbook 4/8, exact IDs/text and complete prompt and active-state comparisons against the frozen same-profile control and each other. No quality credit. Require the original strict process limit below 12 GiB throughout, before discounting anything. Require at least 262,144,000 bytes saved **on every pair** in both the sampled process estimate and lifetime task footprint. Veto a rise in wait4 RSS, task lifetime RSS or the prepared MLX high. Keep first ID, first visible and last ID each within 3% of the matched whole path. Even a complete pass would support only further review of this fresh profile. Sampled throughput and residency still cannot bound a future admission.
