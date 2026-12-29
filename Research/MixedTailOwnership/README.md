# Separate native tail for the mixed-value reader

**Disabled. CPU checks passed.** This experiment asks whether a fresh 32,704-ID prompt can remain read-only while a decoder appends 63 rows, preserves K32 control state and exposes its actual K/V operands for inspection. No native binary, execution command, registration or hardware results are included. The existing engine, MLX fallback, [reader](../LongContextRecovery/README.md), [state checks](../MixedStateAudit/README.md) and scorer remain unchanged.

## Reproduce from Intelligence

~~~sh
D=Research/MixedTailOwnership
python3 -I -B -S "$D/test_tail.py" -v
python3 -I -B -S "$D/verify.py"
python3 -I -B -S "$D/stage.py" | shasum -a 256
~~~

The last command hashes the public source receipt including its newline. Expect `b5dac743ef21c4af2d8d9cdf7bc3cf937e25730d3c8b8cb466c0f26cc8bac097`. The pinned parent receipt is `51dfc55a4de272ed5c0c281c28d04346d5cc449b927a377f201e91c0a5941e1b`. `stage.sources()` derives seven isolated translation units in memory. `verify.audit_sources()` checks the derived hashes and the immutable prompt and writable append bindings. No model, tokenizer or prompt is needed.

## Ownership and addressing

* The private translation units refuse the old generation ABI. Swift retains the evaluated MLX owners through the synchronous native call and subsequent checks. Const Cmlx addresses must agree with read-only no-copy views, with the correct shapes and head strides. No pointer into a Swift Data borrow becomes a destination. Metal's buffer constructor requires a mutable pointer type. Its one cast of a prompt address is confined to wrapping for device-const shader inputs.
* A distinct anonymous writable mapping holds the 512-row suffix plus a 256 KiB witness area. All planes span whole 16 KiB pages. Validate lengths, exact writable order, adjacency of the witness, all pairwise ranges, null descriptors, and the 240-to-232 mixed mapping before submission. The model owner and every mapped address must remain stable. The normal and exception paths drain submitted work before releasing the mapping. The Swift owner clears and unmaps on ordinary destruction. Physical erasure is unverified.
* For head `h`, token `t` and per-head row width `w`, read prompt bytes at `(33792*h + t)*w` through row 32,703. Otherwise use suffix bytes at `(512*h + t - 32704)*w`. The cursor limits the last read to row 32,766. Packing uses the local suffix row, while rotary position, attention length, feedback, and the original append formulas retain their ordinary semantics. The first ID comes from prefill. Only 63 of 64 predictions feed back. Hash the active prompt followed by active suffix within each head to retain the original logical framing.
* `verify.prove_writes()` enumerates append destinations and checks the translated rows. It accounts for 3,064,320 active suffix bytes for K32 and 3,435,264 for mixed. Runtime guards require finite BF16 tails, nonzero dense head-rows, untouched 0xff padding, and unchanged prompt bytes including slack. Entirely 0xff packed head-rows are inconclusive and fail even if legitimate. A single valid 0xff byte can equal poison. The arithmetic proof, observed taps and hashes cannot prove every individual store, detect every transient write or authenticate arbitrary caller-owned pointers. Trust requires the pinned Swift allocator and a separately reviewed build.

## Counts and evidence

The sole witness receipt `tailCounts` contains integer counts. Keep borrowed memory, observed words, addresses and internal copies out of logs. Existing control IDs and state hashes stay in their original separately checked envelopes.

* With `OS_TAIL_OBSERVE=1`, the observed shader saves the actual pre-dot-product K and V vectors for one rotating lane of each KV head. It checks an older row, previous row and current row in layers 5, 15, 25 and 35 on each step. Swift compares 6,048 samples of four K and four V channels bitwise against the corresponding packed K32, packed V64 or dense BF16 storage. All unused bytes must remain poison. Observation off requires a fully untouched witness. The two kernels differ only by the tap body and entry-point name. Compiler arithmetic, scheduling, subnormals and signed zero can still affect comparisons. Any discrepancy holds the trial.
* For mixed prefill, require four direct and 64 history calls including the final singleton at each layer. With observation on, retain compact BF16 copies of the four singleton query, current key and actual output arrays. After native completion, recompute each singleton with its original scale and mask. Restore the current BF16 key and require byte-identical output. Then round only historical V to affine4 V64 in a separate equal-stride buffer. Require changed historical bytes, unchanged current V and changed finite output at all four layers. The alternate output never feeds generation. This tests sensitivity at the MLX attention API. It cannot establish every internal prefill load or prove every native store matched the original projected value.

## Future acceptance

After a separate authenticated primary replay and the unchanged official score, call `verify.validate(name, records)` with a prefix of four envelopes. Each contains `ids`, `state` from `mixedState`, and `counts` from `tailCounts`. Require fresh processes in order K32 off, K32 on, mixed off, mixed on. Use the five previously measured questions in the parent order. Stop on any hold or incomplete job and retain its evidence. A rejected prefix cannot gain credit from a later run.

Both K32 arms must reproduce all 64 archived IDs and both active snapshots across all 240 planes. Mixed must retain the first 33 comparable prompt planes. On and off must agree on all IDs and state within each profile. Preserve both original control misses. Require full ordered candidate answers through the correct stop. Output after stop earns no credit. The checker grants no launch or release eligibility, even for a complete set.

| Modeled charge in MiB | K32 | Four dense V layers |
|---|---:|---:|
| Prompt mapping | 1,567.5 | 1,757.25 |
| Native tail | 23.75 | 26.625 |
| Witness and singleton copies | 0.25 | 0.3359375 |
| Parent workspace allowance | 342.375 | 437.25 |
| Future private 2,560-row reserve | 118.75 | 133.125 |
| Total | 2,052.625 | 2,354.5859375 |
| Remaining under 2,560 MiB | 507.375 | 205.4140625 |

These are logical charges. The singleton checks run one layer at a time. MLX graph retention, allocator pages, temporary copies, overlapping lifetimes, and actual process high water remain unknown. Require a separate build and lifetime review, an authenticated supervisor, observed allocations within budget, the original power, queue, no-swap and sampling requirements, and process peak below 12 GiB before considering hardware evidence. No timing, shared-session or accuracy claim follows from these tests.
