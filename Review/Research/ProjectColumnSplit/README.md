# One owner per matched gate and up column

**Hold both G64 readers.** This is an operand and scheduling prototype for one candidate split. It has no executable launcher, registration, measured gain or permission to dispatch. The first veto is the authenticated [MatrixParity](../ProjectMatrixParity/README.md) outcome. An absent or interrupted result blocks this path. A failed comparison retires this arithmetic even when a final BF16 cast would hide the difference. Matching there would justify only a separate packed arithmetic diagnostic.

## Offline replay

From the review root, with Python 3.11+ and the standard library only, run

~~~sh
D=Research/ProjectColumnSplit
python3 -I -B -S "$D/test_split.py" -v
python3 -I -B -S "$D/fixture.py" | shasum -a 256
python3 -I -B -S "$D/split.py" | shasum -a 256
~~~

The fixture gives `235fb63048a61033afa1c2e98484da721c3041198462b94c8fcc0a042c5e5fab`. The source and budget report gives `ea633d3860aff4866abeb5bb53171bec8032380ce5bf3353aadc6d9aa8e64252`. The latter deliberately has no physical result input. [split.py](split.py) pins its source inputs, the holdout plan, the K16 controls and [SpeedFrontier](../ProjectSpeedFrontier/README.md), which verifies the public trace and AC-02 inputs. No checkout of MLX or model data is needed.

[fixture.py](fixture.py) compares the packed plane indexing with an independent dense integer dot over two consecutive affine64 groups, both roles, 32 columns and every K16 prefix. All intermediate sums are exactly representable. Tail groups have 16, 15, 12 and 11 live rows. The fixture checks the padded zero rows and emits only the live BF16 suffixes. Tests reject swapped roles, reversed nibbles, broken carry, bad timing dependencies and geometry. This checks mapping and a narrow arithmetic domain. It cannot establish BFMOPA versus Metal behavior with real cancellation, exponent gaps or different zero signs.

## Source and transaction

Keep 39 bulk layers and the ordinary 2,048 / 2,044 chunks, including their one-row-short final bulk chunks. Retain layer 39, all prompt positions, attention, state, first token and the full 17,408-term down reduction. A single CPU owner gets the last 2,176 gate and matching up columns. The GPU owns the first 15,232. Neither output has a split K reduction.

1. Enter before generating or evaluating the normalized input. Require the original BF16 contiguous input and affine4 group-64 immutable weights in CPU/GPU-readable storage. Fence the producer before starting either owner. Pin the owning buffers through both completions and validate roles, offsets, disjoint writable ranges, device, extents, pitches and group count *before* dispatch. Any materialization, GPU readback, host wait or layout conversion belongs in the charge.
2. [Suffix.inc](Suffix.inc) takes each weight plane starting at output 15,232. `geometry` reports offsets in UInt32 codes or BF16 coefficients. Pack A once, then decode 32 columns of both projections at a time from the original words. A high nibble uses the original scaled mask and the coefficient is rounded back to BF16. Each K pair updates four resident ZA tiles sharing A. Zero once per 16 rows, carry through all 320 K16 panels, store each live BF16 product once. The optional audit records one named paired tile at every FP32 boundary. The scalar panel decoder, checks and ZA stores all count. No vector decoder throughput is assumed.
3. While the CPU runs, submit the two short compact prefix calls or one long fused prefix in [Prefix.metal](Prefix.metal). Only the long output uses full pitch. Independently verify the swizzled 238×32 or 476×32 grid of 128 threads. After both completions, acquire the CPU results and join on Metal. The short activation reads the two compact owners and directly writes a full-width array. The long join fills the untouched suffix of the same full-width destination. There are no simultaneous writes to that destination. Preserve all BF16 activation casts, check every word against the original activation, then use the unchanged down kernel. This avoids an extra activation concatenate relative to a naïve split. It earns no credit against the incumbent.
4. `boundaries` accounts for the interval union of the two owner lifetimes and charges every gap through activation and down. These are host fences. Device overlap requires independent GPU clocks. Keep the same normalization through down boundaries for the unsplit control, including lazy evaluation and queue drains. On failure or cancellation, drain all in-flight owners, discard the candidate state and end the attempt. Keep the existing path for unsupported inputs before starting. Never rerun an advanced cache.

`parts()` returns CPU source prefixed with the [SMEParity](../ProjectSMEParity/sme.cpp) ABI, feature, type and FPCR guards. Isolated review requires `PROJECT_COLUMN_SYNTHETIC=1`, Clang 21, Apple arm64, strict FP, FPCR 0 and 64-byte SVL. `append_to_mlx(files)` accepts only the two pinned generated Swift byte strings in the public holdout hash inventory. It appends the Metal wrappers to the matching original vector and fused helpers in memory. They require the original MLX Metal preamble. A future host would need direct shared-buffer command ownership, especially for staged completion of the long activation. No mutable MLX alias or free graph boundary is assumed. The native fragments have not been built or run.

## Stop test

The [AC-02](../../docs/prefill/project-cycle2/evidence/ac-02/verified.json) mean and [SpeedFrontier](../ProjectSpeedFrontier/README.md) dictionary command unions price **only** gate/up, excluding overlaps with unselected roles and scaling the trace to the AC-02 mean. They include fused activation at 32K. At 8K assume no change in the separate activation cost. All other work stays fixed. Unlike the broader [Heterogeneous](../ProjectHeterogeneous/README.md) scenario, this split cannot borrow any QKV, attention or down savings.

| Conditional service estimate | 8,192 | 32,704 |
|---|---:|---:|
| Current first ID, seconds | 8.255 | 45.091 |
| Gate/up charge C, seconds | 3.605 | 14.619 |
| Layer-chunk pairs | 156 | 624 |
| Useful helper work, trillion ops | 14.236 | 56.838 |
| Free helper and linear GPU, maximum request reduction | 5.46% | 4.05% |
| Same with 50 µs handoff per pair | 5.37% | 3.98% |
| Ideal minimum helper rate for 3%, TOP/s | 4.250 | 4.295 |
| Maximum mean helper time, ms | 21.474 | 21.209 |
| Additional serial slack if fully hidden, ms per pair | 1.251 | 0.711 |
| Minimum overlap with a 5 TOP/s helper | 93.14% | 96.10% |
| Minimum TOP/s at 75% overlap | 18.23 | 32.05 |
| At 75% overlap and 2% GPU slowdown | 26.93 | 75.76 |

Use two operations per multiply-add. For helper time H including packing, GPU time G = 7C/8 and overlap fraction f, charge G + H − f min(G,H) + handoffs. Require a saving of at least 3% of the current *whole wait* at each length. The illustrative 50 µs per pair includes all new boundaries and epilogue costs. The model assumes perfect size scaling, one joined pair per layer and no unrelated contention. It is a favorable sensitivity, with no implied silicon peak. Even free assistance at this split cannot close the 30% or 60% goals relative to original AC-02.

One stage reads 12,533,760 packed suffix bytes, writes 42.5 MiB of expanded panels over time and calls 89,128,960 ZA updates. Logical ZA input loads alone reach 7,130,316,800 bytes per stage, requiring 332 / 336 GB/s of effective register input delivery at the ideal thresholds. The CPU ledger includes A packing, coefficients, repeated loads, result staging, padding and live outputs. The GPU ledger counts named arrays once per dispatch. These are instruction or array volumes. Physical traffic, cache behavior, concurrent rates and slowdown are unknown.

The reusable workspace needs 22,151,168 bytes for padded A, one gate/up panel and FP32 staging. Short compact pairs replace the ordinary gate and up outputs. Long adds 4 × rows × 2,176 suffix bytes, bringing the total extra named space to at most 39,942,144 bytes. Audit adds a separate 1,310,784 bytes. Zero-copy needs proof. Reject unknown live backing, failure to protect chat and existing reservations, a 12 GiB breach or a stricter parent memory failure. Named capacities and sampled peaks cannot certify the whole footprint.

## Before considering a device experiment

Use only the completed parent replay with independent plan and evidence pins. `predecessor(replayed)` interprets its result **after** that authentication. It checks all ten AC cases, 733,696 FP32 words per arm and zero failures. A positive result still grants no launch. Require a separate frozen synthetic registration and preserve every interrupted or failed comparison. First compare all expanded BF16 words and all paired K16 prefixes against the original Metal helper, including both high and low nibbles, signed zero and adversarial carries. Then compare all live product, activation and down words, seams and guards for every width. Stop at the first discrepancy.

Only after these conditions, a permitted timing screen would include each side's complete packed work, normalization, fences and down in both AB and BA orders. Stop if even the helper-only weighted service misses the table or either order misses the required saving after charging overhead at either length. Any later zero-reuse first-read trial must check every generated ID, active KV byte, route and unchanged scorer with independent memory, power and swap controls. Kernel-only wins do not authorize a reader.
