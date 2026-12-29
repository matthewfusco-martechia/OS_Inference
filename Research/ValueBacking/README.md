# Measured backing for the two value controls

This offline generator implements a new source registration for four fresh correctness checks. It preserves the original [ValueDiagonals](../ValueDiagonals/README.md) source. The first source checked logical tensor lengths and the MLX high-water mark. Those observations alone cannot establish how much KV backing was live. Neither 32K answer passed the original strict score.

## Offline reproduction

From this directory run

    python3 -I -B -S test_overlay.py
    python3 -I -B -S overlay.py | shasum -a 256

The second command hashes canonical compact JSON including its trailing LF. The original diagonal pin is 'fc5bbdeb33a8731672f81e5d728831e996500f086fa5bbb6dc5cd5fe622b9741'. This overlay produces '0d9cf7e3d0b9694d883a826346a3cbcb112a036ffe4cf128876154cc470fc0f8'. Neither script contains a build or job entry point. Tests import only source and previously scored controls, and synthesize the allocation records. They substitute synthetic plane digests only inside an isolated test of the four-job sequence. The actual reader rejects those digests.

## What the source measures

The overlay changes only PromptReader.swift and MetalBackend.mm. The grouped Metal kernels, native submit method, logits, prompt allowlist, command and score anchors are identical to the earlier stage.

The registered MLX API exposes Memory.bufferSize for evaluated arrays. It counts distinct backing buffers at allocator length. MLXArray.nbytes describes the logical view. The two pinned shard arrays retain their original addresses for the reader's lifetime. Each is checked against the corresponding native mapping, including page rounding, with distinct allocator backing. The reader owns those arrays outside NativeHandle to avoid a finalizer cycle. Checkpoint contents never enter the report.

MLX caching is disabled for this diagnostic in all four processes. The cache must read zero at each boundary. Operand copies use evaluated row-contiguous MLX storage so that comparing a source, a repack or a tape slice is charged by the MLX allocator. Shifted or transposed values cannot be interpreted directly as row-major bytes. Reads hold a strong reference through each pointer borrow. The independent write check copies the BF16 bits to a separate allocation and checks disjointness. The actual D source and the temporary layer P tape must have separate backing, including the final singleton. Their measured sizes must match their page-aligned extent. The entire D backing is rechecked after decode.

Each synchronized boundary captures active bytes and peak active bytes. The next window begins with the previous endpoint. The code saves the previous high-water before resetting the process-wide MLX peak counter. A reset can leave that raw counter at zero during a later window without new MLX allocations. The maximum of both endpoints and the raw high-water still covers that window. The private readout retains every window and checks the maximum over all four. No other MLX users can share the process.

| Window | What remains charged to the KV upper bound |
|---|---|
| Model setup up to reservation | No KV exists yet. Retain this peak for the separate process hold. |
| Reservation and embedding | All active MLX backing except the two pinned weight mappings |
| Forty layer passes through the singleton head | As above, less the minimum proven untouched hidden storage |
| Cache audit and native decode | All active MLX backing except the two pinned weight mappings |

At most one of the 17 hidden spans changes at a time. Each of 680 steps retains the other sixteen through assignment and checks their unique backing against the pinned shards. At least 30,660 × 5,120 × 2 bytes remain independent throughout the layer window, including before its first update and after its last. The deduction is only 299.4140625 MiB. The changing span, all active K and V, full pack and write checks, attention and all other MLX temporaries remain in the upper bound. The owner restores the earlier pool policy after the one-shot read.

The native backend records 25 direct buffer allocations and 483 zero-copy wraps. It checks pointer identity and length on wraps and charges excess reported allocation size. Each direct allocation is rounded up to 16 KiB independently. After all commands finish, five aggregate counters occupy 40 bytes of unused witness slack below the logits boundary. Shader addresses and all other poison checks are preserved. The private suffix and witness arena remain fully charged.

## Interpreting the charge

The verifier page-rounds each MLX window after the permitted deductions and takes the largest. It adds observed native scratch, excess wrap charges and the full private tail and witness mapping, conservatively treating them as concurrent. Future private chat reserve and the published guard allowance are added separately. The registered policy charge is the larger of this upper bound and the published nominal budget plus observed direct and excess native charges. The name 'ledger_peak' in the inherited protocol denotes this policy upper bound. It is neither a point estimate of used KV nor a resident-memory reading.

| Widths | Nominal MiB | Minimum after scratch MiB | Remaining at minimum MiB |
|---|---:|---:|---:|
| P64 D64 | 2357.515625 | 2368.546875 | 191.453125 |
| P32 D32 | 2447.515625 | 2458.546875 | 101.453125 |

The 25 requests sum to 11,341,592 bytes. Their minimum rounded charge is 11,567,104 bytes. Larger native allocations, excess zero-copy backing or a larger observed upper bound reduce the remaining room. Reject a charge above 2,560 MiB. The measured bounds include buffers managed by these allocators. Process-wide runtime, compiler caches, drivers, object metadata, heap fragmentation, system memory and the actual cost of serving chat require separate guards. No foreground ticket is served here. This procedure can conservatively reject a physically valid path.

## Private owner integration

1. Load overlay.py via runpy and call compose(root). The allowed root is the current verified research checkout. Require the independent source digest on the returned manifest and the exact original 77-file Release inventory 'f3ca968e2cc2ba4a29bf74b7bbef517c19f3d0f2971be7edc0f065ab4840eaf6'. Require the exact published ValueDiagonals source. Use a new tag, source role, executable value-backing and isolated assembly receipt. The ordinary MixedProbeHost builder would generate the previous executable. A future owner must bind its manifest, sources, commands and EXE together in the isolated build and both check functions. Preserve the unchanged package, modules, object, bundle and toolchain checks. Keep the original host separately for model authentication.
2. Register only 'original' with the checkpoint and question digests in the new manifest. Pass only this one fixture. Use a dedicated single-fixture inventory and four-process plan. Do not substitute a token-derived prompt. Pin the two regular shard byte lengths from the authenticated physical targets in registration order, and require the same lengths and the same approved alias bindings before and after each attempt. The private reviewer uses these independently attested lengths. It never opens a shard.
3. Four independent processes in order P64/D64 off, P64/D64 on, P32/D32 off, P32/D32 on. Use the supervisor's unchanged clean model and offline environment, then add review.environment(i). Observe values must be literal '0' or '1'. Preserve the original queue, migration acceptance, AC, idle, swap, wall and monotonic clock, sampling coverage, disk, no stderr and exit guards. Preserve one-shot markers and external terminal hashes including orphaned or failed attempts. No automatic retries or crossings.
4. Read review.packet(stdout_bytes) on successful exit. Use the four-job envelope of ValueDiagonals, with the new stage digest. Apply review.account(i,packet,shard_sizes,root=root) and use its exact 'ledger_peak'. A false 'within_cap' or any missing check consumes the slot and blocks subsequent work. Use the largest of mixed_trial.coverage's 'sampled_ledger_high', 'estimated_resident' and 'rss' as 'process_peak'. Include any valid terminal ledger reading. These are separate from the derived cache charge. Hold at 12 GiB for any measured process or MLX high-water. Preserve all underlying trace checks and the independent model, plan and binary checks. Reject a missing or unexpected field. Keep failed raw records privately even if only the refusal digest can be retained in a normalized envelope.
5. Call review.audit(records,stage_pin,shard_sizes,root=root) on each prefix and in replay. Use exactly the same authenticated plan, external pins and stop behavior as the owner. It checks every new backing field before projecting a private copy to the frozen ValueDiagonals validator. No new acceptance is possible from a partial sequence. Interpreting the answer also requires the original scorer on the observed request through its first stop. Compare to the corresponding digit-01 anchor for that width. The five-case mixed validator would require different job and state schemas. P64/D64 must retain 7/8 with Elm missing at stop 48. P32/D32 must retain 7/8 with Birch wrong at stop 55. A favorable but different answer still fails reproduction.

The owner must authenticate the surrounding environment, measurements and registration. These pure adapters cannot verify a caller's lock, binary, shard lengths or process counters. A local success never grants permission to launch, cross widths or advance a reader.

## Inspection findings and remaining risks

* Project-release MLXArray+Bytes.swift defines .copy as contiguous and .noCopy as dependent on the original array's lifetime. The frozen P/D mapping borrows are read-only with live owners. Metal receives writable storage only for the separate tail and observer. The 63 native writes do not overwrite prompt rows. The generated observer takes prediction 43 from native step 42 after greedy selection.
* MLXLMCommon/KVCache.swift uses .none at length one and .causal for ordinary full-context multirow attention. Qwen3.swift routes an untied head through the final norm and projection. The generated reader checks the untied, quantized layout. The layer-major singleton must still reproduce both diagonal trajectories because this execution order was never proved by the separate dictionary control.
* The inspected MLX source exposes Memory.bufferSize in Memory.swift and records the full external mapping in backend/metal/allocator.cpp. The original Release object exports the bufferSize symbol. Swift module compatibility, Metal resource accounting, macOS page behavior, live singleton and observer parity, and performance of many synchronous copies remain unconfirmed. The control fails closed if these requirements do not hold. This overlay is uncompiled. Disabling the reusable pool and measuring high-water windows changes scheduling and allocation behavior. No latency inference is justified.
* Identical P and D widths cannot prove which equal-valued operand a future crossed reader consumes. Any crossed path needs a new independent witness on unequal operands, separate registration and explicit approval.
