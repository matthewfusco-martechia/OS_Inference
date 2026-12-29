# Which part of a fresh request can be shortened?

**Keep both prompt graphs.** The only transfer proposed here affects the time spent checking a supervised request. It cannot shorten prepared TTFT or make an incorrect answer correct. No approved plan, host, executable or checkpoint has changed.

## Native decision

| Observation | 8,192 | 32,704 |
|---|---:|---:|
| [AC-02](../../docs/prefill/project-cycle2/evidence/ac-02/verified.json) first ID, original → current | 10.320 → 8.255 s | 54.256 → 45.091 s |
| Still needed for 30% / 60% below original | 1.030 / 4.126 s | 7.112 / 23.389 s |
| Separate instrumented dictionary wait | 8.647 s | 44.965 s |
| Wait less GPU command union | 117.02 ms | 172.10 ms |
| Gaps within that command span | 9.13 ms | 9.69 ms |
| Instrumented held-row interval | 56.31 ms | 114.76 ms |

Subtract the union from each diagnostic wait **once**. If all covered commands retain their durations and overlap, eliminating everything outside their union would save at most 1.35% / 0.38% on those traces. Neither of the last two rows is additional credit. The [held-row observer](../../scripts/first_read/project_tail.swift#L30) inserts nine synchronous checkpoints. The [8K](../../docs/prefill/project-cycle/evidence/tail-8192/verified.json) and [32K](../../docs/prefill/project-cycle/evidence/tail-32704/verified.json) profilers changed the waits by +3.00% and −4.28% versus their own clean partners. The residual is a diagnostic sensitivity. It cannot bound clean waits or isolate host work, parallel submission, waits *within* a command, or materialized intermediates.

* The pinned 8K [extended adapter](../../scripts/first_read/m5_extended.py#L63) substitutes seven projections for 39 layers over four chunks. It delegates the remaining singleton to the original reader. In the pinned 32K source, sourcem5attnl/M5Unified.swift lines 123–177 build the packed forward including fused gate/up and activation. Layer 39 consumes only K and V. Lines 200–206 submit each of 16 cache graphs asynchronously and then evaluate the cache. The explicit final wait follows the chunk loop.
* In the same snapshot, PromptReader.swift lines 142–154 append each live chunk once and use BF16 live rows with affine4 history. At lines 278–304 the final prompt token uses the original model. Its prediction and the 240 cache tensors are evaluated, strides checked, and no-copy views borrowed through one synchronous native decode. The [source inventory](../ProjectTimedState/stage.py) binds this pipeline. The local [native implementation](../../Sources/OscillaEngine/Engine.cpp#L152) calls the first sink before starting native lookahead. [Metal](../../Sources/OscillaEngine/Metal/MetalBackend.mm#L251) wraps borrowed buffers, then writes subsequent rows in place. That checkout illustrates the API and does not establish a binary match. There is no demonstrated duplicate prompt or full-cache transfer to remove.
* A replacement that consumes the held row as ordinary native decode would expose different live-row quantization and reduction choices. A combined prediction/cache evaluation would need to preserve allocation and lifetime even under cancellation. Neither justifies a full reader rewrite on the trace margins. Reopen only if a clean, same-route comparison identifies at least 248 / 1,353 ms of removable occupied or uncovered work for a 3% screen. A faster arithmetic implementation can still change the occupied intervals.

### Correct completion

[AC-02](../ProjectCorrectLatency/README.md) got 2/4 and 0/4 strict correct answers per arm. [Fast K32](../../docs/prefill/project-cycle2/evidence/fast-k32-02/verified.json) reproduced 3/4 strict correct replies at 32K under a different profile and case mix. Its native mean was 45.381 s versus 50.534 s within K32. Both studies forced 64 predictions. There is no measured latency to the natural stop in these rows. Keep incorrect answers, caps and failures in all denominators. Use the original [NaturalState](../ProjectNaturalState/README.md) and [K32Completion](../ProjectK32Completion/README.md) panels for actual observer stop clocks and post-drain state. Those stages already provide single-decoder streaming. Moving the audit behind display or changing the prompt yields no stronger proof.

## A separate guarded-host transfer

The [TimedState runner](../ProjectTimedState/study.py#L349) authenticates the full eleven-file set including the executable before and after each process. [Tight](../ProjectTightCache/study.py#L102) reuses that launch function. Across its [eight public rows](../../docs/prefill/project-cycle2/evidence/tight-01/verified.json) full preflight took 5.224–5.443 s and postflight 3.040–3.256 s. Each includes more than hashing. [NaturalState](../ProjectNaturalState/study.py#L285) and [K32Completion](../ProjectK32Completion/study.py#L373) use the same [serial inspector](../../scripts/project/registration.py#L51). The last two separate digests cover [5.354 and 2.954 GB](../ProjectRouteBudget/result.json). Their independent streams permit at most 35.55% less elapsed **shard hashing** under equal linear per-byte cost and perfect parallelism. No model data enters this review.

There is a measured precedent in [Swift](../ProjectSession/CheckpointLease.swift#L140). Over six warm-file reopen pairs per length, parallel authentication reduced mean fingerprint time by 970 / 961 ms. Those measurements used a different software host and workload. The [8K study](../../docs/prefill/project-cycle/evidence/hash-8192/verified.json) got 20/20 tasks right and the [32K study](../../docs/prefill/project-cycle/evidence/hash-32704/verified.json) got 14/20. A comparable result would save roughly one second before launch and potentially another after exit. The latter can affect verified release only. Neither can be charged to the engine, GO-to-stop, or the [unassigned launch/exit residual](../ProjectLaunchAccounting/README.md). A reader that does not perform these scans obtains zero benefit.

[The proposal](path.py) exports only `transform(registration_bytes, parallel=True)`. The default returns the original pinned bytes. The isolated successor source hashes the probe and eight metadata files serially, then uses the owning thread and one joined worker on the two shard descriptors. Each digest retains its own exact byte order, 4 MiB reads and the original comparison. At most two read blocks are deliberately held, plus runtime overhead. All workers finish before final descriptor and path checks or closure. Keep both full scans. This neither extends the trusted lifetime of a digest nor proves child mapping identity.

### Smallest falsifier

1. Run the CPU tests. They exercise only the three source functions against temporary synthetic bytes, including simultaneous reads, failed reads on either side, altered content and same-content path replacement. The review reads seven public summary files and the registration source. No model, tokenizer, compiler or native binary is needed.

~~~sh
D=Research/ProjectRequestPath
python3 -I -B -S "$D/test_path.py" -v
python3 -I -B -S "$D/path.py"
~~~

2. Only after separate approval, register a new isolated **inspection-only** A/B comparison with unchanged serial source and the proposed source SHA-256 `f877b9043fcd112914bf5f52ca1da6b575d5a49bd1b86f7e268d966e7122bcfb`. Keep the original lease pins, trusted namespace and exclusive queue. Require exact full receipts and successful mutation refusals. Time open through final close. Retain the first pair and all failures. Require ≥500 ms mean saving in **each** order over AB BA BA AB, no identity or memory failure, no swap and no surviving worker. Overheads, extra stack and read buffers count.
3. Only a passed check warrants a separately registered **host** comparison. Keep the same binary, inputs, power, cap, safety, order reversal, zero reuse, active rows, IDs and scorer within each profile. Preserve ordinary serial fallback before any change and abort the attempt on a failed start or read. Charge selection, both attestations and cleanup. Keep verified return, availability of a correct completed answer, and first-ID clocks separate. A 32K G64 panel with no correct stops cannot demonstrate a reduction in time to a correct stop. No active registration or deployment switch is supplied.
