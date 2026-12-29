# Does retaining the final 64 prompt keys change the early decision?

This opt-in, fresh-process diagnostic uses the three [order-01](../ProjectListOrder/README.md) questions about one seen document. The sham answer already emitted Elm in Birch's slot beginning at prediction index 42. A space at the later stop cannot correct it. The intervention here is independent of words, requested records, expected digits and previous scores. It preserves the final 64 **prompt keys** for every decoder attention call. There is no supplied history, retry, stop suppression or change to the prompt.

## Coverage and interpretation

With 32,704 IDs, the balanced prompt is fifteen chunks of 2,044, a chunk of 2,043, and one separate logits row. The disjoint BF16 copy covers [32640,32703) from that final long chunk and [32703,32704) from the logits call. The window contains the question, including changed name indices 32670, 32676 and 32683. All eight source records precede it. The keys are the same post-RoPE vectors passed to K32 packing. Ordinary prefill attention, every cache write, all values and the initial prediction stay on the original path.

Native step 0 consumes prediction 0 at position 32704 to produce prediction 1. Step 62 appends position 32766. Every generated key still uses K32. A fresh overlay is required per process. The public cache ABI and private checkpoint remain unchanged in their source trees. The isolated executable has an extended internal ABI and cannot share a live or saved cache.

| Mode | Capture | Native attention |
|---|---|---|
| reference | No | Original grouped K32 pipeline |
| shadow | Yes | Instrumented pipeline, ordinary K32 keys for all scores |
| bf16 | Yes | Same instrumented pipeline, BF16 inside the fixed prompt interval |

For each layer, native step, KV head and covered position, one Metal lane records a mode tag and one BF16 word. The selected lane rotates across steps. In bf16 mode that word comes from the float key used in the dot product. On synchronous return Swift checks all 1,290,240 entries against the captured keys. It hashes the normalized samples and confirms the full sidecar hash is unchanged. The two allocations are 5,242,880 and 5,160,960 bytes, separate from the 1,643,642,880-byte affine cache. Temporary copies and audit overhead also count towards actual process memory. Coverage does not establish every channel's physical execution. No performance comparison is valid.

## Offline checks and private build

From this research checkout, S is the private source stage of the original selective K32 study. B must be a new directory below .build. With no --out the stager hashes its proposed files in memory. With no --parent the test suite skips the source regeneration check.

~~~sh
R=Research/ProjectEarlyRetrieval
S=../project-quality2/.build/project/select-k32
python3 -I -B -S "$R/test_review.py" --parent "$S" -v
python3 -I -B -S "$R/stage.py" --parent "$S"
~~~

The source chain starts with 82da699b… from ProjectSelective, reproduces c29426cc… from ProjectListOrder and incorporates the pinned ProjectActiveKV hash helper. The proposed stage must hash to `f0dc7a74a5337d84e3f7e0d35dec5c1df710975c4b6dd23ce7bb8bbcdd1f1524`. Only the queue owner stages and builds, using the same 20 Release objects as order-01, the same local Xcode dependency tree and no dependency resolution.

~~~sh
python3 -I -B -S "$R/stage.py" --parent "$S" --out "$B"
bash "$B/build.sh" "$XCODE"
python3 -I -B -S "$R/stage.py" --parent "$S" --out "$B" --check
~~~

## Collector contract

The external coordinator owns preregistration, executable and linked-object digests, all ten checkpoint inputs, the AC and resource guards, process clocks, stop decisions and sealed replay. Only the original compact station input bytes without LF are authorized. The probe command remains `oscilla probe FILE --kv-bits 4 --max-tokens 64` with the original offline and queue environment plus mandatory `OS_EARLY_KEYS`. No app or default behavior changes.

Test sham first, then original and exchange, at most three fresh launches per question. Preserve all 64 output IDs and the usual redacted result, including `native_active_rows`, `active_kv` and `early_keys`. Raw prompt text, decoded text, keys and sample buffers stay out of the export. The coordinator should use the following functions from `runpy.run_path("Research/ProjectEarlyRetrieval/review.py")`.

1. Call `authorize(case, raw)` on the exact input bytes. Apply `verify(row, case, mode)` per result in addition to the standard route, process and text checks.
2. Before the third launch require `compare(case, reference, shadow)`. The two controls must reproduce all 64 archived K32 predictions and agree across 240 prompt planes and 240 final planes. The original order archive contains prediction IDs alone. Active-state agreement is measured between these fresh controls.
3. Call `compare(case, reference, shadow, candidate)`. Require identical candidate prompt state, first ID, complete sidecar hash and sampled-word hash. Record all differing prediction indices and final-plane indices. Downstream state can change with attention. The prefix flags compare generated IDs strictly before the indicated zero-based prediction. An earlier difference is a changed trajectory and precludes isolating a same-history decision at 42.
4. Use the frozen order scorer and privacy checks through the coordinator. Stop on any control, state, resource or privacy failure, any lost field, raw position, strict response, format, visibility or ordinary stop. Stop if Birch is still wrong at slot seven on sham. Retain all failed results. Correcting Birch alone earns no eighth-field or strict credit. Preserving the exact exchange is necessary. No outcome unlocks independent confirmation or deployment.

The standalone checker needs Python 3.10+, ProjectActiveKV/logical.py and only the sealed order-01 index, plan, report and K32 results 01, 02 and 05. It cannot rederive a raw digest after buffer disposal or replace the coordinator's independent process replay.
