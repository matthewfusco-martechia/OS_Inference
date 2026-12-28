# Shared-prefix decode attention on the M5 Pro

This synthetic experiment isolates one attention layer for independent
sessions whose queries are ready together. Both arms use the same affine4
prefix allocation, disjoint private buffers, query inputs, intermediate
layout and two dispatches per command. It measures the additional effect
of sharing loads and unpacking. It has no model, scheduler or application
dependency.

## What is compared

The reference for correctness runs the stock packed GQA5 first pass and
BF16 merge for one query at a time. The host builds a separate contiguous
cache by copying the authorized prefix and that session's active private
rows for each KV head. This operation is outside the timed comparison.

The timed separate arm adapts the project-session GQA5 shader to batched
indexing. Every SIMD group still reads and unpacks its own prefix. The
candidate cooperates within a threadgroup of two, four or eight SIMD
groups. Each group expands one row into FP32 scratch. All groups consume
the tile in the original order. Each group then continues with its own
private rows. The grouped path has two threadgroup barriers per tile.

The cache has eight KV heads, five query heads per KV head and 128
channels per head. Two 64-channel affine groups per head store scales
and offsets in BF16. The query is BF16. Both timed arms use the same
FP32 online softmax source as the original contiguous first pass. With
partition count B, partition b visits b, b+B, b+2B and so on. The suffix
resumes at the first member of this sequence at or above the prefix
length. The native block selector is evaluated for the actual GPU class.
The BF16 second pass, partitioning, MSL 3.1 and relaxed math mode are
pinned to the existing backend.

## Fixture and guards

Use one, two, four and eight queries with both 8,192 and 32,704 prompt
IDs. Their public portions span 6,144 and 30,660 tokens. For each size
and count run three cases.

- Equal histories have just appended one generated ID.
- Staggered histories append the first N counts from 9, 63, 2, 35, 1,
  44, 17 and 55. Each query is ready to decode its following ID.
- Unrelated histories use separate seeds and private full caches with
  no shared rows. They use the same staggered lengths.

Singletons and unrelated queries must dispatch the separate kernel.
The host rejects invalid owners, scope, visible prefix, row pitch,
capacity, private length and group size before dispatch. These guards use
synthetic grants. They do not implement a project authorization service.
Unused scale and bias rows contain NaNs. Every output buffer is poisoned
before each timed or warmup command.

For each case, independently recompute the last session's oracle after
changing only its private V bias. Require the final result to change and
both timed implementations to match every oracle row, including unchanged
siblings. Restore the original oracle, require its digest to match, and
warm both arms again. The host then checks every BF16 partial, FP32 sum,
FP32 maximum and BF16 result after each command. A mismatch or nonfinite
reference aborts the attempt. Replay validates the captured hashes and
counts. It cannot independently recompute Metal reductions on the CPU.

## Commands

Use the research checkout containing the pinned project-session sources.
For the isolated profiler worktree, append `--engine PATH` to the test
and stage commands, pointing at that checkout. Set `S=scripts/project`
and `GD` to a fresh private directory. No model or Swift package is needed.

```sh
python3 -I -B -S "$S/grouped_decode_test.py"
python3 -I -B -S "$S/grouped_decode_stage.py" "$GD"
bash "$GD/build.sh"
PIN=$(python3 -I -B -S "$S/grouped_decode_run.py" init "$GD")
```

The source manifest digest is
`1641cd920850d8b07093ff538cb4111fb78d6191821c6a01b85ae6556353d70d`.
Keep the plan digest outside the private folder. The stager reads only
the registered headers, host and template. It writes a separate program
and never rebuilds an engine binary.

Execute once on an idle, AC-powered 48 GiB M5 Pro under the existing
exclusive queue. The caller sets both `OS_CORE_QUEUE=1` and
`OS_LOCAL_M5_QUEUE=1` under its lock. The runner checks power, host,
clock continuity and zero additional swap-outs. The timeout is 300
seconds. Save the report outside `GD/records`. Preserve failures and
start a new registration if a rerun is required.

```sh
python3 -I -B -S "$S/grouped_decode_run.py" run "$GD" --pin "$PIN"
python3 -I -B -S "$S/grouped_decode_run.py" replay "$GD" --pin "$PIN" --evidence "$EVIDENCE"
```

Use `evidence_sha256` from the first report for `EVIDENCE`. CPU replay
needs only the scripts, registration digest and `GD/records`.

## Cost and interpretation

Each layer reads 1,152 logical packed bytes per KV token. For prefix P,
private lengths Tᵢ and N sessions, separate reads account for
1,152 × (NP + ΣTᵢ) bytes. Cooperative reads account for
1,152 × (P + ΣTᵢ). The latter expression also describes active cache
payload in both arms. Storage estimates include 512-row pitch padding
separately. Empty control buffers and oracle copies are excluded.

Expanded scratch traffic accounts for 8,192 × P × (N+1) bytes from one
write and N reads of the FP32 K and V vectors. The eight-session long
case therefore saves 247,242,240 logical packed bytes and adds
2,260,500,480 logical threadgroup bytes per layer. Report both effects.
Neither predicts physical traffic. The operation count includes one
multiply and one add for each of the 128 score and value channels across
40 heads and all active rows. It excludes dequantization, online softmax,
rescaling and final reduction.

A is separate and B is the candidate or explicit fallback. The timed
order is AB BA BA AB BA AB AB BA per shape. The 24 cases contain 384
timed commands, 138 one-session oracle calls, 160 host denial checks and
480 complete output checks. Candidate counters include the two untimed
calls per case. The primary metric is completed GPU command duration.
Host timing includes encoding, submission and wait. Input generation,
output poisoning, oracle construction and verification are outside both.

Advance a length and session count to a real decode experiment only if
both shared-history cases save at least 3% in median command time and win
at least six of eight pairs. Fallback timings get no speed credit. Even a
positive result measures neither whole-engine throughput nor user wait
under concurrent arrivals. There are no production changes.
