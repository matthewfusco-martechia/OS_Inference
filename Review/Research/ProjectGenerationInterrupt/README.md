# Stop encoding a prediction for a waiting private ticket

Opt-in 32,704-token G64 sender screen only. The ordinary reader remains unchanged. No new device result or release claim.

## Why here

All 100 warm loaded observations at depth one detected callback-8 or callback-16 arrivals at delivery 9 or 17. Signal to receipt took 7–21 µs. Mean receipt to detection was 44.47 ms, followed by 5.51 ms to drain. Reducing only drain time cannot close the gap. Queue p95 was 53.63 ms. The approximately 235 ms after pickup is separate private work.

In the earlier [32K precommit screen](../../docs/prefill/project-cycle2/evidence/v-screen-32704-01/verified.json) the eight matching encodes began about 2–3 µs after signal and ended 139–181 µs after it. The final recheck already reduced mean queue to 4.24 ms on four trials but missed strict absolute peak checks, including idle controls. The new screen targets the missed whole prediction. The incremental time available over successful final recheck alone is small. The distinct change avoids building 32 more layers, the vocabulary head and feedback command on an early hit. Prior clocks cannot establish a layer-8 duration.

[DecodeYield](../ProjectDecodeYield/README.md) uses partial submissions and recomputation for delayed senders. [ChatHandoff](../ProjectChatHandoff/README.md) changes binding lifetime after detection. Neither is included here. Keep all earlier misses.

## Execution and safety

The isolated C++ mock passed on the M5 Pro with strict compiler warnings and assertions enabled. Its fake producer exercises the original guarded decoder with early, final, late and absent notifications. This is a CPU control. It cannot measure GPU timing or establish that the live allocator can admit an interrupted request.

The paired [launcher generator](pair.py) checks the original lock wrapper and changes only its accepted study and script. It prints the script to standard output. Its checked SHA-256 is `6a596096c1e5014c428fcea459a659f65bfffc7b33db7aaa4513317c51bfec0d`. Each adjacent pair uses the same exclusive lock, repeats the power and memory checks and calls the same registered single-index command. The stage and study hashes bind both arms.

[stage.py](stage.py) creates a disposable copy of the corrected sender at 56630cc93be24618996fee4819be20b2f85f1706. The original inventory is 217e258329104c4e404da04743b370c4190747b4b9348eb97ccdfdc47eb398a1. The generated inventory is 897c7273006a5a5c6f55db9f599d7b0b3c2e16d9bb8db608e97608c86eb7ac8f. The reader, inbox, detached producer, cache planner, Metal shader functions, dynamic loop and terminal sender-failure handling stay unchanged. Unsupported configurations are rejected in the isolated build. Keep the ordinary reader outside this experiment. Never retry a touched request.

* The same binary accepts OS_PROJECT_GENERATION_INTERRUPT=old for ordinary after-delivery polling and cut for a new hint after encoding residual eight plus final precommit on misses. Only the initial depth-one segment of an accepting agent can take either check. The first seed skips the early hint. Direct, private, depth-two and resumed generation never take it. Native guards bind 40 layers, 4× YaRN, G64, 30,660 shared rows, 30,720 physical public rows, 2,560 private rows, a 64-ID ceiling and both sets of 240 buffers. The active check requires an Apple M5 Pro. There is no ordinal-specific hint or timed wait in the decoder.
* The host encodes buffer references and offsets. Both instrumented arms construct per-step parameters on the stack. Only the passing path copies the draft into shared storage immediately before installing and committing the command. The cut uses the actual inbox under its mutex, with an empty ring and Metal command still in the not-enqueued state. On a hit, end encoding, verify both conditions again and return through the autorelease pool. No dispatch executes, no model/scratch/parameter buffer changes and no token, slot, submission count or committed position advances on that attempt. Detection, attempt telemetry and subsequent lifetime cleanup still occur.
* The unchanged dynamic loop issues no further step before finish. The terminal poll, cancellation, grant validity, ownership, separate admission and post-service checks remain in the original reader. A failed host drain hook forbids resume. A successful continuation consumes the last delivered seed at exactly the next private offset on the original depth-two ring. Terminal child cancellation remains the corrected host's responsibility. The timing panel requires successful natural answers and cannot qualify cancellation. Require a separate matched negative contract before any broader experiment.
* A receipt after the first hint can still hit final precommit. A receipt after that decision can wait for the complete command. Neither qualifies as an early win. Nothing preempts committed work. The 2,560 MiB KV ceiling and 112.5 MiB foreground reserve remain intact. The probe adds no KV copy or explicit GPU allocation. Extra command metadata, wrappers, ARC and process pressure still count.

## Replay and gates

[study.py](study.py) retains the sender, sampler, post-result ACK, command cursor, exact ID and active-state checks. The private PROJECT_GENERATION_INTERRUPT marker adds layers, published and, only when checked, layer8_ns to each attempt. On an early hit encoded_ns marks the final encoded dispatch immediately before the hint. discarded_ns records return from the abandoned attempt. The new verifier checks the cut window, parameter publications and temporal order, then passes a stripped copy to the pinned [veto checker](../ProjectPathCheck/veto.py). No event is retimed. These host events cannot independently inspect Metal memory.

Four blocks signal at 8, 16, 16, 8. Both orders and matched idle jobs are retained for 16 processes. A win requires receipt during encoding, witnessed layer-8 abandonment at that ordinal, later detection in the old arm and improvement in queue, submit-to-visible and signal-to-visible. Require at least three wins covering both ordinals and both orders, at least 20 ms mean scheduled saving across all four and **all four candidate queues at or below 20 ms**. All loaded jobs must interrupt in generation and resume. Time through last delivery and through B return may rise by at most 10% per pair. No sampled residency, lifetime RSS, lifetime footprint or MLX peak may rise on either direct or loaded jobs. Preserve the sampled limit below 12 GiB, zero missed polls, zero swap-outs, exact independent outputs and active state and correct visible chat. Retain A's known G64 error. A complete panel has 504 delivered IDs, 32 active histories and 112 separate preload IDs.

The comparison measures the combined early and final hints against ordinary delivery polling. It cannot isolate incremental gains over final precommit alone. A positive screen could justify a new paired tail study. It cannot establish p95 or qualify a different arrival or cache profile.

## Reproduce

Run from project-cycle2. The Python tests use invented transactions and in-memory source composition. The source test skips if the sibling is absent. The dry stage requires that source.

~~~bash
R=Research/ProjectGenerationInterrupt
BASE=../project-sender-fault
python3 -I -B -S "$R/test_study.py" -v
python3 -I -B -S "$R/stage.py" --base "$BASE"
~~~

For the coordinator only, set S, TRIAL and OUT to new absolute private paths. Use the [sender prerequisites](../ProjectPathCheck/VETO.md) for LOCK, XCODE, PY, T, M and F. The C++ test exercises the staged guard and dynamic loop with a fake queue. It covers both polling boundaries, late receipts, failed host revalidation, next-row ownership and progress. It cannot exercise ARC, Metal statuses or real cancellation races.

~~~bash
python3 -I -B -S "$R/stage.py" --base "$BASE" --out "$S"
export OS_CORE_QUEUE=1 OS_LOCAL_M5_QUEUE=1 OS_REQUIRE_POWER=1
bash "$LOCK" clang++ -std=c++17 -Wall -Wextra -Werror -DOS_PROJECT_DYNAMIC -DOS_PROJECT_WARM \
    -DOS_PROJECT_VETO -I"$S/Research/ProjectSession" -I"$S/Sources/OscillaEngine" \
    "$R/guard_test.cpp" -o "$S/guard-test"
bash "$LOCK" "$S/guard-test"
bash "$LOCK" bash "$S/scripts/project/build.sh" "$XCODE" interrupt veto
python3 -I -B -S "$R/stage.py" --base "$BASE" --out "$S" --check
P="$S/.build/project/interrupt/project-probe"
bash "$LOCK" "$PY" -I -B "$R/study.py" init "$TRIAL" --n 32704 --profile screen \
    --native "$S" --tokenizer "$T" --model "$M" --fixtures "$F" --binary "$P"
~~~

Retain PIN independently. Under the same approved queue and resource guards, issue one index i at a time in order 0 through 15. Stop on failure and retain every attempt and partial record. Never retry or seal an interrupted launch as complete. Partial replay requires a complete record. After completion retain the seal digest as STAMP. Replay uses the closed bundle and approved tokenizer.

~~~bash
bash "$LOCK" "$PY" -I -B "$R/study.py" run "$TRIAL" --index "$i" --pin "$PIN" \
    --native "$S" --tokenizer "$T" --model "$M" --fixtures "$F" --binary "$P"
"$PY" -I -B "$R/study.py" partial "$TRIAL" --pin "$PIN" --tokenizer "$T"
"$PY" -I -B "$R/study.py" seal "$TRIAL" "$OUT" --pin "$PIN" --tokenizer "$T"
"$PY" -I -B "$R/study.py" replay "$OUT" --stamp "$STAMP" --tokenizer "$T"
~~~
