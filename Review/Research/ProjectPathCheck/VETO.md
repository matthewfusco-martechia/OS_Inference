# Can a private question interrupt an encoded prediction before submission?

OS_Inference revision a61274113d180e1e5567b6edd9ad4be4ddcefcc8 adds an opt-in test of the native decoder. The ordinary live checks still run after each emitted ID. A separate producer receives a signal at ID 8 or 16. A late wakeup can miss the immediate check and leave the user waiting through another prediction.

The old and recheck arms use the same executable, ordinary serial lane, private preload, fresh grants and one outstanding step while accepting requests. In the recheck arm the initial depth-one segment consults the same inbox once more after Metal finishes encoding the next prediction. The command must still be unqueued and all ring slots empty. A pending hint releases that uncommitted buffer. The seed, KV contents, next position and submission counters stay unchanged. A late arrival after the check pays for the committed command. The decoder never waits for a sender.

The hint grants no access. The original post-drain path handles authorization, cancellation, separate admission and claim. A resumed segment starts at the same logical position, resets local step numbering and restores ordinary depth two. It cannot perform a second interruption. The 2560 MiB KV limit, foreground reserve and 64-ID natural-stop limit remain in force. A command already in the queue must finish even on an early stop.

## Recorded evidence

The [sender study](sender_study.py) keeps the original stdout, final acknowledgement, process sampler and single launch lock. A single PROJECT_VETO line on stderr contains the complete warm receipt, arm and per-agent command logs. Each step reports the ordinal of the input prediction, segment-local step, continuation flag, whether the new check ran, host timestamps before encoding and just after encoding, then exactly one completion timestamp for a committed or discarded encoding. The commit timestamp records return from submission, before waiting for the GPU. These host clocks cannot measure pure GPU time. With a 256-prediction limit there are at most 255 commits plus one discarded encoding. A normal terminal prediction at depth two can leave one extra committed command.

The verifier derives the allowed cursor, order and delivery windows from the original agent events and depth counters. It checks every attempted, committed and discarded command. It also preserves the [full warm verification](warm.py), including the previously recorded independent 03–05 natural responses and all active state digests. The known incorrect 32704 agent A answer still counts as a task failure.

Record queue time from actual sender submission to the private claim. Separate inbox receipt to detection, detection to completed drain, drain to claim and claim to first visible output. The scheduled wait also includes the producer wakeup. A terminal path with no positive pending check has no detection-to-drain interval. It stays in the overall wait. Retain all late or deferred events.

## Preregistered screen

Run 8192 first and 32704 separately. For each size use four blocks with signals 8, 16, 16 and 8. Each block includes both arms alone and both loaded. Direct requests come first in blocks 1 and 3. The old arm goes first in blocks 1 and 2. Stop at 16 processes per size.

* A win requires the inbox receipt to fall between attempt and completion of encoding at the signalled ordinal. The command must be discarded there and the old control must detect its request at a later ordinal. The recheck arm must improve queue time, scheduled wait and actual submission-to-visible time.
* Require at least three of four wins covering both signal positions and at least 20 ms mean saving in scheduled wait across all four pairs. Mean last delivery time must stay within 110% of the old arm. All loaded requests must actually interrupt and resume A during generation.
* Require exact references and active states, correct visible chats, zero missed polls and swap-outs, and sampled residency below 12 GiB. Compare peak sampled residency, measured MLX peak, lifetime resident peak and lifetime physical footprint separately for direct and loaded requests. No maximum may increase. Keep the actual idle timings for both arms.

Advancement is a reason to run a separate full trial. Four pairs cannot establish the 1.10× loaded-to-idle p95 target. This screen samples token-triggered arrivals. A submission that misses the precommit window can still wait for an entire prediction.

## Reproduce

Run these checks from the coordinator checkout. They use the actual C++ control flow with a fake queue, the Swift inbox and private bridge, invented timings and the pinned natural controls. They do not exercise Metal or an actual model.

~~~bash
S="$(cd ../project-before-commit && pwd)"
(cd "$S" && bash tests/project/check_veto.sh && bash tests/project/check_warm.sh)
python3 -I -B -S Research/ProjectPathCheck/test_veto.py
~~~

For supervised device runs use the [combined setup](../ProjectCombinedCheck/README.md) for the absolute lock launcher LOCK, approved dependencies XCODE, prepared fixtures F, registered model M, tokenizer T and Python PY. Use new directories D and OUT per size. The launcher provides actual exclusion. The collector sets OS_PROJECT_WARM=1, OS_PROJECT_WARM_RING=one, OS_PROJECT_VETO=old or recheck, and OS_PROJECT_COMBINED_ACK=1. Use the same binary across all measurements.

~~~bash
export OS_CORE_QUEUE=1 OS_LOCAL_M5_QUEUE=1 OS_REQUIRE_POWER=1
(cd "$S" && bash "$LOCK" bash scripts/project/build.sh "$XCODE" veto veto)
P="$S/.build/project/veto/project-probe"
R=Research/ProjectPathCheck/veto.py
N=8192
bash "$LOCK" "$PY" -I -B "$R" init "$D" --n "$N" --profile screen --native "$S" \
    --tokenizer "$T" --model "$M" --binary "$P" --fixtures "$F"
~~~

Retain the printed PIN separately. Run all eight pairs in one slot. The launcher checks power and available resources before every process and stops admitting more launches at 1,020 seconds. Keep any interrupted attempt for review. Do not replace observations or advance on a partial run.

~~~bash
export PYTHON="$PY" TOKENIZER="$T" OSCILLA_MODEL_DIR="$M"
export OS_CORE_QUEUE=1 OS_LOCAL_M5_QUEUE=1 OS_REQUIRE_POWER=1
bash "$LOCK" bash scripts/project/matched_pair.sh veto "$D" "$PIN" 0 --native "$S" \
    --tokenizer "$T" --model "$M" --binary "$P" --fixtures "$F"
"$PY" -I -B "$R" partial "$D" --pin "$PIN" --tokenizer "$T"
~~~

Seal complete records only and retain the printed STAMP outside OUT. Repeat registration and collection with fresh locations and N=32704.

~~~bash
"$PY" -I -B "$R" seal "$D" "$OUT" --pin "$PIN" --tokenizer "$T"
"$PY" -I -B "$R" replay "$OUT" --stamp "$STAMP" --tokenizer "$T"
~~~
