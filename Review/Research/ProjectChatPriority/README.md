# Can a decoder reduce a waiting chat's time to first text?

This is a source-only, opt-in G64 experiment for the previously seen synthetic 8K questions. The initial recommendation is to **hold the device run** unless testing the timing mechanism itself is worthwhile. The published quarter traces leave only 1.668 ms on average between the exact requested deadline and the end of the next partial command. That small diagnostic interval already falls below the proposed 2 ms minimum improvement. Actual late submissions, a different alignment or more costly encoding could change the result. No new timings, hardware qualification or p95 claims are made here.

## What the earlier measurements support

Run [prior.py](prior.py) to verify the sealed indexes and recompute these comparisons from the original host clocks. The [original quarter screen](../../docs/prefill/project-cycle2/evidence/y-screen-8192-01/verified.json) had two successful interruptions out of four paired attempts. These are the separate original quarter controls in milliseconds.

| Index | Signal ID | Scheduled offset | Submission lateness | End of next partial after scheduled deadline | Actual submit to drain | Detected ID |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 03 | 8 | 8 | 4.010 | 0.369 | 6.484 | 8 |
| 05 | 16 | 22 | 10.014 | 2.564 | 4.350 | 17 |
| 10 | 16 | 22 | 10.020 | 3.364 | 5.217 | 17 |
| 12 | 8 | 8 | 4.003 | 0.377 | 6.595 | 8 |

The fourth time column holds the old command timeline fixed, measuring from the scheduled deadline to the first host-observed completion after it. It cannot predict where a different sender or engine will land. The two callback-16 receipts missed the last hint by 7.378 and 6.601 ms. In the second comparison 44.142 ms of the 53.433 ms gain came from private work after pickup. Neither late receipt interrupted at the requested ordinal. See the [decomposition](../ProjectInterruptionBudget/README.md). The [service screen](../../docs/prefill/project-cycle2/evidence/s-screen-8192-01/verified.json) measured just 1.48 ms of conventional graph setup against 173.00 ms of evaluation on the loaded deadline arm. Its coalesced path increased average busy minus idle service time by 0.61 ms. These experiments remain separate.

### Could zero queue wait be sufficient?

The ratio of means below uses chat pickup through first visible text for busy and idle. It removes both queues and sender delay, leaving private service fixed. Each 8K generation observation uses the idle of the same arm in its four-process block. The [32K warm study](../../docs/prefill/project-cycle2/evidence/w-screen-32704-01/verified.json) has just two independent idle observations per arm. Each is used twice for its two same-arm generation jobs in that half. Deadline jobs are excluded. Each comparison uses four generation observations.

| Panel and arm | Busy service ms | Idle service ms | Ratio | Pairs above 1.10 | Mean room for queue with actual sender delay, ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8K full | 186.491 | 176.371 | 1.0574 | 1/4 | 1.754 |
| 8K quarters | 175.284 | 175.698 | 0.9976 | 0/4 | 10.976 |
| 32K depth two | 257.131 | 235.708 | 1.0909 | 1/4 | 2.044 |
| 32K depth one | 251.271 | 234.271 | 1.0726 | 2/4 | 6.421 |

The last column instead keeps actual due-to-submit delay and the standard idle submission-to-visible clock. It is 1.10 times mean idle latency minus mean busy service and mean sender delay. Every matched service mean was within 10% of idle. Individual observations already exceeded the limit before any queuing in three arms. Removing all queue delay while holding service fixed cannot make those individual cases pass. At 32K the depth-one generation queue alone averaged 58.774 ms. A faster drain could help, but private service variability and the prior wrong agent A answer remain separate blockers. This diagnostic neither predicts a p95 nor transfers to K32.

## The proposed 8K comparison

Both arms use the same detached sender, preloaded reader with empty state, native depth one when accepting and unchanged depth two on resumption. A one-shot strict Dispatch timer targets the absolute signal time plus 8 ms at ID 8 or 22 ms at ID 16. An already late producer proceeds immediately. Only the detached producer waits. Aborts wake it. Registration fixes the same timer in both arms. No new submission occurs before its deadline, no inference runs on behalf of the request before pickup, and no sender is run from a callback. The old timeout-based sender remains a historical observation only. This comparison cannot attribute improvements to the timer itself.

* **quarters** drains at layers 10, 20 and 30, checking the pending inbox before and after each partial. Layers 31 through 40, final projection and prediction feedback run together.
* **pipeline** commits a five-layer partial, encodes the next distinct, unsubmitted command on the host, drains the previous partial, checks for errors and consults the inbox before committing. The final normalization at layer 40 is a separate opportunity before the vocabulary head and feedback. Only one partial may be outstanding. The proposal changes both encoding overlap and cut placement. A result applies only to that combination.

At each partial the feedback ring must be empty. The gate checks a fresh distinct command with retained references before and after the previous wait. A stack guard owns that previous command through the wait, including encoder exceptions. Parameter slots, cache views, weights and scratch remain in the original synchronous decoder scope. Only the new command may be discarded unsubmitted. No input, cache or cursor is advanced by it. Completed partials can write a previously unpublished row. The original continuation restarts from the delivered ID and rewrites the whole row. Neither the head nor feedback runs twice. A failed drain cannot publish or resume. The gate never claims a request. The original inbox, live grants, post-drain poll, admission, cancellation and publication checks stay authoritative.

The native stderr marker is PROJECT_PRIORITY followed by one compact JSON object. It preserves the warm/veto accounting, adds timer armed, due and wake clocks and records every partial's through_layer, ready_ns, checked_ns, commit_ns and completed_ns. The terminal proposed encoding has prepared_ns and prepared_layer, zero for the final feedback command. A control post-wait stop reuses the just-completed partial's preparation record. These clocks bound host calls. Only a hardware trace could establish actual simultaneous GPU and CPU execution.

## Decision frozen before device work

The [study](study.py) uses the unchanged sender driver and prior independent checks. It registers 16 one-process launches with blocked idle and loaded ordering at 8, 16, 16, 8. Every launch uses one instrumented binary. The new decoder is selected only under the veto build and explicit OS_PROJECT_CHAT_PRIORITY=1, OS_PROJECT_WARM=1, OS_PROJECT_WARM_RING=one, OS_PROJECT_VETO=quarters or pipeline. Invalid settings fail closed. Baseline source and the shipping engine are untouched.

Keep original signal, deadline, producer submission, receipt, detection, drain, claim, first callback, first visible text and final output. The inherited console user_ms starts at the original signal. The decision uses due_to_visible_ns for scheduled latency and submit_ns for submission-to-visible latency. The raw event's submit_ns is the submission timestamp. Retain all producer lateness and the cost of every recomputed layer, submitted command, unused encoding and missed opportunity. A post-commit receipt may wait until the next callback. A late fallback remains charged. Any failed command or invalid receipt stops collection and keeps its attempt marker. There is no replacement launch.

A win requires receipt inside an already submitted host command interval in both arms, a pipeline interruption at the requested ordinal and strict savings from **both due and submission** to each of drain, pickup and first visible text. The pipeline must discard the next unsubmitted encoding. Three of four wins must cover both ordinals. Each of the six mean savings must reach 2 ms, a deliberately demanding threshold relative to the prior trace. All four candidate scheduled waits must be within 1.10 times matched idle. All eight requests must be served during the intended stage. Average time to last output may rise at most 5%, idle latency at most 2%. For idle and loaded separately, maximum sampled residency, lifetime resident size, lifetime footprint and peak MLX may each grow at most 2%. Keep sampled residency below 12 GiB, zero swapouts, zero missed polls, all 32 questions correct, 32 active-state matches, 560 delivered IDs, and 112 separate warmup IDs. A pass only supports further study.

## A separately registered phase study, design only

Before seeing new timings, fix a separate 8K exploration covering the entire 0 to 40 ms interval after each of callbacks 8 and 16. The interval spans the prior approximately 35 ms prediction and a margin for requests reaching the next prediction. Use the 20 equally spaced midpoints 1, 3, …, 39 ms at **each** ordinal. Keep every phase, including off-window, deferred and already-served outcomes. Do not choose offsets from new command boundaries or rescale them by arm. The phase clock is elapsed time since the callback. It cannot guarantee a uniform distribution over physical GPU execution.

For reproducibility take j from 0 through 19, set phase index to (7j + 3) modulo 20, and alternate ordinal order [8,16] for even j and [16,8] for odd j. For each ordinal, run one four-process block with an idle and loaded observation for each arm. Let b be its zero-based index among all 40 blocks. Run idle first when b is even, loaded first otherwise. Use quarters first at b modulo 4 equal to 0 or 1, pipeline first otherwise. Both load states within a block use the same arm order. This gives 160 processes, a new registration and a new sender delay parser. The present executable explicitly refuses arbitrary delays. Never substitute phase observations for the fixed screen.

Report all phases with equal weight and both ordinals separately. Retain the six mean savings and 2 ms threshold, finish, idle, memory, answer, digest and delivery gates above. Require strict positive mean savings at each ordinal on all six clocks. Count every no-interruption as a non-win. Require at least 30/40 wins using the same witnessed overlap rule and at least 15 at each ordinal, plus all candidate scheduled waits within 1.10 times matched idle. A missed or deferred stage blocks advancement. Include full overhead and the fraction of receipts outside the intended command. A failure stops the study. Any alternate analysis is exploratory. This is a design for testing sensitivity to phase and requires separate review. A formal 100-pair tail remains independent.

## Reproduce

Use the research checkout and a separate BASE at a61274113d180e1e5567b6edd9ad4be4ddcefcc8. The first two commands need only Python, sibling scripts and the published synthetic evidence. Optional source checks use a disposable directory, the model-free C++ fake backend, MLX-free Swift type checking and a Swift grant test. The tests exercise all early and late poll sites, alias and resource errors, encoder failure, invalid ring state, failed device completion, recomputation and abort. A separate real LiveInbox fixture checks revocation, child cancellation and outer abort after a queued request. It does not simulate real GPU ordering. The C++ denial and cancellation records model a rejected after-drain callback, separately from the inbox fixture.

~~~bash
R=Research/ProjectChatPriority
BASE="$PWD/../project-before-commit"
python3 -I -B -S "$R/prior.py"
python3 -I -B -S "$R/test_study.py"
python3 -I -B -S "$R/test_stage.py" --base "$BASE" --native --swift
~~~

Only a separately authorized device trial uses the following recipe. Supply new private OUT and D directories, the pinned Release tree, queue, original tokenizer, synthetic fixtures and offline environment from the [existing study](../ProjectPathCheck/SCHEDULING.md). Stage inventory must be 34b7f9e387106593eb268731f9281afdff619109faa7c117e410f055da055586. Save the registration and seal pins outside the capture. Retain any failed attempt locally. Never publish checkpoint files, private logs or the build.

~~~bash
set -eu
python3 -I -B -S "$R/stage.py" --base "$BASE" --out "$OUT"
bash "$LOCK" bash "$OUT/scripts/project/build.sh" "$XCODE" priority veto
python3 -I -B -S "$R/stage.py" --base "$BASE" --out "$OUT" --check
priority_probe() {
    bash "$LOCK" "$PYTHON" -I -B "$R/study.py" "$@" --tokenizer "$TOKENIZER" \
        --native "$OUT" --model "$OSCILLA_MODEL_DIR" --fixtures "$F" \
        --binary "$OUT/.build/project/priority/project-probe"
}
priority_probe init "$D" --n 8192 --profile screen > "$D.begin"
pin=$(tail -1 "$D.begin")
for ((i=0;i<16;i++)); do
    priority_probe run "$D" --pin "$pin" --index "$i" || exit 1
done
"$PYTHON" -I -B "$R/study.py" seal "$D" "$D.sealed" --tokenizer "$TOKENIZER" --pin "$pin" > "$D.stamp"
"$PYTHON" -I -B "$R/study.py" replay "$D.sealed" --tokenizer "$TOKENIZER" --stamp "$(tail -1 "$D.stamp")"
~~~
