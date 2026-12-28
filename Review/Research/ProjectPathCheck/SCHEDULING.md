# Private chat during two project reads

Use one isolated model process at a time. The [independent sender](../ProjectLiveCheck/ASYNC.md) wakes on a deadline or a delivered token and submits from a separate thread. Every loaded trial has two distinct agents and a foreground request. The agents may share only an authorized public prefix. The measured request uses a private slot. A 32K first agent that matches a wrong reference still counts as a failed task.

## Two independent questions

1. **What happens when agent A finishes just as the user asks a question?** Compare the old policy with a bounded inbox spanning the transition to B in [handoff.py](handoff.py). Use OS_Inference revision 85663e375ed40262fd79482451d820dab896cb95. The `edge` profile runs four late triggers and two ordinary requests per arm, alternating order. ID 64 cannot arrive before A stops. That sender wakes after A returns. It cannot prove how an earlier cancellation behaves. Require at least one old deferral past B, at least one demonstrable transfer before B opens, service by B for every late candidate, no candidate deferral, each late wait below 500 ms, a shorter mean wait and at most 10% longer mean completion. All four ordinary arrivals must keep their intended stage. A handoff timestamp alone proves admission only.
2. **How much does waiting for the next safe interrupt cost?** Use OS_Inference revision a311ca24dce1a32eb735c7ffcaabb09661963a8d. The [warm experiment](warm.py) runs the same private preload on both sides, synchronizes and clears state, proves no retained history at admission and times a new chat separately. The `screen` profile includes two direct, two prompt and four generation requests per queue depth. Compare one and two outstanding background predictions at each length. Require all ordinary arrivals in stage before further measurements. Select depth one for generation only with at least three of four wins on **both** queue and scheduled wait, at least 10 ms mean scheduled savings and no more than 10% increase in mean last completion. Otherwise retain depth two. Prompt trials always use depth two.

The [single-use retry](transition.py) repeats the edge schedule and thresholds on OS_Inference revision 3e51caaa6cb02ba5a5416d4cb3b7f8c5c8bd5396. Keep KIND set to handoff and select transition.py for R. The additional verifier requires a transfer exactly when a request arrives after the last empty A poll and before B opens. It rejects a claimed retry and a gap receipt disguised as direct delivery. Only a new request refused after B's final opportunity can use the single direct fallback. The earlier comparison is retained separately. A successful trace cannot prove a particular cancellation sequence ran.

Run the screens independently at 8,192 and 32,704 IDs. They measure different changes on branches of the same cleanup fix. Neither screen establishes the combined behavior. Keep cold launches separate. Queuing delay begins at real submission. Scheduled delay also charges any late wakeup of the independent sender.

## Tail criterion

After a qualifying warm screen, run `prompt` and either `generation` (depth one) or `original-generation` (depth two) at that length. Use all 100 alternating idle and loaded pairs per profile from [windows.py](../ProjectLiveCheck/windows.py). Prompt deadlines vary from 50 to 1,436 ms. Generation triggers use ordinals 8 and 16. Require delivery by A in the requested stage, all reference streams and active state, correct foreground answers, zero missed samples, zero swap-outs and a sampled peak under 12 GiB. Both scheduled and submitted waits must meet a loaded p95 at most 1.10 times the corresponding idle p95. Include the order splits, ten delete-block checks, slowest background completion, throughput and task errors. Use the nearest-rank 95th value in each full set of 100. These are repeated timings on one project, with no claim about a wider population.

The device sampler records memory after the final audit while the model is still held. It rejects gaps over 1.5 seconds and requires a sample during each loaded service. A short direct turn may fit between samples. The warm host also checks process lifetime watermarks around measurement. They include startup. The reset MLX peak covers measured service. Do not add these figures or treat sampled peaks as exact.

## Extra opportunities during the first prompt chunk

The [finer schedule](boundaries.py) uses OS_Inference 55a4da56814f2b356a10a2c25515bc1273cd73fe. Select KIND and STUDY boundaries. Preserve depth two and the same private preload. In each agent's first unresolved chunk, add an opportunity immediately after the first layer's keys and values, then after the gate projection of each full block. Stop polling on a successful receipt. Retain the original layer checks through completion without changing the prompt width. A gate can have a large temporary allocation, so check memory and both agents' completion times.

The screen uses eight reversed-order pairs on deadlines 50, 848, 442, 1,240, 246, 1,030, 638 and 1,436 ms. Compare every arrival. Require at least two true pickups at new boundaries, five of eight earlier visible replies, a mean gain of at least 5 ms, lower mean queueing time and no greater than a 3% increase in either agent's first-token wait or the mean last output. The foreground must return before A's first delivery and pass the original grant, prediction, memory and cache checks. A screen is descriptive. A qualifying path may then run a separate 100-pair prompt profile under the same rules as the warmed reader. The first-chunk result does not cover every position in a long document.

## Reproduction

Use the [combined setup](../ProjectCombinedCheck/README.md) and an isolated checkout S of the chosen revision. Set KIND to handoff or warm, PROFILE as above, and N to the chosen token count. Use new locations D and OUT for every registration. Run the build in S and the study in the coordination checkout.

~~~bash
(cd "$S" && bash "$LOCK" bash scripts/project/build.sh "$XCODE" "$KIND" "$KIND")
P="$S/.build/project/$KIND/project-probe"
R="Research/ProjectPathCheck/$KIND.py"
bash "$LOCK" "$PY" -I -B "$R" init "$D" --n "$N" --profile "$PROFILE" --native "$S" \
    --tokenizer "$T" --model "$M" --binary "$P" --fixtures "$F"
# Save the printed PIN outside D.
count=$("$PY" -I -B -S -c 'import json,sys;print(len(json.load(open(sys.argv[1]))["commands"]))' "$D/plan.json")
for ((i=0;i<count;i++)); do
    bash "$LOCK" "$PY" -I -B "$R" run "$D" --index "$i" --pin "$PIN" --native "$S" \
        --tokenizer "$T" --model "$M" --binary "$P" --fixtures "$F" || break
done
"$PY" -I -B "$R" seal "$D" "$OUT" --pin "$PIN" --tokenizer "$T"
# Save the printed STAMP separately.
"$PY" -I -B "$R" replay "$OUT" --stamp "$STAMP" --tokenizer "$T"
~~~

For an even-length warm or transfer study, the optional [pair launcher](../../scripts/project/sender_pair.sh) keeps adjacent registrations together in the exclusive lane. It checks the parent lock, AC, charge, GPU activity, storage and memory again before each process. Set PYTHON, TOKENIZER and OSCILLA_MODEL_DIR in the environment and replace the single-run loop with the following. Use STUDY=warm or STUDY=transition as applicable. For a B-only timed screen set STUDY=prefix. Single-process audits use the original loop.

~~~bash
for ((i=0;i<count;i+=2)); do
    bash "$LOCK" bash scripts/project/sender_pair.sh "$STUDY" "$D" "$PIN" "$i" "$S" "$P" "$F" || break
done
~~~

For a long screen, the [pair step](../../scripts/project/pair_step.py) can invoke this same pair under the lock. Export LOCK alongside the other variables. Run the following command once per even index in the loop, outside the lock.

~~~bash
"$PY" -I -B -S scripts/project/pair_step.py "$STUDY" "$D" "$PIN" "$i" "$S" "$P" "$F" || break
~~~

Only a resource refusal before a launch (status 69) can switch to single-job acquisitions. When resuming an interrupted pair, use the same even index. A complete first record is kept. The second process replays every prior record before it can start. A missing receipt, file that marks an unfinished process, or unexpected entry stops the step. A long gap between measurements stays in the record. Treat it as a limitation of temporal matching.

Retain failed attempts. The device launcher publishes a result only after the second source and binary check and complete replay of that prefix. A started or pending trial without a published result cannot be silently rerun. No shell variables, paths, model weights or private cache bytes enter the sealed records.
