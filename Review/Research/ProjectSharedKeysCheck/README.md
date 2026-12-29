# Shared 32K keys at group size 32

The [agent join](../ProjectAgentQuality/README.md) found the same synthetic 32,704-ID question failing under G64 and succeeding on fresh K32/V64. This study asks whether the profile can preserve the correct responses when serving two agents and an independent short chat on one reader. It uses the exact earlier 14 [combined smoke commands](../../docs/prefill/project-cycle2/evidence/c-smoke-32704-01/data/plan.json), with run labels 32704-sharedk32-000 through -013. Only previously tested synthetic prompts are permitted.

## Preregistered checks

- The first three processes force 64 predictions for A, B and T in turn. The next three stop naturally on each task. A and B must match all 64 [K32-02](../../docs/prefill/project-cycle2/evidence/k32-02/index.json) predictions from jobs 14 and 04 respectively, with a 28-ID prefix through stop. T has a seven-ID [G64 prefix](../../docs/prefill/project-cycle/evidence/stop-32704/05.json) through stop. Its new forced tail is independently established in job 02. Every answer must be exactly correct and visible, with the expected private marker and no foreign markers.
- All six controls are from new processes with no prefix hit. Each establishes its own active cache digest. The verifier rejects reused G64 digests, collisions between controls or comparisons across lengths. Loaded turns must match the corresponding control through all delivered IDs and at the same active length. A remains the producer. Only B may hit the 30,660-row prefix. T cannot share.
- The original [combined audit](../ProjectCombinedCheck/audit.py) checks admission, interruption, transfer, cancellation, explicit release, revocation, slot absence and digest equality. Its functions are bound privately to the 48,640-byte ledger, 512-row rounding, 2,560-row chat reserve and 2,560 MiB admission cap. Shared peak admission is 1,805 MiB and final retained capacity is 1,686.25 MiB. Independent B initially needs 3,158.75 MiB in FIFO or 3,182.5 MiB with priority and must defer before any callbacks. It may retry only after explicit retirement of the completed A branch.
- Processes require AC at both ends, matching device and execution identity, intact inputs and source inventory, zero swap-outs, ordered monotonic clocks, terminal acknowledgement, no missed samples, a maximum sampling gap of 1.5 seconds through acknowledgement and every sample strictly below 12 GiB. Ledger capacity and sampled process residency are separate. Polls can miss brief peaks.
- Six controls and 24 loaded deliveries account for 1,017 completed-turn IDs. The four callbacks from the cancelled B attempt in job 08 are compared with the retry prefix and counted separately, for 1,021 expected callbacks in all. A caller should require complete and contract_verified to be true and failures to be empty. The smoke cannot qualify release, make a speed claim, establish p95 or show A acting as a prefix receiver.

| Jobs | Scope |
| --- | --- |
| 00–02 | Forced A, B, T controls |
| 03–05 | Natural A, B, T controls |
| 06–07 | Shared forced, priority chat at the first eligible public layer or eighth output |
| 08 | Natural, interrupted, partial B cancellation, retry and owner revocation |
| 09–12 | Natural, independent FIFO, shared priority, shared FIFO, independent priority |
| 13 | Natural, shared, priority at the eighth output |

## CPU reproduction

Run in the repository root with the pinned local tokenizer and tokenizers 0.22.2. The tests build temporary synthetic records in this folder using published smoke clocks, independently scaled allocations and fabricated digests. They never launch a child or open model weights. Synthetic results are not device evidence.

~~~bash
R=Research/ProjectSharedKeysCheck
"$PYTHON" -I -B "$R/test_study.py" --tokenizer "$TOKENIZER" -v
"$PYTHON" -I -B "$R/study.py" replay "$DATA" --pin "$PIN" --stamp "$STAMP" --tokenizer "$TOKENIZER"
~~~

The portable API uses only the archive and the local offline verification bundle.

~~~python
import runpy
from pathlib import Path

api = runpy.run_path("Research/ProjectSharedKeysCheck/study.py")
report = api["replay"](Path(data), pin, stamp, Path(tokenizer))
~~~

Include this folder, ProjectSharedKeys/stage.py, ProjectCombinedCheck and the original StopCheck and ReadyCheck dependencies, the frozen project scripts and manifest, stop-32704, c-smoke-32704-01 and k32-02 public evidence. The checker loads only the existing synthetic workload, these pinned parent records and the submitted data. The compiled probe and model weights are unnecessary for archive replay.

## Supervised device runs

The operator provides a new private work directory, the unchanged 22-input fixture directory, the registered checkpoint and an absolute path to the dedicated binary from [ProjectSharedKeys](../ProjectSharedKeys/stage.py). The expected stage manifest SHA-256 is cfb7081532a8f1e58d3538c54882ceca9e38a020a9094b548236ae765a26c7b1. Registration, source checks and each individual step require the approved exclusive queue with OS_CORE_QUEUE, OS_LOCAL_M5_QUEUE and OS_REQUIRE_POWER all equal to 1. The child receives the explicit AC guard in addition to the original offline and acknowledgement flags. Store the registration pin outside RUN before launching any step.

~~~bash
set -eu
opts=(--tokenizer "$TOKENIZER" --native "$COMBINED" --model "$OSCILLA_MODEL_DIR"
      --fixtures "$FIXTURES" --binary "$SLOT/project-probe")
bash "$LOCK" "$PYTHON" -I -B "$R/study.py" init "$RUN" "${opts[@]}" > "$RUN.pin"
PIN=$(cat "$RUN.pin")

# Execute one supervised index at a time in increasing order, from 0 to 13.
bash "$LOCK" "$PYTHON" -I -B "$R/study.py" step "$RUN" "${opts[@]}" \
    --pin "$PIN" --index "$I" > "$RUN.$I.report"

# Offline inspection. Seal after completion or a terminal failure only.
"$PYTHON" -I -B "$R/study.py" partial "$RUN" --pin "$PIN" --tokenizer "$TOKENIZER"
"$PYTHON" -I -B "$R/study.py" seal "$RUN" --pin "$PIN" --tokenizer "$TOKENIZER" \
    --out "$DATA" > "$RUN.sealed"
STAMP=$("$PYTHON" -I -B -S -c 'import json,sys; print(json.load(open(sys.argv[1]))["stamp"])' "$RUN.sealed")
~~~

Each NN.started binds the command, index, pin and previous record digest. Index zero links directly to the plan. A complete NN.json retains the standard combined schema. NN.failure.json contains only a fixed diagnostic and, for a valid synthetic stream mismatch, the observed IDs, cache hash, first mismatch index and case so replay can recompute the failure. Other host failures have only a reason and launch link. The collector cannot independently infer their underlying cause. A lone start marker is a terminal interruption. All of these states block the next launch. A resource breach preserves the checked row and reports a hold. Never retry a spent command or seal while the process is active.

The seal copies the validated plan, links and available outcomes into a new directory. The printed stamp authenticates that file inventory. Clean partial groups cannot seal. A failed archive can replay successfully as a record of failure. Neither that fact nor a passed smoke modifies the original G64 or K32 qualification decisions.
