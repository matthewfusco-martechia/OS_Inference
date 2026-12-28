# External foreground submission

The [combined test](../ProjectCombinedCheck/README.md) has a deterministic arrival time. This pilot hands a private question to the same reader **from another thread**. Only the original reader performs model computations. A pending question occupies one position. A competing question must wait or retry. The synthetic host issues separate, revocable permissions. It cannot validate a signed application's account boundary.

The background job polls at synchronized layers of the first chunk. Once native generation starts this version waits for the decoder to drain all the way to its end. The retry submits at ID 4 and must wait for ID 64. The purpose is to verify identity, cancellation and safe publication in the presence of another client. Synchronized observers, injected failures, forced outputs, state audits and waits make it unsuitable for latency claims.

## Inputs and outcomes

Use OS_Inference revision 8bcc069b468e15c59a452e6889a238c87291b8bd from the private project-live-submit checkout. Keep the combined controls at the registered power, prompt size, cache and model. The nine pairs exercise successful sharing, foreground cancellation, consumer failure, cancellation while paused, revocation during generation, refusal at the last publication gate, revocation of the child, retry and closure. There are 18 attempted turns, including eight abandoned turns. Every delivered token prefix must match the forced no-sharing control and every published cache must match its independent digest. Interrupted work cannot replace any earlier branch. After revocation six attempted reads must fail.

The two Python files named check_live are frozen copies of the separate host checker and its synthetic examples. The collector replays that checker against the earlier isolated controls and then independently audits callback counts, footprints, charges, transitions, samples, time and the ledger. It writes synthetic prompts as hashes and keeps generated IDs, cache hashes and relative times for independent review. No private log or model weight belongs in the evidence.

## Verification

Use the same M, PY, T, LOCK, XCODE and F as the combined experiment. Choose an unused private D and run from the research checkout. Set both queue flags only when the common launcher holds the machine. Building the host and registering the binary require a trusted checkout. Record the final SHA-256 line of the registration output separately as PIN. Preserve the stamp of the successful capture separately as STAMP.

~~~bash
L=Research/ProjectLiveCheck
N="$PWD/../project-live-submit"
P="$N/.build/project/live/project-probe"
python3 -I -B -S "$L/check_live_test.py"
"$PY" -I -B "$L/test_contract.py" "$T"
bash "$LOCK" bash "$N/scripts/project/build.sh" "$XCODE" live live
bash "$LOCK" "$PY" -I -B "$L/contract.py" init "$D" --tokenizer "$T" \
    --model "$M" --native "$N" --binary "$P" --fixtures "$F"
bash "$LOCK" "$PY" -I -B "$L/contract.py" capture "$D" --tokenizer "$T" \
    --model "$M" --native "$N" --binary "$P" --fixtures "$F" --pin "$PIN"
"$PY" -I -B "$L/contract.py" replay "$D" --tokenizer "$T" --pin "$PIN" --stamp "$STAMP"
~~~

Offline review requires only plan.json, started, events.jsonl and trace.json from D, the local tokenizer and this research tree. No executable, model weights, cache payloads or error logs are needed. A digest detects an accidental change against an independent receipt. It cannot establish where a trace was generated.

## Interruption inside native generation

The follow-up version at ac5043d5355aee58017f2c0c17a3f6edc777a461 has its own guard. Its reader polls once more after the final prompt computations. A chat arriving during native generation stops further submissions. If one more prediction is outstanding the engine delivers that result once, checks whether generation has already stopped, and drains the ring before yielding the lane. The resume seed is the last delivered prediction. Its cache write starts at the prompt length plus the delivered count minus one. Both the seed and the buffers remain private to the synchronous call. A cancelled or revoked agent cannot resume.

The 11 pairs include an ordinary native control, arrivals after ID 1, 4, 27 and 63, a prompt-ready pickup, two cancellations and two revocations. A request after ID 27 has an ordinary stop pending. It must drain at ID 28 and never resume. A request after ID 4 has ID 5 pending. Successful continuation must come back at ID 6. The live reader also serves the identical early-stop task without interruption as a reference. Both stop-aware results must match the 28-ID control from the independent combined measurement.

Repeat the procedure above with N pointing to project-dynamic, P ending in project/dynamic/project-probe, and the build.sh arguments dynamic dynamic. Use dynamic.py for every collector operation, including replay. Command and plan fingerprints are distinct. The checker requires five real native resumes, four intact independent references, 1,062 delivered IDs, 18 committed histories and four discarded updates. One phase may have several state transitions. Durations are diagnostic because the injecting thread coordinates its calls and some tasks emit forced IDs. The observer records the first callback, which differs from first visible text.

~~~bash
python3 -I -B -S "$L/check_dynamic_test.py"
"$PY" -I -B "$L/test_dynamic_contract.py" "$T"
~~~
