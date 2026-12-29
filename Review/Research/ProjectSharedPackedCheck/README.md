# Packed projections in a shared K32 project

This integration pilot covers one previously scored 32,704-token project on the registered M5 Pro. Both arms use the [same isolated executable](../ProjectSharedPacked/README.md) with explicit OS_SHARED_PACKED values 0 and 1. Every index starts an empty reader under a new lease. No branch crosses arms or processes. Only a complete pilot satisfying every screen may suggest a larger timing study. Every report keeps timing_eligible and release_qualified false. This study cannot pass a formal tail gate.

## Registration and custody

Supply four externally authenticated triples, each consisting of the data folder, plan SHA-256 and evidence SHA-256. Use data directories without catalog files.

* **screen** is the published K32-02 parent. **fast** must replay completely through [FastK32Check](../ProjectFastK32Check/README.md) with its original stage and that screen. Require all 16 processes, 4 active-state pairs, all 1,024 matched IDs and 8 exact through-stop pairs. Both agent answers must be strictly correct and match the natural controls through their stop in every audit and timed comparison. The earlier incomplete fast-k32-01 cannot qualify. No speed result from FastK32 substitutes for these checks.
* **shared** is the complete 14-process [SharedKeysCheck](../ProjectSharedKeysCheck/README.md) archive. **receiver** must replay all five [SharedReceiverCheck](../ProjectSharedReceiverCheck/README.md) jobs against shared. Preserve each exact stopped response and active digest, in addition to comparisons against new fresh controls separately per arm. Keep the same authenticated 30,660-row public cap, distinct suffixes and private 160-token chat.

| Canonical receiver command | Physical indexes in order | Work |
|---|---|---|
| 000 | 0 stock, 1 packed | A alone |
| 001 | 2 packed, 3 stock | B alone |
| 002 | 4 stock, 5 packed | Private chat alone |
| 003 | 6 stock, 7 packed | A produces, B receives |
| 004 | 8 packed, 9 stock | B produces, A receives |

The plan binds the physical order, arm, binary, checksums, parent seals, fixture bytes, execution profile, activation counts and rules through the pinned generator, checker and stage. A synced NN.started consumes the index before measurement. A terminal rejection, interruption or resource failure stops the sequence. Never relaunch a spent index. The original supervised capture acknowledges the process after receiving its report and ready line. Only an exact route receipt and its digest survive from stderr. The receipt counts graph calls including the cancelled receiver. No counter establishes GPU instruction issue.

Audit uses the exact receiver service, transaction, reservation and process functions. Only its role lookup sees the canonical five-command table. No event fields are rewritten during review. Independent route checks cover the matched rows, projection totals, first attempt and retry, reserve charges and committed branches. A single global set tracks sampled trace signatures and another tracks successful and cancelled callback streams. The interrupted receiver never publishes state. Require cancellation after four IDs, matching retry prefix, unchanged producer and chat audits, three final branch digests, one removal and three revoked operations denied. In ten valid launches expect 378 predictions plus 16 cancelled callbacks, 18 completed-turn cache audits and 12 loaded/fresh matches. Retained source and evidence do not prove physical erasure.

## Clocks and decision

All service values are relative monotonic integer nanoseconds. Both agents arrive at the common start, chat at the intended 250 ms arrival. Pickup is at the first eligible synchronized layer. The loaded receiver's wait includes its queue, cancellation and retry. Each turn reports arrival to first ID, first visible callback, actual correct stop callback and validated return. These clocks describe the synthetic host. They cannot establish display latency. Every completed reply must have the correct natural stop, score and exact public anchor. The foreground's visible and stop times include pickup delay.

Compare sums within each category, preserving physical indexes and directions. Apply the following once to a complete run, using the exact integer 97/100 test.

1. For fresh A and B, require both first-ID wins and at least 3% saved in aggregate. Chat-alone is a separate control.
2. For loaded 003 and 004, require both wins and at least 3% saved from common arrival through the last successful service return. This includes chat, the interrupted attempt, audits around cancellation and retry. Report the separate final audit, revocation, acknowledgement, process setup and spawn-to-stop/return sensitivity.
3. For both fresh and loaded categories, the sum to the last correct stop must not increase. In each loaded direction, time to visible chat and time to its actual stop must each be no higher than stock.
4. Every process must stay below 12 GiB sampled, with no swap-outs, AC checks, no missed polls and gaps at most 1.5 s through acknowledgement. Keep 0.75 s sampling, the 630 s receipt wait limit, nine seconds to exit after release and 640 s elapsed limit. The maximum loaded sampled peak may not exceed the stock loaded maximum. Show every matched byte delta. Samples can miss transients. The independent 2,560 MiB KV limit includes an agent reserve and excludes device scratch and weights.

A complete slow result remains a complete observation. Performance misses appear in comparison.misses. Integrity and safety failures appear in failures. Validated preceding clocks remain available. A malformed or failed process has only its registered rejection diagnostic. No missing measurements are estimated.

## CPU tests

From the research root, the standard-library checks cover thresholds and a simulated launch boundary. The optional registered tokenizer test uses public completed anchors with synthetic FastK32, shared, receiver and packed observations. No device work occurs. The full offline bundle needs this directory, ProjectSharedPacked/verify.py, both predecessor replay dependency trees and the public K32-02 records. Include the predecessor test helpers for the test suite. The full replay uses the registered tokenizers 0.22.2 environment and dictionary described by FastK32Check.

~~~bash
R=Research/ProjectSharedPackedCheck
python3 -I -B -S "$R/test_study.py"
HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false "$PY" -I -B "$R/test_study.py" --tokenizer "$T"
~~~

## Coordinator protocol

Build the isolated SLOT separately under the exclusive lock. Preserve the Release object identities of the parent. The packed stage SHA-256 is 37f99c52db96135a7353cda40f32580c401c0170d10b8ad2e7ef73d9ba53474b. Before and after each process the live checker verifies regenerated stage inputs, fixture files, binary and checkpoint inputs. These source checks alone cannot attest compiler actions. Use new private RUN and OUT directories. Keep the external PIN and STAMP outside the folders. The launcher supplies OS_CORE_QUEUE, OS_LOCAL_M5_QUEUE and OS_REQUIRE_POWER. The collector sets the route switch from the registration.

~~~bash
set -eu
R=Research/ProjectSharedPackedCheck
offline=(--tokenizer "$T"
         --screen docs/prefill/project-cycle2/evidence/k32-02/data
         da3677a94585ccdd188c5159dc19643c110428b5cbf3a977a5e3f9b270449d10
         ed4ac870c7ed7b1753d124b7f8c05eb6dbac3fe9561593b44a933926e150421b
         --fast "$FAST" "$FAST_PIN" "$FAST_SHA"
         --shared "$SHARED" "$SHARED_PIN" "$SHARED_STAMP"
         --receiver "$RECEIVER" "$RECEIVER_PIN" "$RECEIVER_STAMP")
live=("${offline[@]}" --native ../project-combined --pbench "$PBENCH"
      --binary "$SLOT/project-probe" --model "$OSCILLA_MODEL_DIR" --fixtures "$FIXTURES")
bash "$LOCK" "$PY" -I -B "$R/study.py" init "$RUN" "${live[@]}" > "$RUN.pin"
PIN=$(cat "$RUN.pin")

# One step per invocation. Use I=0 initially, then only the next unused physical index through 9.
bash "$LOCK" "$PY" -I -B "$R/study.py" step "$RUN" "${live[@]}" --pin "$PIN" --index "$I" > "$RUN.$I.report"
"$PY" -I -B "$R/study.py" partial "$RUN" "${offline[@]}" --pin "$PIN"

# Only for a complete or stopped study, after the process exits.
"$PY" -I -B "$R/study.py" seal "$RUN" "${offline[@]}" --pin "$PIN" --out "$OUT" > "$RUN.sealed"
STAMP=$("$PY" -I -B -S -c 'import json,sys; print(json.load(open(sys.argv[1]))["stamp"])' "$RUN.sealed")
"$PY" -I -B "$R/study.py" replay "$OUT" "${offline[@]}" --pin "$PIN" --stamp "$STAMP"
~~~

Catalog API with no executable, private staging tree or weights required

~~~python
import runpy
review = runpy.run_path("Research/ProjectSharedPackedCheck/study.py")["replay"]
report = review(folder, pin, stamp, tokenizer, screen, fast, shared, receiver)
~~~
