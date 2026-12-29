# Does the next choice follow the question or the supplied answer order?

This diagnostic uses one published synthetic logbook with three 32,704-ID requests. It examines K32/V64 only. The [loss review](../ProjectLossIsolation/README.md) shows a wrong first digit at index 42 and an omitted separator at 48 after earlier fields were answered correctly. The earlier answer order and the question both differed. To separate these inputs, cross the question with IDs previously emitted by the **same reader** on a different order. All indices below start at zero.

The originals in [order-01](../../docs/prefill/project-cycle2/evidence/order-01/verified.json) provide the only supplied IDs. O is original, S swaps Cedar and Oak, E swaps Cedar and Elm. No assistant inserts expected codes or intervenes on a stop. Each prefix ends **before** the last prediction being measured. None contains a stop. The host records a greedy proposal before any supplied ID and after every supplied ID. No proposal feeds the next step.

| Launch | Question | Prefix donor | Supplied count | Required original proposals |
| --- | --- | --- | ---: | --- |
| 0 | O | O | 48 | 0–48, including ID 17 at 42 and premature stop 151645 at 48 |
| 1 | S | S | 42 | 0–42, including ID 22 at 42 |
| 2 | E | E | 48 | 0–48, including space 220 at 48 |
| 3 | O | S | 42 | O 0–7 |
| 4 | S | O | 42 | S 0–7 |
| 5 | E | O | 48 | E 0–7 |
| 6 | O | E | 48 | O 0–7 |

All three controls must pass before any cross. For the crosses the first differing supplied ID is at 7, so the eighth proposal must still match the receiving question. Later proposals are conditional diagnostics. Earlier stop proposals are flagged even if the supplied history continues. They do not stop the fixed-length measurement.

## Registered interpretation

For Birch's first digit the expected choice in both questions is ID 17, the digit 2. For the separator both questions require ID 220. Interpret the two endpoints separately.

| Endpoint | Cross indices in comparison order | Follows question | Follows supplied history |
| --- | --- | --- | --- |
| 42 | 3, 4 | 17, 22 | 22, 17 |
| 48 | 6, 5 | 151645, 220 | 220, 151645 |

Any other pair is unresolved, including a different stop ID. The two crosses can intentionally supply codes in an order that conflicts with the question. At 42 the first six codes form the same set, in two orders. At 48 the earlier field set also differs. One-way switches and contradictory histories are insufficient to attribute a specific defect. Following the question would justify examining prompt processing. Following the donor would motivate output planning tests. Neither isolates a layer, precision issue or internal cache state. The sample cannot establish a general effect.

The earlier [matched-history](../ProjectMatchedHistory/README.md) probe uses a longer, correct history on O. Only proposals 0–48 of its K32 original logbook overlap control 0. After independent successful replays, agreement(cross_report, matched_report) verifies those 49 choices and parent stamps. The seven later proposals in that older test follow additional supplied IDs and have no counterpart here. Release and accuracy scores remain unchanged. This code never looks up matched captures.

## Offline checks and prerequisites

From the repository root, CPU tests require the checked-in scripts, the pinned helpers and the public catalog with order-01 and k32-02. Optional source rendering uses the same local stock Git blobs as ProjectMatchedHistory, with network fetch disabled. Optional parent replay re-encodes only O/S/E with tokenizers 0.22.2 and the registered Qwen3-14B-4bit-128K tokenizer T. Neither test starts a model.

~~~sh
R=Research/ProjectCrossHistory
python3 -I -B -S "$R/test_study.py"
"$PY" -I -B "$R/test_study.py" --stage --tokenizer "$T"
~~~

## Queue owner only

Proceed only after manual review of the earlier matched controls and independent authorization of this test. Use a new private S under .build, a separate fresh D and an unused OUT. The generated stage receipt must be 56a286fd71df24d105599e9ef8045e819ba666b554790e0466dceaf6396da7c4. Only PromptReader.swift and Command.swift change relative to the matched K32 stage. The overlay replaces the two lengths and binds exactly seven allowed prompt/history digest pairs. It leaves the matched native calls, model, reservation and core sources untouched.

~~~sh
umask 077
python3 -I -B -S "$R/stage.py" --out "$S"
bash "$S/build.sh" "$XCODE"
"$PY" -I -B "$R/study.py" init "$D" --tokenizer "$T" --k32 "$S/oscilla"
~~~

Record the printed plan PIN externally before any launch. Build and run under the existing exclusive queue policy. Set OSCILLA_MODEL_DIR through the supervisor, which supplies OS_CORE_QUEUE=1, OS_LOCAL_M5_QUEUE=1 and OS_REQUIRE_POWER=1. Run each index I once, in increasing order. Stop on the first failure.

~~~sh
"$PY" -I -B "$R/study.py" run "$D" --tokenizer "$T" --k32 "$S/oscilla" --pin "$PIN" --index "$I"
~~~

The guarded host and collector verify the executable, linked objects, ten model files, prompt and teacher hashes, echo, two callbacks per decode call, zero reuse and every native cursor. AC, no observed swap-outs, GPU usage ≤15% before launch, free space above 10 GiB, timeout and sampling continuity are mandatory. CPU idle is recorded. Peak resident estimates and process counters must be below 12 GiB. Only a confirmed final exit race can excuse a failed sample. Stop on foreign synthetic ticket, identity, resource, control or callback failures. A started index is spent. No timing comparison or state-digest claim is supported.

~~~sh
"$PY" -I -B "$R/study.py" seal "$D" --tokenizer "$T" --pin "$PIN" --out "$OUT"
"$PY" -I -B "$R/study.py" replay "$OUT" --tokenizer "$T" --pin "$PIN" --evidence "$SHA"
~~~

Retain evidence_sha256 from seal as SHA. Append --partial to both commands only for a stopped run. A successful partial prefix cannot be sealed. Store console reports outside the single-use folder. Replay requires neither the private stage, executable nor weights. From runpy, call Study(tokenizer).replay(folder, pin, partial=False, evidence=sha) using a Path folder. The report retains all proposals and separately names the question, donor, endpoint and comparison order. No content from protected confirmation cases is needed.
