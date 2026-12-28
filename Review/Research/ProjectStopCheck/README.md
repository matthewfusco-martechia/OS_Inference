# Private chat at the first public chunk, with ordinary stopping

Two authorized agents arrive together at time zero. Agent A starts from an empty reader. Agent B follows and may reuse exactly the authorized public prefix, 6,144 or 30,660 IDs. A synthetic private ticket arrives 250 ms after A starts. FIFO serves the ticket after both agents return. Under the yield policy A pauses once at its first completed public chunk, 2,048 or 2,044 IDs, and resumes after the ticket returns. The policies use one serial reader.

The ticket has an explicit grant to use slot 2 privately. It cannot read or publish project rows. Its fixture comes from Willow. The owner is the synthetic Orchard account. The host also attempts a separate unauthorized call and checks all final active branches. The grant checks and canaries cover these recorded requests only.

## Registration and collection

Use the original 22-case fixtures with manifest SHA-256 `87530ae67ae9ab049e51177dfcdc42e6b9d84122288f23dd0cd92d402ad173a7`. The shared [collector](../ProjectReadyCheck/check.py) supplies sampling and a private process environment. This diagnostic has its own schedules, clocks, scorer checks and archive. It uses the original inputs for agent_a, agent_b and chat_short. Both agents have exactly the seed length.

From the research checkout, set PY to Python with tokenizers 0.22.2, XCODE to the absolute directory of the registered release dependencies and M to the aligned checkpoint. Use native revision `0700549861b886b6cb0f85d0af74236e4a22a896` in the adjacent project-stop checkout. If the fixtures have already been prepared, reuse that directory.

~~~bash
R=Research/ProjectStopCheck
F=.build/project/fixtures
T="$M/tokenizer.json"
P=../project-stop/.build/project/stop/project-probe
(cd ../project-stop && bash scripts/project/build.sh "$XCODE" stop stop)
# Only when F is absent
"$PY" -I -B scripts/project/workload.py --tokenizer "$T" --output "$F"
"$PY" -I -B "$R/stop_test.py" --tokenizer "$T"
~~~

Use a new private directory D and a separate PIN for each N, 8192 and 32704. Save the printed PIN externally before any process. Init checks the native source and build files, all ten checkpoint inputs, executable, scheduler helpers and prepared IDs. Append `--repo PATH` for a separate trusted helper checkout.

~~~bash
"$PY" -I -B "$R/stop.py" init "$D" --n "$N" --model "$M" --fixtures "$F" \
  --tokenizer "$T" --binary "$P" --probe-repo ../project-stop
~~~

Run each I once in order inside the serial M5 inference lock. Both OS_CORE_QUEUE and OS_LOCAL_M5_QUEUE must equal 1. Each index launches a separate process. Keep redirected output outside D. On failure, preserve the partial folder and its single-use markers.

| I | Requests in that process |
| --- | --- |
| 0, 1, 2 | Forced A, B and private ticket respectively, 64 IDs each |
| 3, 4, 5 | Natural A, B and private ticket respectively |
| 6, 7 | FIFO then yield with all three requests |
| 8, 9 | Yield then FIFO with all three requests |

~~~bash
"$PY" -I -B "$R/stop.py" run "$D" "$I" --pin "$PIN" --binary "$P" \
  --fixtures "$F" --model "$M" --tokenizer "$T"
~~~

## Offline checks

Use a separate new OUT per size. Seal prints STAMP. Save it externally. Only synthetic prediction IDs, numeric observations, hashes and the registered plan and report enter the package.

~~~bash
"$PY" -I -B "$R/stop.py" seal "$D" "$OUT" --pin "$PIN" --tokenizer "$T"
"$PY" -I -B "$R/stop.py" replay "$OUT" --stamp "$STAMP" --tokenizer "$T"
~~~

The offline bundle needs this folder, Research/ProjectReadyCheck/{check,audit}.py, scripts/project/{support,workload,verify,report,chat,registration}.py, docs/prefill/project-verification/manifest.json and the pinned tokenizer. It can regenerate all inputs on CPU without model weights, device scripts, raw traces from earlier studies or a native build.

## Reading the screen

Natural output includes the first 151643 or 151645 ID, with a maximum of 64. The scored answer ends immediately before that ID. Each independent natural run must equal the appropriate forced prefix. Every loaded run must reproduce the three natural controls and their active KV digests. Each digest covers prompt length plus emitted length minus one. Capacity uses the entire requested 64-ID allowance, the ordinary 2,560 MiB ceiling and the 2,560-row chat reserve. The nested ticket accounts for A's paused allocation while committing only its own private pages.

Chat visible time runs from the 250 ms arrival to the first nonempty decoded text. Completion runs from simultaneous agent arrival through the last emitted ID across the three requests. The last agent ID and return are reported separately. In-call cache auditing before later requests affects these clocks. Post-token intervals include other return work as well as in-call audits. The final repeat audit is timed separately after all calls return.

Each size passes the provisional screen only when both orders show strictly earlier chat visibility and at most 10% additional overall completion time per pair. Controls and both policies require visible answers, exact ticket responses, parity with the natural scores, AC power, zero observed swapouts, no missed polls and every sampled peak below 12 GiB. Possible exit races are counted separately and still fail full coverage. A repeated agent mistake remains a quality loss in the task score. These two paired observations cannot estimate p95 or establish concurrent service, general isolation or release readiness.
