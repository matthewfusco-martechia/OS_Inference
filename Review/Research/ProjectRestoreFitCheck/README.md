# Opt-in prefix restore pilot

This research check tests whether the serial reader can allocate only the authenticated pages that match a public synthetic edit. It uses one probe, one archive per length and one new process per call. Only **run** launches hardware. A plan or passing pilot confers no release or timing qualification.

| Index | Case | Operation |
| --- | --- | --- |
| 00 | edit_at | Fresh, no disk |
| 01 | baseline | Generate and publish to an empty, private archive |
| 02, 03 | edit_at | Stock restore, then opt-in fit restore |
| 04, 05 | baseline | Stock restore, then fit restore of the unchanged document |

Fit is enabled only at 03 and 05. Every prediction, including all forced IDs after stop, and the active cache digest must equal the applicable v9 fresh control. The v9 controls and restart files are read through pinned project reports. The original scorer checks all four visible fields, strict answer, stop and other-session markers. Replaying the same v9 IDs and active digests binds each edited response to 00 and each unchanged response to 01. Any miss, fallback, extra field or unexplained ledger change stops collection.

| Size | Width | Edit rows / full rows | Edit stock → fit retained bytes | Extra scan bytes, edit / full |
| --- | --- | --- | --- | --- |
| 8192 | 2048 | 4096 / 6144 | 495452160 → 401080320 | 180 / 180 |
| 32704 | 2044 | 16352 / 30660 | 2194145280 → 1533542400 | 540 / 900 |

These are predeclared requirements. Each KV row is 46080 bytes. Round public and private reservations independently to multiples of 512 rows. Unchanged restores must save zero. Read counts include a 52-byte header, all matched records, one additional 60-byte record for the edit, and every 60-byte digest record from the fit pre-scan. The scan clock is included in restore time, which is included in first-token and visible times. The report keeps startup, generation, peak MLX, resident estimates, exit clocks and the summed process wall time for verified launches only. Fixed order, a warm file cache and single observations preclude a speed claim. A smaller reservation need not lower observed peak resident memory. The v9 pilot uses a 6 GiB experimental KV budget. The 2.5 GiB admission comparison in ProjectRestoreBudget is arithmetic only.

## Reproduction

Start in the repository root. CPU tests need only Python 3.11+, the adjacent ProjectRestoreFit and ProjectG32Check sources, pinned scripts under scripts/, the frozen project-verification manifest and the public project-cycle/evidence/v9-{8192,32704} project reports, controls and restart rows and traces. The tests use simulated launches and a limited digit decoder. They cannot establish a native result.

~~~sh
python3 -I -B -S Research/ProjectRestoreFitCheck/test_study.py
~~~

For registration, collection and replay use a Python environment with tokenizers 0.22.2 and the pinned Qwen3-14B-4bit-128K tokenizer file T. Only collection needs the ten local model assets in OSCILLA_MODEL_DIR and the prepared public fixture folder F. Replay does not require the build, a device, the parent native tree, weights or saved prompts.

The queue owner stages once using ProjectRestoreFit from 888664cc3d97e8681d0f29c0c21ce7994b4ffa1b. Supply a new private absolute directory S, an approved Release object location XCODE and prepared fixtures. Run the build under the existing queue policy. The stage receipt must be 9f82f55a507137f002ad188cb8d3ae5be4d1bc362d9e93bdc2721270e622de76.

~~~sh
umask 077
R=Research/ProjectRestoreFitCheck/study.py
P=../project-admission
B="$S/.build/project/fit/project-probe"
python3 -I -B -S Research/ProjectRestoreFit/stage.py --parent "$P" --out "$S"
bash "$S/scripts/project/build.sh" "$XCODE" fit serial
python3 -I -B -S Research/ProjectRestoreFit/stage.py --parent "$P" --out "$S" --check-build
~~~

Use new private directories D and OUT. Register and preserve the printed PIN separately before launch. Keep console reports and pins outside both folders.

~~~sh
"$PY" -I -B "$R" init "$D" --size 8192 --base "$P" --binary "$B" --tokenizer "$T"
~~~

Use one exclusive supervised queue acquisition for this next command. The supervisor must hold the lock and supply OS_CORE_QUEUE=1, OS_LOCAL_M5_QUEUE=1 and OS_REQUIRE_POWER=1. Leave OS_RESEARCH_ARCHIVE, OS_PROJECT_RESTORE_FIT and OS_PROBE_TIMING_ONLY unset. The collector checks these flags and cannot prove external lock ownership.

~~~sh
"$PY" -I -B "$R" run "$D" --pin "$PIN" --base "$P" --binary "$B" --fixtures "$F" --tokenizer "$T"
~~~

Release the queue and seal a completed or failed trial. Store the reported evidence SHA separately, then replay with both external digests.

~~~sh
"$PY" -I -B "$R" seal "$D" --pin "$PIN" --tokenizer "$T" --out "$OUT"
"$PY" -I -B "$R" replay "$OUT" --pin "$PIN" --tokenizer "$T" --evidence "$SHA" > "$REPORT"
python3 -I -B -S Research/ProjectRestoreBudget/budget.py --fit "$REPORT" "$PIN" "$SHA"
~~~

The final budget cross-check is optional and expects a complete run. Stop for human review of the 8192 result. Only after a complete successful review, repeat with size 32704, fresh directories and new digests. Append the following arguments to **each** of init, run, seal and replay.

~~~sh
--short "$OUT8" "$PIN8" "$SHA8"
~~~

Portable API via runpy is replay(folder, pin, evidence, tokenizer, short=None). Pass short=(folder8, pin8, evidence8) for the larger case. Reports contain size, pin, evidence, complete, status, terminal, rows, processes, comparisons and timing_eligible=false. Require complete before any memory conclusion.

## Failure and privacy boundaries

- Identity checks cover the source stage, serial binary, object receipts, manifest, both prompt file digests and ten-file model binding. The supervisor checks live inputs before each launch and at the end. Digests enable reproducibility, without proving hardware provenance.
- The probe receives one ephemeral 32-byte key via stdin only on archive calls. Scratch lives in a separate owner-private temporary directory. Only the synthetic prefix and a writer lock are accepted. The archive must retain its file identity, size and modification stamps throughout all four reads. Cleanup runs on success, failure and ordinary handled interruption. The mutable key buffer is cleared. Forced termination or power loss can leave private scratch, and Python cannot guarantee erasure of every transient copy.
- Require AC, no observed system swap-out increase, more than 10 GiB free plus archive space at launch, and GPU usage at most 15%. Later commands may take up to three load samples after the preceding process exits. CPU idle is informational. Each process has 640 seconds. Sample at approximately 0.75 seconds with a maximum 1.5-second gap. Require at least two samples, peaks below 12 GiB and no failed polls except a terminal race with completed stable stdout and successful exit within 250 ms.
- Exclusive attempt markers prevent reuse of a started folder. On the first failed gate the run exits nonzero. A terminal failure can be sealed with its verified prefix and bounded diagnostic fields only. An unfinished attempt without a terminal receipt or a torn record cannot qualify or resume. Exports exclude the key, archive, prompts, raw stdout/stderr, model files and local paths.
