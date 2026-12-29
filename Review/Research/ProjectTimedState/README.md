# Time one fresh answer and verify its active G64 state

This isolated M5 Pro pilot checks whether a timed request returns the archived 64 IDs and leaves the same active KV bytes as its newly built counterpart. One native process generates one forced stream. The probe records the original first-ID, first-visible-text and last-ID clocks before hashing. The new registration cannot authorize dispatch or replace AC-02. Original directories, executables, weights, kernels, policies and scores remain unchanged.

## Scope and limits

Only the two seen AC-02 documents at each length are admitted. The staged entry point requires OS_TIMED_STATE=1, the exact mode settings, the original queue flags, AC requirement, full 4-bit G64 geometry and canonical prepared-ID digest. It validates the input before opening a session. Each turn starts with empty storage and zero reuse. The 8K projection and 32K resident-fused paths keep their original positive dispatch counters. The reference has no dispatch counter and is bound by its build, process and receipt. Unknown inputs and mismatches stop without starting a fallback or replaying an ID. The ordinary reader remains separate.

| Indices | Prepared IDs | Document | Order | Original score for each arm |
| --- | ---: | --- | --- | ---: |
| 0, 1 | 8,192 | Dictionary | ref, m5extended | 8/8 |
| 2, 3 | 8,192 | Logbook | m5extended, ref | 7/8 |
| 4, 5 | 32,704 | Dictionary | m5attnl, ref | 0/8 |
| 6, 7 | 32,704 | Logbook | ref, m5attnl | 4/8 |

The table uses repeat one at 8K and repeat two at 32K from the [sealed plan](../../docs/prefill/project-cycle2/evidence/ac-02/data/records/plan.json). All 64 predictions, including IDs after an ordinary stop, must match the original absolute streams. The original score and exact-answer flags must also match, including the mistakes. With just one pair per document, elapsed times are descriptive. No particular speedup qualifies.

## What the hashes and clocks mean

* The pre-decode [AC diagnostic](../../scripts/first_read/m5_speed.py) hashes its prompt cache before calling the decoder. This pilot waits for synchronous native completion, records the borrowed plane identities, then reopens those same MLX views after generation returns. It checks non-overlap, data address, capacity, type, strides and cursor. The index starts at the first prediction. Only 63 of the 64 generated IDs have been fed back to the model.
* The raw SHA-256 order is 40 layers, each layer's K codes, scales, biases and V codes, scales, biases, then eight heads within each plane. Per-head row bytes are 64, 4, 4 for each of K and V. A head begins at its **physical** pitch. Only its **active** rows enter either digest. The first n rows *after* decode are checked against the archived pre-decode dictionary digest. Logbook has no historical cache reference. Both the post-decode prompt digest and the full n+63 digest must match within each new pair. This cannot rule out transient changes restored before drain.
* Active sizes are 380,390,400 and 1,509,903,360 bytes. Allocation stays at 448,266,240 and 1,557,135,360 bytes. No tensor bytes or addresses are exported. The original route signature, one TIMED_STATE JSON line and ordinary CLI response come from the same invocation. The private reply contains prompt and text only until redaction. The approved records retain the 64 predicted IDs, fingerprints, state, clocks, original scores, load and process samples.
* Setup, ready and turn ticks are offsets from command entry. First, visible, last, drained, returned and both audit ticks use the original prepared-ID turn start. The CLI's 63-decode interval must reconstruct the same last callback. Drain is the first timestamp after the synchronous native call. Reported drain cost includes any callback tail between last ID and native return. Return includes backing validation and host bookkeeping. After the memory snapshot both CPU digests, cursor checks and output fingerprint are charged to the audit. Serialization, process startup and teardown remain in the independently measured process wall interval. The host retains preflight and postflight costs separately. Neither first text nor the forced last ID establishes a natural stop clock.

## Offline checks

Python 3.10+ suffices. The second command additionally inspects just the frozen Swift inputs and build scripts. No compiler or inference is used.

~~~sh
R=Research/ProjectTimedState
python3 -I -B -S "$R/test_state.py" -v
python3 -I -B -S "$R/test_state.py" --sources "$PB" -v
~~~

Tests cover padding, suffix mutations, a late changed token, clock reconstruction, absent dispatch proofs, capacity drift, failures, continuation attempts and sealed replay. The optional test compares the untouched callback and generation regions byte for byte. The public replay depends on [ProjectCorrectLatency](../ProjectCorrectLatency/README.md), [ProjectActivationCounts](../ProjectActivationCounts/README.md), [ProjectActivationCheck](../ProjectActivationCheck/README.md) and their verified dependencies, including the AC-02 records, original scripts and count-study helpers. It requires no prompt files, model, tokenizer, Swift modules, compiled probe or SDK.

## Private staging

Only the exclusive host queue owner performs the remaining build and run steps. Use absolute paths. PB is the original M5 pbench. S and D are new directories with existing parents, outside PB. LOCK is the existing exclusive launcher. PY is the approved interpreter with tokenizers 0.22.2. OSCILLA_MODEL_DIR names the original aligned extended model. Retain the same system web2 dictionary. Keep logs, pins and reports outside S and D.

* Parent inputs include pbench/OscillaSessionKit, oscilla/Command.swift, the two frozen sourcem5extended and sourcem5attnl paths and corresponding recipes. The [count inventory](../ProjectActivationCounts/stage.py) binds the original diagnostic folders, Release resources, libraries and headers. All compile and link inputs are copied into S. The only new runtime Swift is the audit and its narrow hooks. No parent build script is invoked directly.
* Generated Swift set SHA-256 is c41b48fca26d79f6c7469aab2a8d3511901ff6fcfc17201d9b56e975847da840. Stage manifest SHA-256 is 4baab5ab0ec1eb368896f4e5f8e9a595b4b38161a43073310669e5f8a20a3464. The new binaries are separately registered. Identical, substituted or original binaries are refused.

~~~sh
set -eu
export OS_CORE_QUEUE=1 OS_LOCAL_M5_QUEUE=1 OS_REQUIRE_POWER=1
python3 -I -B -S "$R/stage.py" "$PB" --dry
python3 -I -B -S "$R/stage.py" "$PB" "$S"
for name in tsref ts8 ts32; do
    bash "$LOCK" bash "$S/build$name.sh"
done
python3 -I -B -S "$R/stage.py" "$PB" "$S" --check
~~~

## Register, gate the long phase and seal

The runner regenerates prompts with the pinned tokenizer and seed, verifies each digest and supplies every mode flag. Timed-state supervision adds no model call to registration. It rechecks the stage and the ten checkpoint inputs before and after each command. The environment flags provide no lock on their own.

~~~sh
PIN=$(bash "$LOCK" "$PY" -I -B "$R/study.py" init "$D" --pbench "$PB" --slot "$S")
printf '%s\n' "$PIN" >"$D.pin"
for i in 0 1 2 3; do
    bash "$LOCK" "$PY" -I -B "$R/study.py" run "$D" --pbench "$PB" --slot "$S" --pin "$PIN" --index "$i" || break
done
python3 -I -B -S "$R/study.py" status "$D" --pin "$PIN"
~~~

Check verified equals 4 and failure is null before proceeding. A started index is consumed permanently. Stop on any failure. A torn marker without a terminal record fails closed and cannot be retried. On a recorded failure, seal the stopped panel instead of continuing.

~~~sh
for i in 4 5 6 7; do
    bash "$LOCK" "$PY" -I -B "$R/study.py" run "$D" --pbench "$PB" --slot "$S" --pin "$PIN" --index "$i" || break
done
python3 -I -B -S "$R/study.py" seal "$D" --pin "$PIN" --out "$SEALED" >"$D.summary"
~~~

Save the evidence field from the report independently as STAMP. Replay and compare the report. A correctly reproduced adverse result returns 1. Keep the report and terminal evidence even in that case.

~~~sh
python3 -I -B -S "$R/study.py" replay "$SEALED" --pin "$PIN" --evidence "$STAMP" >"$D.replayed"
cmp "$D.summary" "$D.replayed"
~~~

Preflight permits three idle checks with both CPU readings ≥65% and GPU ≤15%. The frozen platform is a 48 GiB Apple M5 Pro, macOS 27.2, 16 KiB pages, AC power, more than 10 GiB free storage and zero additional swap-outs. The process deadline is 360 seconds, 48 minutes maximum process budget across eight jobs, excluding guards, builds and registration. The poll interval is 750 ms and any gap above 1.5 s rejects. A single missed terminal poll requires a successful exit with unchanged complete output within 250 ms, after the audited interval and within 500 ms of completion. Wall and monotonic durations must differ by less than 100 ms. Every sampled peak and independently reported footprint, resident and peak RSS value must be below 12 GiB. These observations cannot certify an upper bound between samples or authorize the separate [adaptive choice](../ProjectAdaptiveLaunch/README.md).
