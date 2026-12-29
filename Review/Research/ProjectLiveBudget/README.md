# A live veto before prompt processing

This opt-in experiment gives an authorized operator two chances to stop one
fresh natural G64 request. It leaves the original binaries unchanged. Every
outcome has **no dispatch or fallback authority**. Unknown scratch, other
owners, foreground execution costs and sudden system demand still prevent
a whole-device guarantee.

[BoundedRoute](../ProjectBoundedRoute/README.md) checks open files.
[LaunchFootprint](../ProjectLaunchFootprint/README.md) checks a different
child after the fact. [NaturalState](../ProjectNaturalState/Natural.swift.in)
actually pauses a fresh, initialized child before it calls `generate`.
The [adapter](budget.py) uses that existing pause. Only the live request
gets a new process sample, while the original periodic sampler stays active.

## What can stop a request

1. [The supervisor](study.py) replays all eight TimedState, eight LaunchFootprint
   and 16 NaturalState observations with six external pins. It requires every
   inner check and natural outer receipt. It uses only NaturalState binaries,
   one independent control and one alternative for each of 8,192 and 32,704
   prepared IDs. These are the first dictionary pair at each length, natural
   slots 0, 1, 8, 9 in that order. The controls retain the original right 8K
   and wrong 32K answers. All IDs, logical state digests, route markers, stops
   and scores must reproduce. Ordinary used cache lengths can differ from
   their reserved pitches.
2. At preflight the original ten-input and executable scan is wrapped by
   BoundedRoute's retained-descriptor lease. The stage, checkpoint, model
   geometry and sizes must agree. Before process creation, check AC power,
   swap-outs, pressure, host and KV quotas, then recheck lease, immutable
   request and current attempt. The hook consumes the one allowed attempt.
3. Only after the original wire observer has validated the exact READY frame
   does the hook read `footprint` for this still-live child, repeat the host
   checks and revalidate the same descriptors. Refuse GO on any conflict,
   missing telemetry, cancellation, lost sampler, wrong child or stale
   observation. Each sample may be at most 500 ms old at its decision point.
   The socket writer is single-use. An attempted write with no recorded
   return is uncertain and terminal. There is never a second GO.
4. Through exit, keep the original sampler, 750 ms poll interval, 1.5 s
   coverage ceiling, process clocks and wait4. Also stop on the stricter
   host quota. Recheck the input and the complete build and model lease
   after return. Preserve power failures, extra swap-outs, coverage gaps,
   response errors, outer failures and any exceeded quota. No retry.

The external operator still owns authorization, fixed lane, namespace
protection and collection. A socket from this child and retained descriptor
identities establish the observed transaction under that contract. They
cannot prove the child's exact backing or atomically reserve free pages.
The checks can miss changes between samples. A process may also overrun
during cold initialization before READY.

## Byte accounting

| Input IDs | CLI pitch | CLI bytes | With 112.5 MiB protected chat | Minimum reported free pages | Largest READY estimate under the separate host cap |
|---:|---:|---:|---:|---:|---:|
| 8,192 | 9,728 | 448,266,240 | 566,231,040 | 34,560 | 12,318,670,848 |
| 32,704 | 33,792 | 1,557,135,360 | 1,675,100,160 | 102,240 | 11,209,801,728 |

* CLI pitch rounds the input plus 64 rows to 512 and adds 1,024. Each row
  costs 46,080 B. The separate chat allowance is 2,560 rows. Both count
  once against the inclusive 2,560 MiB KV quota.
* The two 16 KiB-rounded file mappings cost 8,307,916,800 B. This is a policy
  charge. File-backed pages may already appear in the live footprint
  estimate. The fresh child is still before KV creation. Use the larger of
  mapping charge and the READY estimate, then add physical CLI KV. Take
  the larger of that sum and the prior veto for the **same natural binary
  and length** across both documents and orders. Never add KV a second
  time to a historical high. Other binaries supply no process thresholds.
* The process estimate must be strictly below 12 GiB. This experiment also
  sets a separate 12 GiB inclusive quota for the child plus future chat KV.
  At 32K a READY estimate of 11,209,801,729 B therefore fails by one byte
  even if the process alone fits. A tested minimum below both cutoffs
  cannot certify a future maximum.
* On both checks require AC power, no new swap-out since the host baseline,
  `memory_pressure -Q` free percentage at least 32, and enough reported
  `vm_stat` free pages for the incremental KV plus chat. The percentage is
  only a pressure signal. No conversion to bytes is made. This free-page
  rule grants no credit for possibly reclaimable file cache. It can reject a
  workable request on a file-cached Mac. Other host use and foreground
  scratch remain unknown.

## Evidence and fallback interpretation

Preflight clocks are nanoseconds from collector entry at the gate. READY and
send clocks use the original monotonically timed launch origin. The original
`go_ns` remains the wire observer's call to send. `send_ns` and `sent_ns`
bracket the actual one-byte socket write. `added_go_wait_ns` is the extra
pre-write interval after the original GO timestamp. `ready_wait_ns` starts
at READY. Both are already charged in launch time and the original prepared
latency. Never add them again or subtract them for a speed claim. The child
clock still starts after GO. Launch, full observation, supervision and outer
return retain their [natural definitions](../ProjectNaturalState/README.md).
No ordering, ranking or release recommendation follows from these times.

A verified original is its own earlier request. A candidate rejection cannot
turn that prior result into a fallback for the failed request. Each group
reports untested, rejected, verified_wrong or verified_correct for each arm.
A wrong answer can match its controls perfectly. It receives no correctness
credit. `fallback_executed`, `fallback_authorized` and `adaptive_authority`
remain false and `selected` stays null. A complete result remains NotBounded.
Refusal or incomplete collection leaves the remaining slots untested.

## CPU reproduction

From the research root use Python 3.10+.

~~~sh
python3 -I -B -S Research/ProjectLiveBudget/test_budget.py -v
~~~

The ten tests use tiny disposable fixtures, fake sockets, fake OS readings
and the actual pinned registration, collector and replay functions. No child
process, native compilation, model, lock or connected service is needed.
Anomalies cover changed parents and state, missing chat headroom, a single
page or byte short, stale measurements, changed ownership, cancellation,
pressure, swapped counters, denied GO with unexpected delivery, an ambiguous
send, attempted retries and forged envelope or timestamp fields.

| File | SHA-256 |
|---|---|
| budget.py | 16c52086cca252514179ea35d547e4788c02c917f12ef69137d0d95aeb5c13f1 |
| study.py | 98acaa49959df85b39b5f41739d3332966f6dfb66f5619e87579052010f74ef3 |
| test_budget.py | cba7c76baca0ce9dbde154a585ca7ef7f6a70dbbeab736d363555002e2195597 |

## Coordinator-only procedure

Keep the exact previously reviewed NaturalState slot S. No new build.
Supply separately authenticated, absolute data directories and external
plan and evidence digests for all three parents. Use the same original
PB, tokenizer T, `OSCILLA_MODEL_DIR`, Python with tokenizers 0.22.2,
trusted exclusive lock and AC queue as NaturalState. Use a new private D
below .build and a separate new SEALED export. Keep all logs outside both.
If any parent is missing or adverse, hold the experiment.

~~~bash
set -eu
umask 077
R=Research/ProjectLiveBudget
export OS_CORE_QUEUE=1 OS_LOCAL_M5_QUEUE=1 OS_REQUIRE_POWER=1
P=(--timed "$TS" "$TPIN" "$TE" --footprint "$LF" "$FPIN" "$FE" --natural "$NS" "$NPIN" "$NE")
B=(--pbench "$PB" --slot "$S")
python3 -I -B -S Research/ProjectNaturalState/stage.py "$PB" "$S" --check
PIN=$(bash "$LOCK" "$PY" -I -B "$R/study.py" init "$D" "${P[@]}" "${B[@]}")
printf '%s\n' "$PIN" > "$D.pin"
live_budget_attempt() {
    local i=$1 rc
    if bash "$LOCK" "$PY" -I -B "$R/study.py" run "$D" "${P[@]}" "${B[@]}" --pin "$PIN" --index "$i"; then
        rc=0
    else
        rc=$?
    fi
    python3 -I -B -S "$R/study.py" outer "$D" --pin "$PIN" --index "$i" --code "$rc" || return 1
    return "$rc"
}
# Call once per approved index, 0 then 1 then 2 then 3. Inspect each status.
live_budget_attempt "$I"
"$PY" -I -B "$R/study.py" status "$D" "${P[@]}" --pin "$PIN" --tokenizer "$T"
~~~

Run the second pair only after the original short pair and its two wrapper
returns verify. All failures are terminal, including a wrapper failure before
a marker. Preserve torn files for investigation. Never invent a missing
outer return. Each process has the original 360 s deadline. The four-process
deadline sum excludes registration, preflight, postflight and replay.

~~~bash
"$PY" -I -B "$R/study.py" seal "$D" "${P[@]}" --pin "$PIN" --tokenizer "$T" --out "$SEALED" > "$D.summary"
# Retain the evidence digest externally as STAMP before replay.
"$PY" -I -B "$R/study.py" replay "$SEALED" "${P[@]}" --pin "$PIN" --tokenizer "$T" --evidence "$STAMP" > "$D.replayed"
cmp "$D.summary" "$D.replayed"
~~~

A stopped or incomplete seal and replay return 1 with the recorded report.
Retain that result. A malformed receipt requires review before export.
For catalog replay, call `study.py::replay(Path(root), pin, evidence,
timed, footprint, natural, Path(tokenizer))`, where each parent argument
is `(absolute_data_directory, plan_pin, evidence_pin)`.
