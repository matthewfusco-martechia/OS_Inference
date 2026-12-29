# Admission boundary observations

This pilot asks which memory charges can be seen together when a warm private chat interrupts a shared reader. A successful observation can expose double counting or an omitted reservation. It cannot certify an allocation ceiling or qualify an adaptive route.

## Registration

The first 8K preflight stopped before plan creation. Its file check saw two symbolic links where it expected regular shards. The 128K profile points to two identically named weight files in the adjacent aligned checkpoint. Registration accepts either two regular files or this exact pair of relative links. It compares both entry identities and resolved file stamps across the existing ten-file digest check. Mixed layouts, chains and aliased files fail. Only the ordered shard sizes enter the observation plan. The native probe and stored checkpoints are unchanged.

The trusted parent is `project-warm-interactive` at `a311ca24dce1a32eb735c7ffcaabb09661963a8d`. Its 41-file source inventory must hash to `24a4b527354420977908f0ac3ae8cda5b6aeb3d23b6709e45e6ce5b193c53c1c`. The isolated copy must hash to `2b16198b4953cb44f818685a1acc854c3991b2653fe6d40224d509629acf8508`. The [stager](stage.py) changes five files in that new copy and adds [one recorder](AdmissionProbe.swift.in). The C++ planner and Metal sources are unchanged. The generated build accepts only `admission warm`. Its entry point requires the registered synthetic arguments, the original lane flags and ACK, depth two, private warmup and the observation opt-in.

Each length gets a separate three-process registration. Start at 8,192. Hold the optional 32,704 panel until the first panel is complete, replayed and reviewed.

| Index | Sender | Intended observation |
|---|---|---|
| 0 | Private chat alone | Empty reader after the warm reset |
| 1 | Deadline 250 ms after A opens | Chat admission inside A's prefill |
| 2 | Signal at A's eighth callback | Chat after the native drain, before A resumes |

The [warm sender](../ProjectPathCheck/warm.py) and [collector](../ProjectPathCheck/sender_study.py) retain their existing controls, authorization checks, preloaded private chat, zero-retained reset, natural stops, active state, memory samples and final held-reader ACK. The runner sets `OS_PROJECT_ADMISSION_PROBE=1` only in the child. Registration binds the staged sources, binary, helper digests, ten lease hashes, fixtures, device and ordered model shard sizes. Keep the registration and seal hashes independently. The old 32K A answer is still incorrect. Exact reproduction must preserve that failure.

## Coordinator commands

Run from the project-cycle2 root. The CPU tests use public sealed controls, invented observations and in-memory source generation. The source check needs the trusted sibling checkout.

~~~bash
R=Research/ProjectAdmissionProbe
python3 -I -B -S "$R/test_probe.py" -v
~~~

For a supervised diagnostic use the existing [combined setup](../ProjectCombinedCheck/README.md) with its absolute LOCK, XCODE, M, T, F and PY. Use the approved Release objects and tokenizer environment. The following commands are for the exclusive queue owner.

~~~bash
export OS_CORE_QUEUE=1 OS_LOCAL_M5_QUEUE=1 OS_REQUIRE_POWER=1
S="$PWD/.build/admission-probe-01"
python3 -I -B -S "$R/stage.py" ../project-warm-interactive "$S"
bash "$LOCK" bash "$S/scripts/project/build.sh" "$XCODE" admission warm
P="$S/.build/project/admission/project-probe"
N=8192
D="$PWD/.build/admission-$N-01"
OUT="$PWD/.build/admission-$N-01-sealed"
bash "$LOCK" "$PY" -I -B "$R/study.py" init "$D" --n "$N" --profile observe \
    --native "$S" --binary "$P" --tokenizer "$T" --model "$M" --fixtures "$F"
~~~

Keep the printed PIN outside D. Launch each index once in order. Interruptions or failures remain in the original attempt. The partial command reports completed rows only.

~~~bash
for i in 0 1 2; do
    bash "$LOCK" "$PY" -I -B "$R/study.py" run "$D" --index "$i" --pin "$PIN" \
        --native "$S" --binary "$P" --tokenizer "$T" --model "$M" --fixtures "$F" || break
done
"$PY" -I -B "$R/study.py" partial "$D" --pin "$PIN" --tokenizer "$T"
"$PY" -I -B "$R/study.py" seal "$D" "$OUT" --pin "$PIN" --tokenizer "$T"
~~~

Retain the printed STAMP independently. Full replay is authoritative. The second command independently checks the new rows against the registered files and pinned natural controls without a tokenizer. It does not redo device sampling or answer scoring.

~~~bash
"$PY" -I -B "$R/study.py" replay "$OUT" --stamp "$STAMP" --tokenizer "$T"
python3 -I -B -S "$R/check.py" "$OUT" --pin "$PIN" --stamp "$STAMP"
~~~

## Interpretation and stop rules

The stdout object, ready/x handshake and final revocation stay intact. The single post-ACK `PROJECT_WARM` record gains `metrics`. The recorder brackets the three sequential MLX reads with uptime nanoseconds. The existing collector converts these to nanoseconds from launch. No extra synchronization, cache clearing, reset or token callbacks occur. The counters and timestamps add work in the measured intervals, so this pilot makes no speed or p95 claim.

* Admission samples capture the actual inputs and result of `osc_project_budget` before any new project mapping or tail. Token preparation can already own memory. The physical reservation includes the published prefix, retained private tails and paused work exactly once. A foreground request spends the reserved capacity. The 2,560 MiB ledger charges 46,080 bytes per KV row and a 112.5 MiB future chat reserve on background admissions.
* Return samples follow inbox release, before each original return timestamp. A nested interruption adds one sample after the existing GPU synchronization and before the parent's resume timestamp. Expect 2 readings alone, 7 nested, 6 for a late direct fallback. A missed route remains visible. A different parent or phase cannot count as the intended observation.
* Compare MLX active bytes after the run to the warm baseline. Private tails alone predict an increase of 23,592,960 bytes for direct chat or 259,522,560 bytes with both agents. Any difference is a diagnostic discrepancy. `peak_rise_across_chat_bytes` is the growth in the cumulative high-water mark between chat admission and return. A flat high-water mark can hide allocations below a prior peak.
* Compare raw shard lengths with their 16 KiB page-rounded mappings. Mapped spans, allocated KV, MLX active and cached bytes, sampled residency, lifetime RSS and lifetime physical footprint overlap. Never sum them as disjoint charges. Driver memory, aliasing, pool ownership and worst-case transient growth remain unresolved. The library must continue to reject an unknown scratch bound.

Stop on lease, source, guard, ID, cache digest, timer, admission or receipt mismatch. Keep all failures. Under the normal AC and exclusive lock checks, a swap, missed sample, sampled peak or lifetime RSS/footprint of at least 12 GiB blocks a clean observation. The collector holds further launches after a recorded safety failure. Incomplete coverage, unexpected private deltas or a missed target boundary also block `clean_observation`. Even a clean panel leaves `eligible=false`, `release_qualified=false` and `allocation_bound_bytes=null`. These are observations on a fixed synthetic session. They do not establish a physical cap for other routes, edited projects, cancellation, hostile inputs or concurrent devices.
