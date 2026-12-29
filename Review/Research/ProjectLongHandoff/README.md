# 32K shared K32 handoff

This is a three-process **functional screen**. In each agent process one loaded
reader serves A, B, A, B on the same synthetic project. The last two requests
replace the agents' own committed tails. Each request gets a separate 160-ID
private chat. The reader charges the old and new agent state simultaneously,
checks every live and retired state, and refuses earlier private grants and
receipts.

The 16-command WarmKeys protocol ends each two-agent service after B. The
single reverse pair in SharedReceiver checks the opposite assignment.
SharedPacked uses a different execution identity and projection path. Here
the original, unpacked K32/V64 service must survive both replacements, a
cancelled in-flight chat and a later fresh grant. No prompt fixture or new
scoring rule is introduced.

## Required ancestry

* Replay the exact published 8K sustained screen, the 14-case SharedKeys
  screen, all five SharedReceiver cases, WarmKeys' single cancellation
  control and its same-binary 16-process screen. Verify the original G64
  warm control independently. WarmKeys must match the K32 fresh natural
  controls on all 40 jobs and 784 delivered IDs, with 112 separate preload
  IDs and no missed service window. The independent ProjectWarmAnswers
  replay must confirm all nine response fields. No prior launch latency
  or throughput qualifies this experiment.
* Include a separate sealed 32K SustainedLong G64 report with
  `--g64 DIR PLAN_SHA REGISTRY_SHA` whenever available before registration.
  Its pinned wrong A is retained as four incorrect attempts and one
  intentional cancellation among twenty attempts. The adapter requires
  its protocol, progress and resource checks to pass. If a G64 attempt
  is interrupted or exhibits a structural defect, **hold** until the
  common cause is investigated. Do not omit a known failure to proceed.
  With no G64 sustained receipt, `known_g64_control` is null. Report any
  later G64 result separately against its original registration.
* The new isolated executable must differ from all prerequisite binaries.
  No packed variant, archived KV, alternative prompts or persistent model
  state is allowed. The K32 execution profile and complete active digest
  checks apply to both resumed and direct paths. No inference should run
  unless the operator independently approves the source, build, sealed
  inputs, platform and exclusive powered lane.

## Screen and accounting

| Index | Service | Chat | Expected callbacks | Correct / attempted |
|---|---|---|---:|---:|
| 0 | A, B, A, B | Cancel the second chat at its fourth callback | 137 | 7 / 8 |
| 1 | Idle | Four direct private requests | 28 | 4 / 4 |
| 2 | A, B, A, B | Four independent sends during decode | 140 | 8 / 8 |

Each process first completes its own private preload and resets it to zero
retained state. All 21 preload IDs stay separate. Signals for the independent
producer occur at agent callbacks 8, 16, 16, 8. Trigger-to-visible time
includes sender delay. Idle starts at direct submission. Each B's enqueue
clock begins with its A. The same depth-one recheck, original first-digit
visibility, 626 creator and 41 receiver poll sequence, drain, veto, resume,
completion and terminal ACK checks apply. Require resumed answer production
on all eight agent turns. A pause with only a stop remaining fails.

The cancellation uses the receipt for the chat already delivering during B.
Require exactly the first four chat IDs, no commit gate, no slot 2, and
complete, correct A and B. The next two windows must grant independent
private service. Each completed agent must return the full 28-ID answer
including its natural stop. Each completed chat returns seven IDs.
The expected total of 305 callbacks includes the cancelled four. All 20
attempts and all three measured service windows enter the combined work
denominator, with 19 completed tasks expected. The loaded-only denominator
is the entire four-turn service clock, including audits between turns,
retirements and new grants. Process rates additionally charge startup,
preload, last audits and ACK. The clocks overlap, so independent task
durations are never summed to infer elapsed time.

| Window | Prior MiB | Agent required MiB | Nested required MiB | After retirement MiB |
|---|---:|---:|---:|---:|
| A | 0 | 1,662.5 | 1,567.5 | 1,543.75 |
| B | 1,543.75 | 1,781.25 | 1,686.25 | 1,662.5 |
| A replacement | 1,662.5 | 1,900 | 1,805 | 1,662.5 |
| B replacement | 1,662.5 | 1,900 | 1,805 | 1,662.5 |

One K32/V64 row costs 48,640 bytes. The 30,660 authorized IDs occupy
30,720 rows. An agent tail and the protected foreground reserve each
account for 2,560 rows. During a nested request the paused allocation
remains charged and chat actually uses 512 rows. Each served chat has
166 active rows. After private release, the final two branches contain
34,802 distinct active rows on 35,840 allocated rows. The 2,560 MiB KV
ceiling and the separate strict 12 GiB process checks remain unchanged.
These are accounting requirements, **not measured process peaks**.

`protocol_screen` requires valid transactions, continuation and resource
checks. `functional_screen` also requires all delivered results to be
correct. The cancelled attempt earns no success credit. Timing is
descriptive for four windows. No p95, release, dispatch, energy or
precision-speed comparison follows from this design. Repeated identical
questions do not test changed private suffixes. The checks establish
observed ownership and content at transaction boundaries. Actual physical
reclamation, erasure and the absence of transient pressure remain unproven.

## Offline checks

From the research root, these commands use the public 8K receipt, public
natural references and temporary synthetic 32K events. The optional
`--source` test compares staged sources in memory and needs the pinned
sibling trees. Neither command builds or runs an engine.

~~~sh
R=Research/ProjectLongHandoff
python3 -I -B -S "$R/test_study.py" -v
python3 -I -B -S "$R/test_study.py" --source -v
~~~

| Artifact | SHA-256 |
|---|---|
| stage.py | 47a64592c5a38ebfcdc3b8a6393cd31f4984b0e271c9d367ae033ea4a9f7a31b |
| study.py | 9a526925826d56635b3e655034a8536ce83d76266e1fbf9c1f0be63e463a43c2 |
| Generated inventory | 3fa61e94fd4a8bb7bbe31b46b15946d2cdd6b1252a8d471cf7d0e8b9e5994323 |
| Stage receipt | 6026e1671d8ccfef8f47cf8671c18e7c10f5fd357a4c31f6b6c82899748bde6f |

## Coordinator-only procedure

Use absolute paths to the original tokenizer environment, synthetic
fixtures, checkpoint and Release objects. Use fresh private OUT below
`.build`, D for work and SEALED for the public subset. Each triple is
the independently verified data directory, external plan pin and external
registry stamp. The same triples are mandatory throughout replay.

~~~bash
set -euo pipefail
umask 077
export OS_REQUIRE_POWER=1
R="$PWD/Research/ProjectLongHandoff"
T=("$PPY" -I -B "$R/study.py")
H=(--tokenizer "$TOKENIZER"
   --parent "$PWD/docs/prefill/project-cycle2/evidence/sharedk32-32704-01/data"
   fa760845b26f0cd2973295c24fe7affea58c45d1d073fe5d5b90bcf7ebfca847
   595af0d00b5552ede24b4db76009ccb64a4af13a060f9d3a611d44ab698433e7
   --receiver "$RX" "$RP" "$RS"
   --control "$WK_CONTROL" "$CP" "$CS"
   --screen "$WK_SCREEN" "$SP" "$SS")
if [[ -n "${G64_DIR:-}" ]]; then
    H+=(--g64 "$G64_DIR" "$G64_PIN" "$G64_STAMP")
fi
"${T[@]}" parents "${H[@]}"

# After independent review of all prerequisites and release objects.
python3 -I -B -S "$R/stage.py" --out "$OUT"
bash "$LOCK" bash "$OUT/scripts/project/build.sh" "$XCODE" handoff veto
python3 -I -B -S "$R/stage.py" --out "$OUT" --check
B=(--native "$OUT" --binary "$OUT/.build/project/handoff/project-probe"
   --fixtures "$FIXTURES" --model "$MODEL")
bash "$LOCK" "${T[@]}" init "$D" "${H[@]}" "${B[@]}"
# Save the plan digest externally as PIN. Run I=0 first, then 1 and 2 individually.
bash "$LOCK" "${T[@]}" run "$D" --pin "$PIN" --index "$I" "${H[@]}" "${B[@]}"
"${T[@]}" partial "$D" --pin "$PIN" "${H[@]}"

# Only after all three valid receipts. Retain the registry digest externally as STAMP.
"${T[@]}" seal "$D" --pin "$PIN" --out "$SEALED" "${H[@]}"
"${T[@]}" replay "$SEALED" --pin "$PIN" --stamp "$STAMP" "${H[@]}"
~~~

Hold on any failed check, unsafe prefix, missed window, deferred attempt,
lost progress, unexpected refusal, authority error, sample gap, swap-out,
power loss or peak at or above the limit. Keep all attempts, including an
interrupted marker, in place. Never retry an index or export private stderr.
A complete receipt can record a final failed outcome. A seal alone grants
no success. The supervisor recomputes the source map and executable identity
around launches. Preserve independent build provenance as well.

Importable replay is
`replay(folder, pin, stamp, tokenizer, parent, receiver, control, screen, g64=None)`.
Each ancestry argument is a triple. Replay needs the approved tokenizer
and public evidence. It needs neither the native siblings nor the device.
