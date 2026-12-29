# Sustained private chat at 32K

This is an isolated G64 protocol check derived from [the 8K host](../ProjectSustainedChat/README.md).
The question is whether an immutable public prefix can serve repeated A/B/A/B jobs on one
reader while a private ticket interrupts each job, is retired, and receives a fresh grant.
Each of the three processes has its own loaded reader. The four windows within each
process use that same reader. The answers, grant scheme, thread and device-lane behavior,
natural stop, 64-ID ceiling and workload order are fixed.

**The existing G64 A control is incorrect.** A strict reproduction cannot pass the
all-correct gate. Do not describe protocol success as a quality improvement, or
use a K32 answer, state or memory estimate in its place. This test provides no
p95 result or release permission.

## Evidence and scope

Every study command independently replays [the sealed 8K parent](../../docs/prefill/project-cycle2/evidence/sustained-8192-01/data)
with its original checker, verifies its functional and first-visible-callback gates and
requires that its last process finished before the new measurements.
Child and parent must have the same checkpoint, asset identities, host and shared
collector settings, and distinct binaries. The existing 32K natural controls from
[stop-32704](../../docs/prefill/project-cycle/evidence/stop-32704) records 03–05 pin
every served ID, first response digit, active length and active cache digest. The frozen
caller assigns each agent its own authorized slot. Neither agent can read the other's
private history. The test checks committed digests, grant epochs, stale senders,
duplicate retirement, wrong-owner challenges and unchanged unrelated state. It cannot
establish erasure of freed storage or confidentiality outside these synthetic controls.

The stager verifies project-before-commit at a61274113d180e1e5567b6edd9ad4be4ddcefcc8
and the exact 8K overlay before changing four anchors. It restricts the command label
and size to 32704, reports that size, requires 21 A callbacks and 28 B callbacks,
and retires only an unshared 166-row private branch of pitch 512. The 160-ID
private question emits seven IDs on success. No changes to the model, cache math,
scheduling, shutdown, training inputs or reader authority are made.

| Component | SHA-256 |
|---|---|
| 8K generated source | 0645178e3cd275335f8b8fb896e2cc992de248b2ff52cbdbea87b675026f4d1f |
| 32K generated source | 915f8ddebb9c301f9eba09554828180755e318759b9ac8d08a0120e9c44f55fd |
| stage.py | 510db3995d590180b223a6fac58a3a9ccb0e70258d90911c3ab286493a2c1046 |
| study.py | 9ffefd8ca38114d789c5a1b9de26536d29770d8f2346d9a7df73751669df9e46 |

## Accounting

Public reuse is exactly 30,660 IDs. The public allocation includes 30,720 rows.
Each old or new agent tail costs 2,560 rows, each private turn 512. One G64
row across 40 layers is 46,080 bytes. Background admission includes a protected
2,560-row reserve. A nested chat is charged alongside the paused job. The next
agent cannot spend an old tail before its own replacement commits.

| Window | Prior allocated MiB | Agent required MiB | Nested chat required MiB | After retirement MiB |
|---|---:|---:|---:|---:|
| A | 0 | 1,575 | 1,485 | 1,462.5 |
| B | 1,462.5 | 1,687.5 | 1,597.5 | 1,575 |
| A replacement | 1,575 | 1,800 | 1,710 | 1,575 |
| B replacement | 1,575 | 1,800 | 1,710 | 1,575 |

The 2,560 MiB KV ceiling is independent of process memory. The two final
branches contain 34,795 distinct active rows on 35,840 allocated rows. These
figures make no prediction about MLX scratch, resident peak or delayed release.

The physical schedule is cancel, idle, loaded. The cancel arm revokes delivery
of the second chat after exactly four callbacks through the original receipt, with
no gate or published chat slot. In both agent arms an independent sender is
signaled at callbacks 8, 16, 16, 8. The verifier checks 626 prefill and drain
polls on the creator and 41 on each reuse, the depth-one command ledger,
continuation, original send clock and each transaction. B's time starts at its
A window. Each chat's scheduled wait starts at the signal, including sender
delay. Idle begins at direct submission. A terminal-only resume cannot qualify
as continued answer generation. The process sampler retains the parent ACK.

If all windows match, expect 123, 28 and 126 callbacks respectively. These
are protocol expectations. The cancellation, idle and loaded arms then
produce 5/8, 4/4 and 6/8 correct tasks. The remaining attempts are four
wrong A answers and one intentional cancellation. The loaded rate is six
correct answers divided by the entire loaded service interval. All 20 attempts
and all elapsed windows enter the combined diagnostic. The additional full
process rate includes model loading, private warmup, final audits and ACK.
Warmups earn no successful tasks. No credit is assigned to truncated, refused,
incorrect or cancelled work. Simultaneous chat and background intervals are
never added as though independent elapsed time.

`protocol_screen` denotes receipt, resource and continuation checks. The independent
`functional_screen` also requires correct answers. `descriptive_windows` compares the
four same-position observations only if protocol checks pass. `matched_windows`
stays null when the all-correct gate fails. The known A result remains visible
even if the four private waits are favorable.

## Offline verification

From the research root, the following exercises only public controls, synthetic
in-memory 32K records and disposable source files. The optional base path checks
native source composition without invoking a compiler. The synthetic records
reuse 8K clock patterns and exercise the *software* replay. They are never
measurement evidence or a substitute for trusted provenance.

~~~sh
R=Research/ProjectSustainedLong
python3 -I -B -S "$R/test_study.py"
python3 -I -B -S "$R/test_study.py" --base ../project-before-commit
~~~

## Operator-only procedure

Use absolute paths and new private OUT, D and SEALED directories. The coordinator
supplies the original tokenizer environment, lock, Xcode Release dependencies, fixture
directory F and local model. Do not substitute a staged 8K binary.

~~~bash
set -eu
umask 077
R=Research/ProjectSustainedLong
BASE="$PWD/../project-before-commit"
P8="$PWD/docs/prefill/project-cycle2/evidence/sustained-8192-01/data"
PIN8=7c76a181ae365c0ccdaf3c77421ed24846ca2c954f5ee3e6636d303766603e87
STAMP8=5671f7e9da8e0487b6b5370178d2e0d49d18b2b1a785afcc038b044d04331dc8
common=(--parent "$P8" "$PIN8" "$STAMP8" --tokenizer "$TOKENIZER")
python3 -I -B -S "$R/stage.py" --base "$BASE" --out "$OUT"
bash "$LOCK" bash "$OUT/scripts/project/build.sh" "$XCODE" sustained32 veto
python3 -I -B -S "$R/stage.py" --base "$BASE" --out "$OUT" --check
sustained_long_probe() {
    bash "$LOCK" "$PYTHON" -I -B "$R/study.py" "$@" "${common[@]}" \
        --base "$BASE" --native "$OUT" --model "$OSCILLA_MODEL_DIR" --fixtures "$F" \
        --binary "$OUT/.build/project/sustained32/project-probe"
}
sustained_long_probe init "$D" --n 32704 --profile screen > "$D.begin"
PIN=$(tail -1 "$D.begin")
# Run exactly one index, starting with I=0, and inspect each result before proceeding.
sustained_long_probe run "$D" --pin "$PIN" --index "$I"
"$PYTHON" -I -B "$R/study.py" partial "$D" "${common[@]}" --pin "$PIN"
# Only after all three valid receipts, indices 0, 1 and 2 in order.
"$PYTHON" -I -B "$R/study.py" seal "$D" "$SEALED" "${common[@]}" --pin "$PIN" > "$D.stamp"
"$PYTHON" -I -B "$R/study.py" replay "$SEALED" "${common[@]}" --stamp "$(cat "$D.stamp")"
~~~

Retain the plan and registry digests independently. Programmatic replay is
`replay(root, stamp, tokenizer, (parent_folder, PIN8, STAMP8))`. Before an
operator uses its result, compare the returned pin with the externally saved plan.
Stop on any mismatched identity, output, clock, branch or admission, lost progress,
missing observation, swap-out, altered power condition, unexpected rejection,
or sampled resident, MLX, RSS or footprint high water at or above 12 GiB.
The controller checks prior outcomes before the next capture. Preserve failed
attempts and never retry an index. A correct protocol result with the pinned wrong
A output is an expected quality failure. It permits no extrapolation to routine use.
