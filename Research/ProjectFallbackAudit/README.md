# Empty-archive cutover check

**Question.** Does an explicitly authorized synthetic restore against a new empty private directory recompute the complete 8,192-token baseline, reproducing a separate fresh run and the published baseline? This source-only check has no new device result. No latency, persistence, general fallback or release claim follows from it.

## Evidence and route

The [v9 fresh control](../../Review/docs/prefill/project-cycle/evidence/v9-8192/8192-controls/results.jsonl) at index 0 and [v9 project creation](../../Review/docs/prefill/project-cycle/evidence/v9-8192/8192-agents/results.jsonl) at index 4 have identical baseline prompt identity, all 64 forced predictions and the active digest. The [verified registration](../../Review/docs/prefill/project-cycle/evidence/v9.verified.json) ties their phase plans to the original ten-input lease. The [v9 report](../../Review/docs/prefill/project-cycle/evidence/v9-8192/project.json) records a visible exact baseline, all four fields correct and no foreign synthetic ticket in the complete output. It is a diagnostic subset. The older v7 absence test uses agent A, a different prompt. V9's successful restart loads real rows, so neither serves as the empty-directory observation.

The new test requires both processes on one independently registered **serial** probe build. [Probe.swift](../ProjectSession/Probe.swift) uses PromptReader for `fresh` and ProjectReader with a checkpoint lease for `restored`. A truly empty, pre-existing 0700 directory lacks the writer entry required by [ArchiveIO.cpp](../ProjectSession/ArchiveIO.cpp) for read-only setup. This prevents opening a prefix payload. [AppleArchive.swift](../ProjectSession/AppleArchive.swift) reports unavailability. The serial host rechecks the lease, resets the reader and computes from zero. It must emit `fallback`, reason `archive unavailable or rejected`, and no read or write byte fields. It must never report a successful restore or a compatible record miss. A newly created resident prefix of 6,144 rows is expected. It carries **zero** retrieved rows.

| Requirement | Fresh | Empty restore |
|---|---:|---:|
| Original IDs processed | 8,192 | 8,192 |
| Restored or reused | 0 | 0 |
| Active rows and bytes | 8,255 / 380,390,400 | 8,255 / 380,390,400 |
| Allocated rows and bytes | 9,728 / 448,266,240 | 8,704 / 401,080,320 |
| Shared and private active rows | Single buffer | 6,144 + 2,111 |

[ActiveAudit.swift](../ProjectSession/ActiveAudit.swift) and [ProjectReader.swift](../../Apps/BaselineBench/Sources/OscillaSessionKit/ProjectReader.swift) hash active data in corresponding plane and head order, ignoring unused pitch. Active state consumes the prompt and the first 63 generated IDs. The exact digest is `e938a029bcac7bae2f9808e5c586fbab5468f00e8993485c6f5bffa1e0e2f2ab`. Stop IDs occur at one-based positions 28 and 30. All 36 predictions after the first stop remain required. The serial research host has a 6 GiB experimental KV limit. This check cannot validate the ordinary service budget.

## Operator contract

The checker has no launcher. An independent operator supplies approval, isolation, source and build provenance, an exclusive run, private storage, and a separately retained plan pin. Do not create any device work from the CPU fixture.

1. Require the [serial build recipe](../../scripts/project/build.sh) with its probe-only definitions, the registered dependency revisions and fresh provenance of all six native objects, 20 Release objects and executable. Capture the original native and kernel inventories with `sources()` before and after. The current headers include the project APIs and the serial recipe appends the audit extension to its private PromptReader copy. A missing object, compiler failure, incompatible API or changed source requires a hold and independent review. Do not substitute another checkout, transform, unpinned object, or previous binary.
2. Authenticate the ten existing checkpoint inputs and executable with [registration.py](../../scripts/project/registration.py) `inspect`. Recheck the fixture manifest and baseline file against the pinned bytes. Supply the registration dict, the SHA-256 of the sanitized build receipt and the collector source SHA-256 to `plan`. Store the compact sorted plan with final LF, keeping its digest externally. The original registration's driver field belongs to the historical campaign. The cutover collector has a separate digest.
3. Use new processes, in order, passing the fixture directory before each registered argument vector. The tails are `8192 fresh cutover-00 baseline` and `8192 restored cutover-01 baseline`. Keep full auditing enabled. Preserve ordinary lease, queue and model guards with no variant flags. Do not use the normal campaign's successful-restart schedule for this deliberate miss.
4. The first process receives no archive setting and no stdin material. Only the second uses `OS_RESEARCH_ARCHIVE` pointing to a new private, owned real directory in a trusted location, mode 0700. No symlinks, other writers or pre-created files. Send exactly 32 ephemeral experiment bytes through the existing private channel. Never persist or log that material. Verify the same directory and owner, including emptiness, before and after. Missing archive counters and those observations together support zero payload transfer on this empty-directory path. They cannot prove absence of all filesystem activity or exclude an untrusted concurrent writer.
5. Recheck the live registration before and after each process. Require one complete stdout JSON line and empty stderr on success. Store one path-free JSONL envelope locally per attempted index. Retain a failed preflight, launch, cancellation, timeout, extra output or partial attempt as a terminal failure. Never substitute a retry or launch after the first failure. Keep a separate start record if the collector can be interrupted. Reconcile an abandoned start as an interruption before replay.

The collector can import [check.py](check.py) directly to register the plan and replay each prefix.

```python
import runpy
api = runpy.run_path("Research/ProjectFallbackAudit/check.py")
p = api["plan"](registration, build_sha256, collector_sha256)
pin = api["digest"](api["encode"](p))
result = api["review"](p, rows, pin)
```

Each envelope has exactly these fields.

| Field | Meaning |
|---|---|
| `index`, `pin`, `command` | Zero-based index, external plan hash and its argument vector, excluding executable and fixture directory |
| `approved`, `launched` | Explicit synthetic approval and actual process launch, both booleans |
| `status`, `exit_code`, `stderr_empty` | Success requires `ok`, integer 0, true. Other statuses are `denied`, `preflight`, `launch`, `timeout`, `exit`, `output`, `postflight`, `interrupted` |
| `before`, `after` | Both session-registration SHA-256 checks over canonical JSON plus LF |
| `start_ns`, `end_ns` | Strictly separate process intervals, same monotonic origin as original Swift `entry_ns` and `clock_ns` |
| `stdin_bytes`, `archive` | Fresh 0 and null. Restore 32 and exactly four true booleans named `private`, `empty_before`, `empty_after`, `same_dir` |
| `event` | Original parsed stdout object, with clocks unchanged. Never put stderr, paths, other text or payloads in this record |

For a failed attempt supply all fields, using null for unavailable measurements or event. Preserve the approved and launched booleans. The audit checks the exact new plan and both process identities. Offline replay uses [verify.py](../../scripts/project/verify.py) reuse semantics and stop set. It accepts the fixed v9 quality only on identical visible IDs and requires the whole pinned sequence for the post-stop safety comparison. It requires no tokenizer. Divergent output is held for separate diagnosis with the original scorer. Matching two new, equally wrong records never counts as success.

## Replay and disposition

```sh
D=Research/ProjectFallbackAudit
python3 -I -B -S "$D/test_check.py" -v
python3 -I -B -S "$D/check.py" "$PLAN" "$ROWS_JSONL" --pin "$PIN"
```

Tests use synthetic wrappers and the public controls only. No compilation, device run, private directory or model is needed. The checker emits counts, status and fixed failure codes. A valid prefix returns `incomplete` and the next index. A rejected record returns `failed`, the first failure and no next index. Only `verified` with two accepted records exits zero. A bad plan or malformed input is an error. Stop and preserve the original attempt. Individual matching counts describe checks reached before a failure and cannot override it.

Only the aggregate is suitable for publication. Preserve the plan, external pins and original path-free records locally for independent replay. Approval, execution and directory observations are collector attestations. Offline replay cannot establish these facts independently or cover damaged archives, authentication failures, foreign owners, positive reuse, natural-stop generation or deletion.
