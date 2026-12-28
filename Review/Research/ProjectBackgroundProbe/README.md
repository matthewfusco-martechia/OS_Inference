# One authorized release with an independent chat

This optional 8,192-ID host exercises the [background release experiment](../ProjectBackgroundRelease/Release.swift) on the pinned combined reader. It uses the original Qwen3-14B synthetic fixture, the original checkpoint lease, one loaded model, an unbound serial reader and the ordinary 2,560 MiB KV limit. It makes no archive or live-inbox calls. Only the staged executable exposes this command.

## CPU preflight and staging

Use the registered combined source tree at 17f588fd5390862e688b91859d83eeaf2ef7096e. The preflight renders the host in memory, checks the original source inventory and stop-control pins, parses the build script without executing it and tests the synthetic accounting. It reads no model files.

~~~sh
D=Research/ProjectBackgroundProbe
C=../project-combined
SLOT=.build/background-probe-01
python3 -I -B -S "$D/test_probe.py" --combined "$C" -v
python3 -I -B -S "$D/stage.py" --combined "$C" --out "$SLOT"
python3 -I -B -S "$D/stage.py" --combined "$C" --out "$SLOT" --check
~~~

The slot must be new for staging. The expected SHA-256 of stage.json is
24b302b38d6179ca6f6be5cd3dd9114f5b1216d26d7fbaa17ee7cab02f13b186.
Keep the expected value independently. The same check works after compilation.

The stager uses the exact Release.swift renderer. It appends the isolated host and three pinned reply controls to the original CombinedContract.swift, switches only the combined entry call in Probe.swift and derives the isolated build from the original script. It does not edit the source checkout. Approval is provided by a single-purpose authority that forwards scope, directory, shards, validation, binding and revocation to the original CheckpointLease. Every command checks the original complete checkpoint fingerprint before opening the reader.

## Supervised build and capture

The operator supplies an already built XCODE tree with the combined pilot's pinned checkouts and Release products. Use the existing exclusive queue, both queue flags and an otherwise unused build slot. No package resolution is needed. The build checks the staged source inventory and both MLX dependency revisions. Its original dependency checks do not establish the provenance of compiled object bytes. The operator must preserve the approved products and pin the resulting binary separately.

~~~sh
bash "$LOCK" /bin/bash "$SLOT/build.sh" "$XCODE"
python3 -I -B -S "$D/stage.py" --combined "$C" --out "$SLOT" --check
~~~

For the independently registered collector, the only child argument vector is

~~~text
SLOT/project-probe FIXTURES 8192 background-release
~~~

Use the original prepared fixture root and approved model directory. Require OS_CORE_QUEUE=1, OS_LOCAL_M5_QUEUE=1, HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1, OSCILLA_MODEL_DIR and OS_PROJECT_COMBINED_ACK=1. Leave OS_RESEARCH_ARCHIVE and OS_PROBE_TIMING_ONLY absent. Preserve the device, sampling, power and swap guards. Use the [combined receipt protocol](../ProjectCombinedCheck/study.py). Success writes a single compact JSON object, a newline and the original ready line, then holds the reader until the collector returns ASCII x. Require clean exit. Capture and normalize the nested timestamp fields with the [live relative helper](../ProjectLiveCheck/contract.py).

## What to verify

The process starts with a deliberately denied foreign owner. Each turn has a 64-ID maximum and ends at the first natural stop. The host compares the full output including stop and active cache digest against the independently archived [natural controls](../../docs/prefill/project-cycle/evidence/stop-8192/registry.json), entries 03, 04 and 05. The active length is prompt length plus predictions minus one.

| Turn | Slot | Reused rows | Prefix used | KV held before, MiB | KV retained after, MiB |
|---|---:|---:|---:|---:|---:|
| A | 0 | 0 | 6,144 | 0 | 382.5 |
| B | 1 | 6,144 | 6,144 | 382.5 | 495 |
| Private chat | 2 | 0 | 0 | 495 | 517.5 |
| Same private chat again | 2 | 0 | 0 | 517.5 | 517.5 |
| A after release | 0 | 0 | 6,144 | 22.5 | 405 |

The second chat replaces the first while its old 22.5 MiB is still charged. All three slot digests and the occupancy remain identical. The earlier ticket must now fail before owner approval. The new ticket first encounters an explicit owner refusal, then receives approval. The successful release drops both background slots and their mapping. Its replay must fail. The empty-reader-only combined interruption path must reject the retained chat with zero callbacks. A final ordinary generation must re-create the original prefix without reusing a row. It must reproduce A while the independent chat digest stays intact.

The event records six all-slot audits, including expected absences, and two actual owner approval calls. All fields ending in _ns are absolute monotonic timestamps including token_times_ns. The interval from release_ns to released_ns covers the authorized release, host ledger update, stream synchronization and cache clear. The full interval from clock_ns to audited_ns includes the deliberate denials and audits. Turn end_ns includes that turn's own digest. The retained charge is the remaining slot's rounded reservation corroborated by the subsequent A allocation. The old chat's aggregate allocation described the earlier commit. These are KV ledger numbers. MLX peak counters and sampled process residency must be reported separately.

The [mock](mock.py) returns one synthetic relative-time object via mock() for offline negative tests. It must never be scored as an observation. This trial does not test independent submissions, interference from another owner, cancellation races, variable-length scheduling, sustained reuse, OS page reclamation or a latency target.
