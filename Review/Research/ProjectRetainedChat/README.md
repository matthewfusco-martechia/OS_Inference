# Interrupt a second project read while retaining private chat

This isolated test extends the [background-release probe](../ProjectBackgroundProbe/README.md) for one 8,192-ID synthetic project. Each process opens one model, one authenticated lease and one serial reader. It completes A and B, retains a private chat, releases both completed background branches and their mapping, then starts a second pair. The specialized first-read path still requires an empty session. The new entry accepts only the state following an authorized release.

## Safety boundaries

* The release creates a single-use permit under the reader lock. It carries no token IDs or cache buffers. A change to either the mapping or any slot invalidates it, including a byte-identical replacement. It is bound to this reader, the released pair, its grant and the current epoch. A foreign scope, stale batch, old request IDs, changed prior digest or denied next request cannot start work.
* The trusted host verifies the exact A and chat prompts, owner and checkpoint. It serializes the entire call and authorizes one subsequent batch with distinct request IDs. After acceptance the reader consumes the permit before any work callback. A cancelled start cannot replay it. The user-facing app, live inbox and ordinary reader are unchanged.
* The original synchronized first-layer boundary and the original drained decode boundary remain intact. No callback runs a second decoder on an active native stack. The new child uses its own private cache. It cannot read or publish any project rows.
* Only an observed local child cancellation can return to A on the unchanged old epoch. Other errors unwind the call. The parent checks its own cancellation after the child returns and before resuming. A completed child stays committed even if the parent aborts.

## Offline checks

Start in project-cycle2 with C pointing at the unmodified combined checkout. The Python tests compose sources in memory, compare the ledger with the separate combined design, check all four synthetic receipts and verify the fixture extracts the actual release, admission and service methods.

~~~sh
D=Research/ProjectRetainedChat
C=../project-combined
python3 -I -B -S "$D/test_retained.py" --combined "$C" -v
~~~

The operator can also run the extracted Swift fixture on macOS. It substitutes inert slot payloads, a test authority, callbacks and a no-op stream. It checks cross-reader misuse, a stale grant, replacement of the mapping, occupied slots and equal previous chat contents, replay after early cancellation, revocation during approval and the two independent cancellation outcomes.

~~~sh
set -o pipefail
python3 -I -B -S "$D/fixture.py" --combined "$C" | \
  swift -swift-version 5 -package-name BaselineBench \
    -module-cache-path "$PWD/.build/retained-module-cache" \
    -DOS_PROJECT_COMBINED -DOS_PROJECT_BACKGROUND_RELEASE -DOS_PROJECT_RETAINED_CHAT -
~~~

The expected message is "retained guard fixture passed". These checks do not run native inference.

## Isolated stage and operator build

Use a new slot, the original exclusive queue and the same approved Release products as the background probe. The [stager](stage.py) checks the parent stage and full original source inventory before deriving the new reader, entry, host and build flag. The expected SHA-256 of stage.json is 2cb44321e6ac441625f90bae527850910de90b6d643f5bc3d6368c55a3c00005.

~~~sh
SLOT=.build/retained-chat-01
python3 -I -B -S "$D/stage.py" --combined "$C" --out "$SLOT"
python3 -I -B -S "$D/stage.py" --combined "$C" --out "$SLOT" --check
bash "$LOCK" /bin/bash "$SLOT/build.sh" "$XCODE"
python3 -I -B -S "$D/stage.py" --combined "$C" --out "$SLOT" --check
~~~

The independent collector must pin the resulting binary and use the original queue, fixture, AC, checkpoint, offline, sampling and swap guards. Its child argument vector is SLOT/project-probe FIXTURES 8192 retained-chat MODE. Use one process per registered mode. Require OS_PROJECT_COMBINED_ACK=1, OS_CORE_QUEUE=1, OS_LOCAL_M5_QUEUE=1, HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1 and OSCILLA_MODEL_DIR. Keep OS_RESEARCH_ARCHIVE and OS_PROBE_TIMING_ONLY absent. Collect one compact JSON event, the ready line and the final x acknowledgement under the same protocol as the background probe.

## Controls and evidence

The old private turn uses all 64 IDs of [stop-8192 control 02](../../docs/prefill/project-cycle/evidence/stop-8192/02.json), including the continuation after the first stop. Its 191 active rows distinguish it from the natural 7-ID replacement with 134 active rows, even though both occupy 512 rows. A, B and the replacement use the natural [03–05 controls](../../docs/prefill/project-cycle/evidence/stop-8192/registry.json). Committed answers must match the complete reference IDs and active cache digests. The forced continuation is a state marker and receives no answer credit.

| Mode | Offer | Expected outcome |
|---|---|---|
| layer | First synchronized layer | New chat commits, then A and B finish |
| decode | After A ID 8 has drained | New chat commits, A resumes and B finishes |
| cancel-chat | Same decode boundary | Replacement stops after ID 4, old chat survives, A resumes and B finishes |
| cancel-agent | Same decode boundary | Replacement commits, A aborts before ID 9, no new mapping or B |

Events list turns in start order. Every timestamp ending in _ns, including each token time, is absolute monotonic time. The child starts at offer_ns. resume_ns is null when A is cancelled. Cancelled turns report only their delivered prefix, timing and original admission. No successful cache digest, active rows or committed bytes are attributed to a cancelled request. Five all-slot audits and corresponding held byte counts distinguish initial state, release, denials, interruption and final state. [mock.py](mock.py) provides synthetic relative clocks for offline checker tests.

**KV accounting.** The existing 2,560 MiB ceiling remains in effect. A charges 270 MiB for a new mapping and the greater of the 90 MiB creation chunk and 112.5 MiB private tail. With the old 22.5 MiB chat and the 112.5 MiB reserve the request is 517.5 MiB. The nested replacement charges the entire paused 382.5 MiB plus both private chat allocations, totaling 427.5 MiB. Only after commitment does the old allocation leave the ledger. B requests 630 MiB including the reserve. A complete pair with chat retains 517.5 MiB. Even a theoretical full 112.5 MiB foreground reservation replacing an equally large prior chat would bound A and the nested request at 607.5 MiB and B at 720 MiB. The trial only admits the registered 128-ID chat.

The test cannot establish process peak, OS page reclamation, latency under external arrivals, live-inbox behavior or correctness beyond this control. It uses no 32K commands. Keep all device outcomes separate from CPU fixtures.
