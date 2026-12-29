# Physical K32/V64 cache inventory

A separate observation build executes five previously scored 32,704-ID synthetic jobs from the [shared-key smoke](../ProjectSharedKeysCheck/README.md). It preserves the single serial reader, 2,560 MiB KV ceiling, 118.75 MiB foreground reserve, original C++ decision and native checks. Collection requires the completed, independently pinned 14-process shared-key parent.

## Observation contract

The [stager](stage.py) requires the exact combined sources at 17f588fd5390862e688b91859d83eeaf2ef7096e and the exact [K32 staging result](../ProjectSharedKeys/stage.py). It changes three generated files in a fresh private slot. The build enables OS_PROJECT_WIDTH_INVENTORY. The host requires the matching environment switch, an authorized command, the original owner and checkpoint lease, the power guard and the final handshake. The supervisor adds the switch to its scrubbed child environment.

The [Swift observer](Inventory.swift.in) takes three kinds of snapshots.

- Admission captures the actual input, output and Boolean return from the single existing C++ budget call, including a failed admission. It also inspects surviving bindings.
- Immediately before decode it records the existing tail buffer descriptors and any just-sealed prefix. At this point the prompt has been evaluated. A sealed prefix can still await publication.
- On publication it checks the original spans against the committed branch, after the ordinary digest, authorization and cancellation checkpoints. The last publication snapshot precedes the deliberate post-audit revocation.

Each full binding has 40 layers, eight KV heads and six planes per layer. Per-head byte widths of 64, 8, 8, 64, 4 and 4 give 48,640 bytes per physical row. The observer checks public page alignment and contiguity, private shapes, strides, scalar types and extents. It rejects overlaps of inspected ranges or movement of live bindings between snapshots. Local allocation numbers identify attempts and slots. A cancelled, unpublished allocation may be reused by the allocator after its lifetime ends. The receipt contains counts, per-binding widths and sizes. Addresses, plane contents and private prompts are excluded.

At the first eligible layer poll, A still owes its entire extra reservation. The observer inspects only the incoming K/V planes already evaluated and synchronized at that poll. After block L, L+1 layers have incoming K/V. The public candidate is unsealed. Its native mapping size and physical pitch are known but zero planes of that mapping are inspected. The three chat snapshots repeat the same pause with identical timestamps. **Count the flight reservation once.** It includes the candidate and the larger of the temporary chunk and future tail. The nested child spends the existing foreground reserve.

The first ordinary event carries one additional inventory object. The collector translates its monotonic timestamps to process offsets using the same origin as all other clocks. It strips that object on a copy before applying the original service checker. The normal ready/x handshake and process sampling remain intact.

## CPU expectations

| Job | Parent index | Natural service | Final stored rows | Final active rows | Max accepted KV MiB |
| --- | ---: | --- | ---: | ---: | ---: |
| 0 | 3 | A alone | 32,768 | 32,731 | 1,638.75 |
| 1 | 4 | B alone | 32,768 | 32,731 | 1,638.75 |
| 2 | 5 | Private 160-ID ticket alone | 512 | 166 | 23.75 |
| 3 | 8 | Shared A, nested ticket, cancelled B then retry | 36,352 | 34,968 | 1,805 |
| 4 | 12 | Private A, nested ticket, deferred B then owner release and retry | 33,280 | 32,897 | 1,662.5 |

Both loaded jobs use the original 250 ms synthetic arrival. The shared job requires 30,660 authorized public IDs in fifteen 2,044-row chunks. The mapping has 30,720 physical rows and each private agent tail costs 2,560 rows. Active public rows count once. A and B each emit 28 IDs and the ticket emits seven, including the stop. The last prediction has no KV row. The ticket shares no history.

The shared retry must follow four cancelled receiver callbacks with unchanged A and ticket digests and no B publication. The original post-audit check rejects three revoked operations and records one removal. In the private comparison B first requires **3,182.5 MiB**, above the ceiling. The denial must produce zero callbacks and change no slot. The owner then releases A, retaining the ticket. The last row therefore has fewer live sessions. That difference cannot be credited as a memory saving.

An accepted panel has eleven admission attempts, thirty snapshots, nine completed turns with 189 predictions, four separately cancelled callbacks and six loaded active-cache comparisons covering 126 predictions. All observed answers must match their fresh same-build and sealed parent natural controls through stop. The task, visible-text, foreign-token and active-digest checks still apply.

## CPU checks

Run from the research root. These commands need no weights or Swift build.

~~~bash
R=Research/ProjectWidthInventory
python3 -I -B -S "$R/test_study.py"
python3 -I -B -S "$R/check_native.py" --engine "$PWD/Sources/OscillaEngine"
~~~

The first command tests mutations with a stub tokenizer and scorer and sealed public clock shapes from c-smoke-32704-01. It covers accounting, reported extents, paused layers and clocks, cancellation, deferral, foreign output, parent and chain binding, and failure sealing. It cannot inspect native addresses. The C++17 check requires a compiler and the [width planner](../ProjectWidthAdmission/README.md) dependencies. It compiles portable CPU fixtures in a temporary subfolder. A scratch copy changes only the two natural agent counts from 17 and 31 to 28 and 28. The budget and planner remain byte-identical to the prior CPU check. All eleven decisions and five pairs of retained and active counts must agree. The eleven selected vectors hash to 971fddc42b7d79fd9e5f4e05dfac13eb97622355f4b02e29184a2400de086554.

Add --combined for the source-only staging test. Add --tokenizer with the parent’s local tokenizers 0.22.2 environment for full scoring and synthetic parent replay. Neither option launches a native job.

~~~bash
COMBINED="$PWD/../project-combined"
"$PYTHON" -I -B "$R/test_study.py" --combined "$COMBINED" --tokenizer "$TOKENIZER"
~~~

## Supervised collection

Supply an absolute fresh SLOT below a private .build directory, the pinned Release objects in XCODE, original 22 synthetic inputs, checkpoint, exclusive AC queue and new destinations. The generated source manifest digest must be c9ca1969b9c8c70b0104e1b07b471cd55cbfc45ce4ece1cfe03fccbc7f097ab5 before and after the build.

~~~bash
set -eu
python3 -I -B -S "$R/stage.py" --combined "$COMBINED" --out "$SLOT"
bash "$LOCK" /bin/bash "$SLOT/build.sh" "$XCODE"
python3 -I -B -S "$R/stage.py" --combined "$COMBINED" --out "$SLOT" --check
~~~

Use the original sealed SharedKeysCheck data directory without catalog sidecars. Keep both external parent digests. Supply new RUN and DATA locations with existing private parents. Retain the printed PIN outside RUN before launching any job.

~~~bash
inventory_live() {
  bash "$LOCK" "$PYTHON" -I -B "$R/study.py" "$@" \
    --tokenizer "$TOKENIZER" --parent "$PARENT_DATA" "$PARENT_PIN" "$PARENT_STAMP" \
    --native "$COMBINED" --fixtures "$FIXTURES" --model "$OSCILLA_MODEL_DIR" \
    --binary "$SLOT/project-probe"
}
inventory_offline() {
  "$PYTHON" -I -B "$R/study.py" "$@" --tokenizer "$TOKENIZER" \
    --parent "$PARENT_DATA" "$PARENT_PIN" "$PARENT_STAMP" --pin "$PIN"
}
inventory_live init "$RUN" > "$RUN.pin"
PIN=$(cat "$RUN.pin")

# One unspent index at a time, 0, 1, 2, 3, 4 in order.
inventory_live step "$RUN" --pin "$PIN" --index "$I" > "$RUN.$I.report"
inventory_offline partial "$RUN"

# Only after all five jobs or a terminal failure.
inventory_offline seal "$RUN" --out "$DATA" > "$RUN.sealed"
STAMP=$("$PYTHON" -I -B -S -c 'import json,sys;print(json.load(open(sys.argv[1]))["stamp"])' "$RUN.sealed")
inventory_offline replay "$DATA" --stamp "$STAMP"
~~~

Each step consumes its index before the supervised capture. Never repeat a spent index. A wrong natural control, denial boundary, callback, cache, inventory, command, power source, swap-out change, missed poll, sample at or above 12 GiB or a sampling gap over 1.5 seconds stops continuation. Original process checks also apply. Terminal failures can be sealed for review. Clean partial prefixes cannot.

## Replay and limits

Keep this directory, the [receiver adapter](../ProjectSharedReceiverCheck/README.md), [parent and its replay dependencies](../ProjectSharedKeysCheck/README.md), ProjectSharedKeys and its generator dependencies, the reviewed local tokenizer and both sealed evidence directories. Replay has no native checkout, binary or weight dependency.

~~~python
import runpy
m = runpy.run_path("Research/ProjectWidthInventory/study.py")
r = m["replay"](data, pin, stamp, tokenizer, (parent_data, parent_pin, parent_stamp))
ok = all(r[k] for k in ("complete", "controls_verified", "contract_verified",
                        "inventory_verified")) and not r["failures"]
~~~

Keep both plan digests and both evidence stamps independently of the data. The child registration also carries collector, generator, stage, adapter, checker, CPU witness, admission and ledger digests. Replays reject unrelated extras, duplicate sample or callback sequences and parent drift. Trust still rests on the supervised build and producer.

The table describes KV bytes implied by reviewed descriptors and reservations. Virtual spans can have unobserved backing aliases. The probe cannot infer physical residency, allocator release, page sharing, all transient allocations or free device capacity. It cannot check unmaterialized layers or open an unsealed mapping. Metadata collection and no-copy access can affect timing. The routes also differ in cancellation and release. This has no latency gate or dispatch authorization. The whole-device bound remains unknown.
