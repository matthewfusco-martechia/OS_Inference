# Can the 32K edited restore fit K32 and still protect a full chat?

**Stock would need 2,565 MiB, five MiB above the 2,560 MiB KV ceiling.** A smaller retained chat could bring that down to 2,555 MiB after independently verified retirement. There is a second approach that keeps every potential duplicate charged, fitting exactly at the ceiling. Both are CPU calculations. Neither grants permission to run.

## Reproduce

From the review root, use Python 3.10+ with the standard library.

~~~sh
D=Research/ProjectRestorePitch
python3 -I -B -S "$D/pitch.py" | cmp - "$D/report.json"
python3 -I -B -S "$D/test_pitch.py" -v
python3 -I -B -S "$D/test_pitch.py" --parent ../project-admission -v
~~~

The last command adds a source-only check on the separate v9 checkout at 888664cc. [pitch.py](pitch.py) pins the published [capped G64 restore](../../docs/prefill/project-cycle2/evidence/rc-32704-01/index.json) and [K32 plane inventory](../../docs/prefill/project-cycle2/evidence/inventory-32704-01/index.json). It authenticates their plans, reports and selected raw rows 09 and 03. The complete original reviews remain prerequisites. The [report](report.json) uses integer bytes. Only the G64 2,430 MiB bill and the unedited K32 layout have direct evidence here. The inventory used a different 160-ID ticket and a 30,660-row prefix. Neither panel exercised a K32 edited archive, compaction, or a 2,048-ID K32 ticket. The three failed G64 answer controls remain failures.

## Keep the bytes separate

The balanced width is 2,044. The grant covers 15 full chunks, but only eight match. Keep the public cap of 30,660 for verification, use exactly 16,352 authenticated rows and charge 16,384 mapping rows. Never treat alignment padding as a hit. Each agent requires 32,704 − 16,352 + 64 = 16,416 writable rows, rounded by the existing planner to 16,896. The last output has no row yet. The [native guard](../../Sources/OscillaEngine/Engine.cpp#L139) still requires the entire output limit. Unlike the independent CLI, this reader adds no 1,024-row expansion.

| K32/V64 charge | MiB |
|---|---:|
| Sealed public mapping | 760 |
| Each private agent | 783.75 |
| One held chat and one protected future chat, each | 118.75 |
| Nested chat during A, spending its reserve once | 1,662.5 |
| B with committed A and chat, plus a new reserve | 2,565 |
| Same edit without fitting the public allocation | 3,230 |

Each of the 40 layers has six extents spanning eight heads. The [mixed writer](../ProjectSharedKeys/Append.swift.in) uses per-head strides 64, 8, 8, 64, 4 and 4 B. Each extent needs its own aligned base and integral count of 16 KiB pages for [Metal no-copy](../../Sources/OscillaEngine/Metal/MetalBackend.mm#L89). Individual heads share a buffer. Aligning heads as separate buffers would give 2,620 MiB for the original B calculation. Simply billing 2,303 active chat rows would miss both required capacity and padding.

| Pitch | Each code plane | Each K metadata plane | Each V metadata plane |
|---|---:|---:|---:|
| 2,560 | 80 pages | 10 pages | 5 pages |
| 2,304 | 72 | 9 | 4.5, charge 5 |
| 16,896 | 528 | 66 | 33 |
| 16,416 | 513 | 64.125, charge 65 | 32.0625, charge 33 |

The [private decode](../../Sources/OscillaEngine/Metal/MetalBackend.mm#L345) uses one pitch across code and metadata. Rounding the accounting for a short plane does not make another half-page accessible. Never expand a no-copy wrapper beyond its verified allocation. Tightening only B's two code planes to 16,416 would reach 2,546.25 MiB. It needs new mixed addressing in append and both project attention paths. Tightening every B plane separately gives a 2,545 MiB geometrical lower bound with the same addressing problem.

## Option 1 · Retain only the compacted codes after drain

v9 ProjectReader.swift lines 192–218, 316–323, 338–359 and 559–628 keep a committed branch for private state auditing and billing. Each generation creates a new private tail. No later decode reads that committed branch. This permits an audit-only representation restricted to this lifecycle.

After A completes, protect the next chat first. Keep all 160 metadata planes at pitch 2,560. Copy each head's 2,303 active code rows from pitch 2,560 to 2,304 in 80 distinct new planes and zero the new unused rows. A flat prefix copy would incorrectly move old padding into later heads. Copy volume is 94,330,880 B read and the same amount written, plus 40,960 B initialized. Preserve the existing ordering of the logical digest. Compare every head and digest before publication and immediately before B. Separate per-plane stride and charged storage in the branch, admissions and usage. Never decode into this copy.

| Copy and settlement | Charged MiB |
|---|---:|
| A, mapping, old chat, new 90 MiB bank and full reserve | 1,871.25 |
| B during any unconfirmed return of the old 100 MiB bank | 2,655 |
| B after complete return and a newer independent ledger acknowledgment | 2,555 |
| Replacing A while all branches remain committed | 3,338.75 |

Only consider the final reduction after verified drain, no remaining aliases and confirmed final returns of **all 80** originals. A stopped copy keeps the prior state authoritative and any unreturned copy charged. Revalidate the same owner, generation, lease, scope, branch, checkpoint and profile. Missing returns keep both debits. Ambiguous acknowledgments quarantine the transition. The tests exercise hypothetical input tuples and never issue or consume a real acknowledgment. An actor must handle one-shot settlement and concurrency. Neither ARC, a timer, the reported active delta nor the [private alias witness](../ProjectPrivateWitness/README.md) supplies that issuer. Copying all 240 planes would need 1,888.75 MiB during migration and 2,672.5 MiB at B while unsettled, saving only another 1.25 MiB after settlement.

## Option 2 · First choice for a later test without release credit

Keep the original K32 shaders and use **one 2,304-row logical chat pitch from the start**. The two code and two K metadata planes already satisfy page geometry. For the two V metadata planes per layer, retain the 73,728-byte logical MLX source and charge a full 81,920 bytes each. Before native submission, copy those 80 extents into distinct, zero-padded, explicitly owned 81,920-byte Metal buffers. Bind the latter at the same logical 2,304 stride. All backing sizes and identities must be checked. Existing `wrap` checks stay mandatory for every other plane. After successful native drain, copy the logical V metadata back before digest or publication, covering every written row. The conservative full-extent copy moves 5,898,240 B each way. A pending, cancelled or failed command cannot publish the result or release a debit.

The primary chat costs 107.5 MiB including page rounding. Additional staging is 6.25 MiB. Both fit the unchanged 118.75 MiB allowance during A. **Charge both through B**, plus the entire future 118.75 MiB reserve, for 2,560 MiB. One extra byte of KV defers. A proven staging return would give 2,553.75 MiB, but this calculation requires no such return. Use an explicit 113.75 MiB held charge independent of logical pitch. No additional whole chat or code copy fits this path. A newly allocated buffer larger than charged, overlapping extents, a shape change, or unknown backing invalidates the estimate.

Before testing, a distinct K32 execution and archive identity is required. v9 AppleArchive.swift lines 90–95 charge 1,152 B per layer-row. K32 needs 1,216. Neither G64 records nor a K32 combined reader without a restore route are valid substitutes. Require same-build fresh K32 64/256/64 outputs, all active digests, both authority and cancellation checks, a stock B refusal with no emissions, unchanged A and ticket after the proposed B, and a refused replacement. Preserve independent scoring and the original strict process cap, workspace checks and pressure guards. Software, allocator and process overhead remain outside the KV calculation. No estimated savings can underwrite live dispatch.
