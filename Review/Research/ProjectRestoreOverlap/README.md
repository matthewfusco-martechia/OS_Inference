# First private B chunk after a G64 restore

This experiment changes one temporary calculation in an isolated copy of the capped serial service. It contains no launcher. The CPU work checks the trace and logical layout. The proposed Metal path has not been compiled or measured here.

## Evidence and limits

From the research or Review root, run

```sh
D=Research/ProjectRestoreOverlap
python3 -I -B -S "$D/review.py"
python3 -I -B -S "$D/test_overlap.py" -v
```

The first command checks the three published index hashes, file inventories, reports, G64 fingerprints, sample maxima and phase clocks. It marks the preserved uncapped 32K job 06 as stopped 57,100,736 bytes over 12 GiB. Only 576 forced IDs of the first six jobs were verified. That failure has no retained phase record. No attribution to B or chat is possible. Fresh A, edited A and edited B failed quality at 32K. The diagnostic keeps those failures and never scores the synthetic foreground payload as chat quality.

The 8K cap archive matches the originally sealed data. All 20 endpoint deltas in the four loaded processes agree to the byte with the model below. Each of the four MLX lifetime highs was first observed at chat completion. Relative to active bytes before chat, each higher watermark added exactly 1,265,115,176 bytes, matching the standalone 2,048-ID ticket. Process samples reached their maximum later, between B's start and first callback.

| 8K job | Sampled process maximum, MiB | MLX maximum, MiB | Samples before B's first callback during B | Peak to that callback, ms |
|---|---:|---:|---:|---:|
| 06 unchanged | 9,508.91 | 9,512.10 | 3 | 197 |
| 07 unchanged fitted | 9,498.08 | 9,512.10 | 3 | 264 |
| 08 edited | 9,694.25 | 9,602.10 | 6 | 2,524 |
| 09 edited fitted | 9,600.66 | 9,512.10 | 6 | 2,631 |

The estimate uses the original process formula with mapped-wire adjustment. A mark is a point observation. The sample timestamp may fall within a sweep across several operations. Both uncapped unchanged 8K maxima fall inside B's wait, while both uncapped edited maxima predate B. Even under the 192 MiB setting, cached bytes at one capped mark were 216.50 MiB. No single sample demonstrates simultaneous tensor lifetime.

Use the following optional read-only command only **after** the coordinator verifies the long cap panel and supplies both external seals. This checks the short link, binary, archived controls, phase sequence and every retained receipt. A terminal peak rejection remains a rejection. Other incomplete or malformed panels are refused.

```sh
python3 -I -B -S "$D/review.py" --long "$SEALED_DATA" "$PLAN_SHA256" "$EVIDENCE_SHA256"
```

This supplements the original replay and does not regenerate questions, rescore answers or access a model. Never point it at an active folder.

## What changes

In the pinned v9 `ProjectReader.swift`, `ProjectMapping.rows` exposes bounded views into a read-only mapping. `ProjectLayer.update` always calls `packed.updateQuantized`. The returned views end at the current private offset. The regular attention path concatenates three public/private planes for each operand, expands all rows to BF16, then overwrites the current chunk with its original BF16 values. At B's first unresolved chunk there are no earlier private rows.

The history branch preserves the cache writes, reads historical values directly from the six logical prefix slices and writes the original BF16 current K/V rows into the two dense outputs. The grid and G64 affine expression derive from the head layout in `scripts/first_read/m5_attention_staged.py` (SHA-256 `8e2baa2eed016da0f3844537f624d84ac49a548975cd1f22ebe55e2e1dc85342`). Here every input uses its own real Metal strides. A 30,660-row prefix may use a 30,720-row backing. Neither padding nor the quantized current rows belong in attention. The selected arithmetic still requires the byte audit on the actual device.

Only slot 1 after a successful A and ticket commit may arm this path. The same scope, lease, live mapping object and original match, allowance and admission must hold. The mapping reference in the observer is weak. The existing layer views retain the actual owner. The candidate never receives A's or chat's private planes. All later chunks and the final singleton, SDPA, decode, branch commit, snapshots and any refusals use their original paths. This experiment makes no change to K32, project creation, chat logits, KV storage bounds or allocation limits.

Let `P` be the rounded public allocation, `T` the rounded agent tail for N minus matched rows plus 64 predictions, and `C` the 2,560-row chat allocation, all in bytes at 46,080 bytes per row. Relative to MLX active before A, the expected deltas at chat start, chat end, A end, B start and B end are respectively `P+T+4*N`, `P+T+C+4*N`, `T+C`, `T+C` and `T+C+T*B_accepted`. The raw MLX mapping views can disappear while the public mapping remains retained. The ledger must still include P. B requires `P+2*T+2*C`, including both the held chat and future reserve. At 32K the unchanged, edited and fitted edited calls respectively require 1,800, 3,060 and 2,430 MiB. With the original 2,560 MiB cap, 08 must defer B without constructing any candidate. Job 09 must still defer the attempted further A replacement.

| Admitted first B chunk | Past + current | Packed K alone, MiB | Packed K + V, MiB | Nominal packed outputs across 39 used attention layers, MiB | Dense pair still required, MiB |
|---|---:|---:|---:|---:|---:|
| 8K unchanged | 6,144 + 2,047 | 4.499 | 8.999 | 350.957 | 31.996 |
| 8K edited | 4,096 + 2,048 | 3.375 | 6.750 | 263.250 | 24.000 |
| 32K unchanged | 30,660 + 2,043 | 17.964 | 35.929 | 1,401.215 | 127.746 |
| 32K edited fitted | 16,352 + 2,044 | 10.105 | 20.210 | 788.208 | 71.859 |

Each packed pair is 1,152 bytes per logical row of this layer. Both dense operands cost 4,096 bytes per row. Each candidate graph adds eight bytes of logical bounds. The prefill asks for all 40 layers' caches. The first 39 attention results feed the next layer. Graph construction at layer 40 does not prove computation of its attention. The table counts hypothetical concatenation payload, with no credit for allocator rounding, donation, extra copy elimination, co-residency, dispatch count or device peak. A single 35.929 MiB pair would not cover the historical 54.456 MiB miss. The joint kernel can change scheduling and increase overlap of the unchanged dense pair. There is no capacity or speed claim.

## Reproducible private preparation

The CPU reader checks below only render in memory. The optional pinned parent is the isolated `project-admission` source at `888664cc3d97e8681d0f29c0c21ce7994b4ffa1b`.

```sh
P=../project-admission
python3 -I -B -S "$D/test_overlap.py" --parent "$P" -v
python3 -I -B -S "$D/stage.py" --parent "$P"
```

Only the coordinator may choose a new empty private absolute slot, build or run a study. The parent is `ProjectRestoreCap` with receipt `2ced01d02605878e36f0fef0b5f0be12411ee856f4b6ed0cb1e21b090b8b67d8`. The overlay inventory is `15773fa528f0a59150f76c9d6e38017afc7eded79f0696bb3e3e17675f093afd`, with stage receipt `8e14486f5aa896f52c2ef0b7237b19d2b28aadb6bacf66a9fe6cda011f4e79f7`. Only the outer ProjectReader and Probe source bytes change. Keep the nested `parent-cap` source and its own parent intact.

```sh
umask 077
python3 -I -B -S "$D/stage.py" --parent "$P" --out "$S"
python3 -I -B -S "$D/stage.py" --parent "$P" --out "$S" --check
bash "$S/scripts/project/build.sh" "$XCODE" service serial
python3 -I -B -S "$D/stage.py" --parent "$P" --out "$S" --check-build
```

A subsequent supervisor must bind the original Release inventory and all external hashes before and after each process. The rendered binary remains `$S/.build/project/service/project-probe`. Existing cap credentials, transient archive, fixture, job IDs, FD, clocks, exclusive supervision and rejection rules remain mandatory. No commands above run a model.

## Proposed falsifier for the coordinator

* Hold physical testing until the complete reviewed cap trace puts a process maximum in the target B interval on unchanged 32K. A stop before B cannot support this route. Use the original stock path if the experiment is not independently approved.
* With `OS_PROJECT_RESTORE_HISTORY` absent, the parent route and JSON fields remain unchanged. For a separate registration only, the new host accepts `control`, `audit` or `history` on loaded jobs 06–09. Unsupported uses fail closed. An unexpected converter shape falls back to the original operands and latches failure, which rejects the requested trial before delivery. Never rerun after a denial or failed guard.
* The unchanged original 00–05 jobs supply fresh and archive controls for each length. Start at 8K. Price the entire wall time of every command including the original storage and cleanup. Require the original 06–09 admission, exact IDs including post-stop output, active and branch hashes, ownership, clocks, maximum sample gap, power, swap, KV and strict <12 GiB gates. Retain every rejection. Compare only the same action and same archive. Keep the original 32K quality failures visible even if the graphs agree.
* First use 06 `audit` separately. The audit computes both dense operands through both paths on all 40 layers and compares exact contiguous BF16 bytes, including signed zeros. It forces extra work and overlap. Never score its time as a treatment. Reject on any mismatch, high water or guard failure. Other admitted shapes need their own audit before any comparison. A deferred case has zero graph sites and yields no performance data.
* A first discrimination is 06 control/history/history/control in the same new binary with the same 192 MiB cap. Retain all repeat results. Do not call this a p95 study. Require whole-process and within-window maxima to decline in **both** orderings by at least half of one nominal pair, with at least two in-window process samples per arm, no rise in MLX or RSS lifetime highs and no more than 3% regression in B first callback or full process wall time per pair. Any lack of coverage is inconclusive. Keep 32K conditional on 8K passing and on its own audit. Even a positive result gives no policy authority.
* The only extra stdout field is `history` in an explicit arm. `stage.expected(n,index,arm)` supplies its fixed fields. `marks` contains two arrays of elapsed ns since the original boot clock, active bytes, cached bytes and lifetime MLX peak bytes. They bracket tail creation and the first existing evaluation, ending before its original clear. A deferred B has an empty array. Validate with `stage.strip_history(row,n,index,arm)`, then pass a copy of the original fields through the unmodified parent record checks under an independently pinned supervisor. Keep the complete raw row. `review.trial_window(rec,reference,n,index,arm)` checks the extra fields against that verified parent, exact fingerprints, marks and original samples. No covered sample gives a null estimate. It never qualifies a treatment.

The scalar tests exercise lane order, both affine groups, poisoned padding, noncontiguous live rows, signed-zero transfer, changed fingerprints and invalid timing. They provide no proof of Metal compilation, hardware BF16 rounding, actual alias lifetimes or the allocator's high water.
