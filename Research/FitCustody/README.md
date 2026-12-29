# Retiring a fitted key cache before fallback

This is an offline C++17 shadow check for one 32,704-token K32/V64 CLI request with 64 forced predictions. It has no dispatch, archive, model or cache access. The earlier project reader and its K32 ledger stay unchanged.

## Why the writer matters

The active-state header in `ProjectActiveKV/ActiveKV.swift` identifies the checkpoint, prompt and K/V layout. It omits the runtime coefficient mode. The same executable can produce off, shadow and fit records. Off and shadow deliberately retain identical bytes. A successful fitted answer can even have the same 64 IDs as its control while its prompt and final cache roots both change. None of those equivalences identifies the writer.

`review.py` binds the full trial registration, stage and executable, checkpoint, writer mode, K32/V64 geometry, 2,044-wide balanced schedule, operand witness and its observed prefill rounding choice, source pins and forced feedback policy. Its three writer keys are distinct. The four registered prompt digests and per-mode prefill, final, 64-ID and witness counters are separate. Synthetic keys use a different namespace and binary. The guard rejects all prefix adoption, including a same-mode prefix. No fitted shared-prefix or persistence evidence follows from this fresh CLI experiment.

The [replayed trial](../../Review/docs/prefill/project-cycle2/evidence/fit-trial-01/verified.json) recorded 2/4 exact stopped answers off and shadow, 4/4 fitted, 29/32 versus 32/32 fields, across four previously scored questions on two synthetic documents. The expected zero-based first differences are 42, unchanged, 48 and 60. The last is after the stop at 55. All four fitted prompt and final states differed from off. This does not estimate unseen quality, throughput or service performance. A fallback preserves the old errors.

## Reproduction

Use Python 3.11 or newer and a C++17 compiler from this folder.

```sh
python3 -I -B -S test_review.py -v
python3 -I -B -S review.py --synthetic
python3 -I -B -S review.py --published
```

The last command requires the published `fit-trial-01` export under `../../Review/docs/prefill/project-cycle2/evidence`. Missing evidence is a refusal. Both packages have independent plan, evidence and index pins in `review.py`. The checker verifies the public index chain, operand summary, plan and verified report. It recomputes ID hashes, stop positions, scores from the frozen numeric grammar, comparison roots, costs and outcome checks. It never opens prompts, captures, model files, command results or raw cache bytes. The report's plane checks, physical execution, original tokenizer review, sampling coverage and operator supervision remain upstream obligations. Only the command-line path checks the external pins. Internal synthetic functions cannot authenticate a report.

The unit suite compiles two independent CPU executables in temporary directories. One uses synthetic roots and one uses the verified trial roots. Both runs use synthetic host reservations and acknowledgements. The K32 budget translation unit uses the pinned `ProjectWidthAdmission/check.py` transformation. Never link that copy with a production engine. The check rejects a G64 budget for this K32 layout.

## Memory decision

Each of 40 layers has eight heads. Bytes per head-row in the six planes are 64, 8, 8, 64, 4 and 4. All capacities below are multiples of a 16 KiB page in each individual plane. One row costs 48,640 bytes.

| Quantity | Rows | MiB |
|---|---:|---:|
| Prompt active | 32,704 | 1,517.03125 |
| Active after 63 fed-back predictions | 32,767 | 1,519.95361328125 |
| Project logical private allocation | 32,768 | 1,520 |
| Actual one-shot CLI allocation | 33,792 | 1,567.5 |
| Protected future chat KV | 2,560 | 118.75 |
| Fresh CLI or proven serial fallback high water, KV plus reserve | 36,352 | 1,686.25 |
| Cancelled fit still held plus off replacement and one reserve | 70,144 | 3,253.75 |

`osc_observe_memory` first reconciles the logical project geometry, original owner IDs, disjoint reservations, checked sums and observed admission decision. The CLI-specific 49,807,360-byte delta then applies once to both KV and total requirements. At the 2,560 MiB KV ceiling, fresh leaves 873.75 MiB and overlap exceeds it by 693.75 MiB. A limit one byte below the actual amount defers even though the project ledger alone accepts. Two serial full allocations total 3,135 MiB of allocation volume. Their peak can use a maximum only after certified turnover. The two processes still pay both reads, both full prefill and generation attempts, and any failed work.

The ordinary project CREATE ledger has a different interpretation. With 30,660 public tokens it rounds to a 30,720-row mapping plus the larger of 2,048 staging rows or 2,560 tail rows, plus the reserve. That is 1,662.5 MiB with certified turnover or 1,757.5 MiB if both temporaries overlap. This comparison grants no fitted project capability.

Separate from KV, the instrumented `ProjectFitRead/Fit.swift.in` checks 640 multirow writes and 40 final singleton writes. In the largest multirow call, 65,408 groups require 6,021,120 bytes of logical Metal payload and guards. Charge the full 8 MiB allowed Metal set, 11,511,808 bytes of simultaneous Swift inputs and readback payloads, 94,208 bytes of witness and tap data and, pessimistically, all 167,439,360 bytes of selected coefficient payloads. The latter covers temporary copies, not a second KV charge. This component allowance is 178.7509765625 MiB for fit, 19.068359375 MiB for shadow and 1.33740234375 MiB for off. The unchanged key nibbles and value layout refer to each writer's same inputs. Later layers can see different tensors. The 3,683,665,920 logical bytes over all dispatches describe traffic.

The component allowance covers only the instrumented buffers and copies. Metal retention, MLX graphs and allocator caches, CPU and command overhead, verified model mappings, input and audit buffers, foreground scratch, other histories and any failed-process residue need independent disjoint upper bounds. The metrics contract requires those host proofs. The guard requires positive additional route allowance, a KV ceiling no higher than 2,560 MiB, and a process ceiling strictly below 12 GiB. A sampled peak cannot satisfy these requirements. A true whole-process restart needs the predecessor's process resources drained or separately charged, even if the KV test passes.

## Owner protocol

1. A trusted serial host supplies one noncopyable `Custody` per opening and resolves the reader binding, current grant, monotonic ledger and disjoint bounds independently. The caller must authenticate full writer hashes and ledger handle associations, including device and scope. An unsigned caller-created structure has no authority.
2. `observe` evaluates a fresh call only. A `ShadowOnly` estimate attaches one modeled charge. Every outcome has `authorized == false`. Missing, duplicate, stale, drifted, aliased, overflowed and underfunded proofs cannot attach it.
3. `finish` checks the producer binding, grant, expiry, exact roots and counters. Failure burns the attempt. `cancel` has the same hold. A stale callback cannot affect another owner. The bound Swift writer may return stock fields after an error before its final validation fails. Discard this mixed attempt in full.
4. Until independent reconciliation, attempted replacement must show the predecessor's full charge as existing private KV and its scratch as an existing reservation. No cache counter, dropped slot, cancellation, elapsed time or command completion alone retires either. `reconcile` requires the exact owner, both amounts, a newer monotonic ledger, drain, disappearance of every alias and release of scratch. A partial acknowledgement cannot be upgraded on the same ledger. The method issues no byte refund.
5. After discarding a fit, a single explicit fresh off-mode comparison may attach under the same engine, binary, checkpoint, scope, owner and question. It requires a different reader, lease, profile handle, request, grant and backing identities, a newer generation and ledger, and newly issued authorization and bounds later than retirement. A failed fallback cannot recurse. An authorized real host would separately have to enforce cancellation policy, authenticate release witnesses, exclude duplicate custodians across sessions, validate input and account for complete process resources. Those capabilities are absent here.
