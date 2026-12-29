# Where the capped restore reached its high water

**Keep the [RestoreOverlap trigger](../ProjectRestoreOverlap/README.md) closed.** Neither unchanged 32K process peaked between B's start and its first callback. The fitted edited job did so with a different mapping, a much larger private tail and eight private prompt chunks. It cannot replace an unchanged observation.

This is a supplemental check on the already replayed synthetic 32,704-token panel. It uses the fixed plan and file-inventory evidence digests in [check.py](check.py), the registered original stop and the released 8K parent. It rechecks the original overlap windows, cap phases, process counters, admission records and retained branches. The original tokenized answer and provenance review remains required. Python 3.10+ and the public review sources suffice.

```sh
D=docs/prefill/project-cycle2/evidence/rc-32704-01/data
python3 -I -B -S Research/ProjectRestorePeak/check.py "$D"
python3 -I -B -S Research/ProjectRestorePeak/test_check.py "$D" -v
```

Use the exact sealed folder instead until publication. All ten processes completed, with 2,048 forced IDs including 576 in the six controls and save. No recorded swap increases or missed polls occurred during these processes. The original uncapped job 06 still stopped 57,100,736 bytes above 12 GiB, with no phase record. A single completed instrumented repetition cannot isolate an effect of the allocator setting.

## Observations

MiB means 1,048,576 bytes. Times are observation ticks before the named turn's first callback. A sampling sweep takes time. No observation identifies a single kernel.

| Loaded job | Process maximum, MiB | Window containing every maximum | MLX high, MiB | First observed by |
|---|---:|---|---:|---|
| 06 stock unchanged | 10,975.986 | Foreground, 59 ms before | 10,592.189 | Foreground end |
| 07 fitted unchanged | 10,967.940 | Foreground, 66 ms before | 10,592.189 | Foreground end |
| 08 stock edited | 10,593.768 | A after foreground, 627–3,872 ms before | 11,222.189 | Foreground end |
| 09 fitted edited | 11,319.159 | B, 718 and 1,521 ms before | 11,061.182 | B end |

The top sampled process estimate was 11,868,998,056 bytes, 968.841 MiB below the guard. The MLX maximum belonged to job 08. RSS, mapped-wire-adjusted process estimates, MLX highs and KV capacity have different scopes. Do not sum them or spend the observed margin. Cache marks reached 246.182 MiB despite a requested 192 MiB reuse limit.

| Job | Public pitch | Paused A | Live chat | Nested KV total | B needs incl future reserve | Retained after B attempt |
|---|---:|---:|---:|---:|---:|---:|
| 06/07 | 1,350 | 112.5 | 112.5 | 1,575 | 1,800 | 1,687.5 |
| 08 | 1,350 | 742.5 | 112.5 | 2,205 | 3,060 denied | 2,205 |
| 09 | 720 | 742.5 | 112.5 | 1,575 | 2,430 | 2,317.5 |

All ledger columns are MiB. The foreground spends the reserved 112.5 MiB while A is paused. B charges both the retained ticket and a new reserve. Job 09 kept A and the ticket while B ran and refused A replacement at 3,172.5 MiB. The 2,560 MiB cap stood throughout. Fitting reduced the edited mapping charge by 630 MiB, while after-chat A's sampled maxima differed by only 5.469 MiB. Job 09 B's sampled maximum exceeded its own after-chat A maximum by 730.860 MiB. The old A tail remained charged at 742.5 MiB. The proximity is compatible with overlap and cannot attribute the change to any given allocation.

Every admitted loaded turn reproduced its corresponding fresh IDs and active digest. A was wrong on both revisions and edited B was wrong. Stock edited B delivered zero IDs. The maximum private ticket has no quality score. These are serial forced-answer and reservation checks, with no cancellation, natural-stop, latency, authorization or release qualification.

## Two separate hypotheses, neither measured

* **Unchanged 06/07.** All four loaded chat phases lifted the MLX high by exactly 1,265,115,176 bytes over active bytes at entry, the same difference as the standalone ticket. The v9 reader at `888664cc`, ProjectReader.swift lines 559–590, passes exactly 2,048 rows through the ordinary short path. MLX LM `f718469` LLMModel.swift lines 31–37 and Qwen3.swift lines 202–234 hand the full prompt to the untied vocabulary head, but only the last row reaches argmax. The [earlier private proposal](../ProjectPrivateService/README.md) used 32 rows on a different prompt. Here 64 final rows keep the 64-row NAX tile size, conditional on the pinned affine4 dispatch. This changes nominal BF16 logit payload from 593.5 to 18.547 MiB and avoids 3.087 trillion nominal multiply/add operations. It preserves every input, transformer and KV row. Compare the entire final BF16 vocabulary row before sampling and all 256 predictions and active bytes before considering any savings. Even if the observed pre-callback chat samples alone vanished, the original outside samples would limit the process-maximum reductions to 217.187 and 261.390 MiB. Neither would reduce the panel maximum.
* **Worst process 09.** First add elapsed marks and active/cache/peak counters on either side of the existing B chunk evaluations, keeping complete process coverage. Only if a repeat locates the high inside the last full attention graph should a separate test consider splitting the **head axis** within that graph. In ProjectReader.swift lines 123–149 update the original eight-head packed cache once. Slice **before** joining or expanding history, run identical causal attention for Q heads 0–19 with KV 0–3 then Q 20–39 with KV 4–7, and reassemble in original head order. Keep the full key length, overwrite live BF16 rows exactly as before and evaluate the first group before constructing the second. For head dimension 128 the pinned MLX `7ede4fd6` source (scaled_dot_product_attention.cpp lines 204–235 and 335–393) predicts the same 64×32 NAX tiles, GQA ratio 5 and causal offset. Physical dispatch, alias lifetimes and bitwise agreement remain unproven.

For the last 2,043 queries attending over 32,703 keys, each half needs 63.873 MiB dense K+V and 17.964 MiB packed joins instead of the full 127.746 and 35.929 MiB. There is **no change in total key volume**. Across the 39 needed attention results, the cost is 39 extra SDPA calls, 39 evaluation barriers and 778.096 MiB of logical output-join writes plus reads, with possible additional layout copies. Preserve the untouched final cache-only layer and all reservations. Hold if the maximum lies elsewhere, the first half remains live, exact operand/output and state checks fail, either peak rises or elapsed time regresses. This is an unregistered follow-up design. There is no candidate execution or change to existing gates.
