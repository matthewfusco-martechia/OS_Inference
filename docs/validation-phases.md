# Apple silicon validation plan

This plan governs research. [Engineering priorities](apple-silicon-roadmap.md) describe effort across phases. Experimental code stays disabled. Preserve the standard reader, MLX fallback and all rejected cases. No release or platform expansion follows from an offline check.

## Decisions

| Phase | Evidence to date | Next decision |
| --- | --- | --- |
| 0. Evidence and queue | Keep the [first witness](../Research/RelayAdmission/witness.json), order 04 swap refusal and [05 expiry](../Research/RelayAdmission/README.md#order-request-05-expired-without-a-launch). The [crossed verifier](../Research/RelayReceipt/README.md) never ran. Matched independent replay passed order 06. [Pilots 02–04](../Research/PilotAdmission/README.md) all stopped on swap. | **Hold migration.** Verify a material change in memory conditions or a measured mitigation before enrolling another migration pair. |
| 1. Native arithmetic | [RelayPanel retired](../Research/RelayOutcome/README.md) at the first query stripe. The [packed helper](../Research/QueryTile/README.md) matched 512 words. The [26.0 reference](../Research/ReferenceSplit/README.md) missed all 512. The [26.2 reference](../Research/OperandTarget/README.md) matched 512/512 and 163,840/163,840 words with the same shader and host. | **Pass both grid checks and the [signed control](../Research/OrderControl/README.md).** The [seven projections](../Research/ProjectionControl/README.md) matched at the registered scope. [Reject the promoted activation](../Research/ActivationControl/README.md) after 10,868,729 mismatches. The [explicit BF16 correction](../Research/ActivationCast/README.md) matched every frozen product on the same inputs. **Hold service timing.** |
| 2. Persistent context | [Synthetic reuse](../Research/AuthorizedPrefix/README.md) kept predictions and active state. [Two mappings](../Research/SeparateReaders/README.md) exceed the limit. The [native peer](../Research/SharedCheckpoint/README.md) shares immutable spans, but two MLX wrappers would still exceed budget. | The [shared-root worker](../Research/SharedWeightRoots/README.md) built in isolation. **Hold live use.** Require one verified backing array per shard, separate state and a [verified private lease](../Research/PeerReview/README.md). Keep [three absent controls and two incorrect answers](../Research/PrefixComparison/README.md) visible. |
| 3. Accuracy | [K32 recovered three answers](../Research/ElmDiagnostic/README.md) on 16 related edits. The [opening digit error](../Research/ElmRepeatability/README.md) repeated. [Three active-state pairs](../Research/ElmState/README.md) agree on other controls. | **Hold transfer claims.** Qualify the [forced controls](../Research/FitTransferRetry/README.md) before any natural completion. Diagnose the first decision with the [isolated observer](../Research/ElmProbe/README.md). |
| 4. Integration | The [AC-02 controls](../Review/docs/prefill/project-cycle2/evidence/ac-02/verified.json) establish the original and incumbent means. | Compare each qualified candidate to the incumbent and then test compatible changes together. |
| 5. Competitiveness | Interrupted comparisons and exclusions remain in the record. | Publish coverage and uncertainty before ranking systems. |

Pilot 02 stopped on 4,268 additional swap-out pages before inference. Pilots 03 and 04 each stopped on four system swap-ins during the fresh request. Highest partial observations were 9.114 and 9.384 GiB respectively. Neither fresh request supplied an answer or a fallback result. The absolute counters cannot identify the responsible process. Preserve both swap directions, even when process counters read zero. A quiet preflight alone proved insufficient. The [startup pressure analysis](../Research/StartupPressure/README.md) and [native cache limit check](../Research/StartupExchange/README.md) motivate a separate measurement. A cache target cannot guarantee a process memory ceiling.

The prefix and intelligence studies can proceed independently of a Metal failure once the migration pilot passes. Require all 64 predictions and the complete 8,255-row active cache for both the normal and empty-archive routes. Check the supervisor and independent replay before accepting the checkout. All physical work uses one exclusive owner. Parallel work is restricted to preparation and offline verification. Reconcile any open supervisor and its terminal evidence before requesting another slot.

### Phase 0. Evidence before dispatch

Bind each submission to its own observer, supervisor log, executable, libraries, inputs, controls and launch record. Track the actual supervisor exit, child exit and reap, verifier exit, arithmetic and study decision separately. An incomplete receipt or failed verifier holds the study. Preserve erroneous verifiers and old observations. A new verifier cannot change a failed process into a successful one. Never repeat a consumed launch. Record startup, sample intervals, swaps and specific refusals. Require AC with the external connection verified, CPU idle of at least 65% on both samples, GPU utilization at most 15%, the existing memory and charge reserves, no swap changes, the registered deadline and process peak strictly below 12 GiB for this M5 protocol. Do not stop other workloads.

### Phase 1. Projection arithmetic and attention

The [two-layer comparison](../Research/RelayService/README.md) stays disabled. [Scheduling alone](../Research/LayerRelay/README.md) misses the modeled target. Apply the following sequence to a separately registered future candidate. The retired candidate cannot advance on the strength of a smaller test.

The successful 26.2 result is specific to one reference entry on the tested device. Verify the target of every staged projection and attention library before dispatch. The service host loads activation from the role library. Its separate service library supplies projections and attention. Require independent QK, PV, masking, prefix and active-state comparisons. Identical output between two arms with a shared defect would give a misleading pass.

1. Preserve the separate order checks. The original candidate matched both signed prefixes and carried through zero padding. The retargeted reference matched all 512 first-panel words, the original second-panel digest, the final accumulator and 512 BF16 conversions on two panels. No padded reference dispatch was measured. Reject numerical divergence before timing.
2. At 2,048 rows the seven projection controls matched 591,396,864 intermediate FP32 words on first, interior and final 32-column stripes per role. All 106,954,752 final FP32 positions and BF16 conversions matched. Keep the 96-column intermediate sampling limit explicit. Both paths used one activation implementation. The scalar matched the FP32 CPU reference and disagreed with the frozen vector product at 10,868,729 of 35,651,584 positions. The [explicit BF16 casts](../Research/ActivationCast/README.md) reproduced both projection digests and all 35,651,584 frozen products. The separate CPU check agreed on all 4,657 represented gate encodings. Keep the original rejection. Repeat the complete seven-role comparison with that corrected input at down. Full MLX and model behavior remain unverified.
3. If exact, compare two 2,048-row chunks across two layers in both run orders. Use matched work, real causal attention and independent scratch. Charge buffer preparation, unpack, activation, extra logical input reads, synchronization and final drain. Confirm overlap with GPU timestamps and preserve gaps or unsupported counters. The change from 18 KiB to 4 KiB describes threadgroup storage only.
4. Repeat paired measurements. Hold any inconsistent result. Retire a reproducible loss, attribute the largest measured cost and propose one distinct alternative. Advance to 2,044 rows and ragged tails only after net wins in both orders.

### Phase 2. Authorized context and interactive service

Run B in four fresh processes with lookup disabled, automatic, automatic and disabled. Use the same authorized 6,144-row donor and short private chat arriving 250 ms after B. Compare IDs to natural stop, active state and independent answer scores. Require identical private isolation, verified donor bytes and zero lookup in the disabled arms. Separate preparation, donor verification, arrival to first text, correct completion, request return, sampled and lifetime process peaks, and reserved KV bytes.

Report the measured marginal cost and the cost including donor creation once across a stated number of requests. A cold request that would not create a donor needs its own no-donor baseline. Never charge a cache hit toward the fresh target. Preserve the 8K edit and both foreign-scope cases as missing until fresh, no-donor measurements exist. Retain both wrong 32K controls for the edit and agent A. Correct them independently before comparing their speeds.

Authenticate [each barrier](../Research/PeerFrames/README.md) and apply the [additional memory and closure checks](../Research/PeerVeto/README.md). Two live root spans account for at least 8,307,916,800 active MLX bytes on the reviewed build. Enforce that accounting independently of upper bounds and process samples. Refuse revoked access and prove private state retirement before retry. Project isolation within one synthetic account leaves cross-account isolation open.

Extend in order to edits, restart and restoration, invalidation, scope changes, cancellation and eviction. Recheck both background regressions against sharing alone. Enforce the 10% completion slowdown limit on correct answers. Then measure p50 and p95 visible chat wait with two agents progressing versus matched idle. Four requests cannot establish p95.

### Phase 3. Intelligence

Freeze independent source, build, checkpoint, tokenizer and prompt identities. Run seven known inputs in off, shadow and fitted order. The bridge proves reproducibility and contributes no new question. Verify all 64 predictions and active planes for equivalent controls. Require 21 complete forced observations with all previously correct answers retained, 32/32 transfer fields and six complete answers. Only then generate and verify the natural binary bound to that evidence. Collect the corresponding 21 natural observations including the real first stop and active cursor. Never count the 42 observations as 42 questions. A refusal or failed control closes the registered chain. Retain the unrun suffix.

Require the [natural state audit](../Research/FitTransferIntegrity/README.md) after each observation and on the final set. Five altered synthetic records passed prior checks. Bind the complete 64-file forced export, verify each cache plane belongs to the correct prompt, position and cursor, and compare fitted invariants. Keep the independent shorter-cursor comparison open until a same-cursor reference exists.

Diagnose the early Elm miss separately by checking the first greedy digit and target margin on the four known edits. Preserve the other three correct answers and independent scoring. No forced tail, assisted completion or parser change can repair a wrong free answer. Keep held-out inputs sealed until the candidate and scoring protocol are frozen.

### Phase 4. Fresh first tokens and integration

Use M5 Pro on AC with Qwen3-14B 4-bit, zero reuse and prepared IDs. Compare matched new documents and both run orders. For the historical target, multiply the original unrounded AC-02 mean by 0.7 and 0.4 separately. The following values are seconds.

| Prepared IDs | Original | Incumbent | Interim ceiling | Stretch ceiling |
| ---: | ---: | ---: | ---: | ---: |
| 8,192 | 10.32047352075 | 8.25459708325 | 7.224331464525 | 4.128189408300 |
| 32,704 | 54.255506469 | 45.09126231225 | 37.9788545283 | 21.7022025876 |

The [AC-02 replay by order](../Research/FreshOrders/README.md) found 13.28% and 25.62% lower 8K waits depending on which arm ran first. At 32K the reductions were 15.56% and 18.15%. Both readers produced one of two exact fixed-length answers at 8K and zero of two at 32K. These observations count two tasks per length, each repeated in reverse order. Preserve each error for quality testing.

Report means, dispersion, paired wins and losses, original reduction and a contemporaneous incumbent comparison. A checkpoint requires both lengths and the applicable quality gates. Preserve exact predictions and active state for equivalent paths. Compare natural scores, private isolation, cancellation, fallback and memory independently. Run full recomputation for an empty or rejected archive. Test actual MLX failover separately. Keep the active development revision fixed for dependent receipts. Validate integrated work independently before switching revisions.

### Phase 5. Competitors and scale

Compare matched MLX and llama.cpp workloads on the same device, with equivalent checkpoints, prompts, stopping, cache policy and fixed memory ceilings. Include wrong answers, retries and timeouts in wall time. Report correct completed tasks per minute, time to a correct answer, tail chat waits, sustained memory, generation rate, accuracy and energy where measured. Publish missing, excluded and incomparable rows. A 25% lead over the strongest eligible competitor remains an aspiration.

Qualify across Mac tiers, then iPhone and iPad separately. Keep shared C++ model, cache, scheduling and evaluation logic behind a narrow backend boundary. Review direct makeMetal construction at the next factory change. Defer NVIDIA, AMD, Intel and multi-GPU implementations. No new infrastructure spending is part of this plan.

## Handoff routine

Record the branch, verified remote commit, conditions, evidence, first failure, pass/hold/reject decision, blocked work and next eligible test after each milestone. Keep private receipts and paths outside Git. Reassess priority using correct answers completed, elapsed time saved and quality. Keep main stable.
