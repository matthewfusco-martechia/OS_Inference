# Prompt and generation performance

[Packed projection probe](../Research/ProjectPacked/README.md) · [First-read comparison](../Review/docs/prefill/project-cycle2/evidence/ac-02/summary.json) · [Attention budget](../Review/Research/ProjectAttentionBudget/README.md)

The prepared first prediction fell from 10.320 to 8.255 seconds at 8K and from 54.256 to 45.091 seconds at 32K. The 1,024 timed predictions and four active-history audits matched. The sampled 32K peak reached 10.95 GiB.

The [shuffle experiment](../Review/Research/ProjectShuffledMerge/README.md) saved 117.04 microseconds per 40-dispatch batch on synthetic BF16 inputs. This qualifies the kernel for a separate decoder comparison. Only full first-read measurements count toward the 60% goal.

The [16K decoder test](../Review/Research/ProjectShuffleReview/README.md) alternates the reference and candidate in the same executable. Its two fallback controls use 42 and 32,768 prompt IDs. Advancement requires six paired improvements and a mean and median saving of at least 75.54 microseconds per ID. That is the size of the historical gap to the 97% MLX threshold. A new official comparison is required to change the release decision. The earlier 424 ms follow-up still counts.

Only a research build can select this variant. It stays outside the standard route. See the [milestone workflow](../Review/docs/prefill/project-cycle2/HANDOFF.md) for branch, testing and rollback responsibilities.

## Exactness before timing

A [CPU witness](../Review/Research/ProjectNextProjection/README.md) shows that two valid BF16 inputs can produce identical seven FP32 intermediates in the proposed recursive split while requiring different results from the existing matrix product. A guard checking only the exactness of the input additions accepts both. Retire this scheme. The accompanying time estimates assume free transforms and the same compute rate. They receive no hardware speed credit.

## Two isolated tests for different waits

The [packed word screen](../Review/Research/ProjectWordDecode/README.md) holds the installed affine4 schedule fixed while extracting four byte pairs together. It uses real weights with synthetic inputs. Each length needs all 480 comparisons to pass, lower times in both orders, no additional peak MLX allocation and its own minimum block saving.

The [short attention screen](../Review/Research/ProjectShortLogits/README.md) checks whether an existing 16K conversation can skip empty query groups on its next 26 IDs. A fresh 8K or 32K read uses other shapes. These tests register the control, rules and replay. Neither changes the standard runtime or earns a speed claim.

## The faster merge did not shorten the full reply

The [15-process comparison](../Review/docs/prefill/project-cycle2/evidence/shuffle-run-01/verified.json) reproduced all 1,346 IDs. The shuffle path won four of six 16K generation pairs, short of six. Its first loss was pair three. Across 63 intervals it saved 40.18 ms on average. The first ID was 220.36 ms later on average and the final ID arrived 180.19 ms later. The merge begins only after the first prediction. GPU samples before all twelve timed processes exceeded 15%. The cause of the variation is unresolved. Keep the standard route and the two earlier acceptance failures.

A [separate calculation](../Review/Research/ProjectMaxima/README.md) identifies a signed-zero counterexample to unconditional regrouping of attention maxima. Guarding exceptional values would add work. The observed timings do not establish enough time in this step to justify a device trial.

## The packed word result

[This M5 block comparison](../Review/docs/prefill/project-cycle2/evidence/word-01/verified.json) matched 480 of 480 results. The primary path saved 2.53% at 8K and 2.71% at 32K with both launch orders favorable. Neither reached the preset 4.49% or 6.19% threshold. The projected first-token reductions are 1.69% and 1.32%. The test uses real weights with synthetic activations and measures block completion. No new first-token timing is claimed. Keep the installed loader.

## Arithmetic needed for the next first-read gain

The [four-rate calculation](../Review/Research/ProjectArithmeticRates/README.md) prices each projection and attention product at its fastest observed median from three isolated GPU studies. With every other cost free, serial arithmetic takes an estimated 7.373 s at 8K and 39.275 s at 32K. Those values exceed the 30% targets by 149 ms and 1.296 s. At 8K, applying the fastest rate to all work instead suggests a 2.16 ms pass.

These scenarios use repeated panels. They cannot establish a hardware limit or predict the performance of a new backend. Measure the new operation at each real shape, require the original numerical outputs and compare complete document reads before giving speed credit.

## First affine matrix layout

The [first MPS layout](../Review/docs/prefill/project-cycle2/evidence/affine-01/verified.json) failed during setup on the first 2,048 × 5,120 × 17,408 product. The existing Metal path passed five numerical checks. The requested transposed views failed the layout guard. No candidate multiplication was submitted. The remaining seven shapes are untested.

Retire these views. A separate contiguous layout can test the arithmetic against the archived operands. Retain the original reader and give this attempt no speed or accuracy credit.

## Empty groups in a 16K follow-up

The [short attention screen](../Review/docs/prefill/project-cycle2/evidence/short-rows-01/verified.json) preserved all 264,601,600 BF16 words across two synthetic layouts. On 26 new queries after 16,388 retained IDs the smaller grid beat the original in all eight pairs. Median time for 40 dispatches changed from 58.620 to 53.816 ms. Both launch orders favored the smaller grid. The 4.804 ms (8.19%) saving missed both minima of 5 ms and 10%. The 42-query secondary control cannot qualify this change. Keep the standard dispatch. No whole-turn or fresh-document improvement is claimed.

The [final affine diagnostic](../Review/Research/ProjectMatrixContiguous/README.md) uses physically reordered storage and verifies an exact inverse against the original packed control. A duplicate of every feed-forward matrix would cost 5.46 GiB. The experiment tests arithmetic only. This registration does not imply a successful launch.

## Contiguous affine outcome

[The final MPS affine attempt](../Review/docs/prefill/project-cycle2/evidence/contiguous-01/verified.json) passed the inverse reorder, matched the archived six reference hashes and completed its first command. The candidate disagreed at 35,614,124 FP32 and 15,435,069 BF16 positions out of 35,651,584 each. It also missed the first controlled rounding example. All values were finite. The evidence does not distinguish rounding, internal arithmetic and other causes.

Retire this representation. Seven shapes remain unstarted by design. These are exact word comparisons on synthetic inputs, with no conclusion about task accuracy or throughput. Keep the packed implementation and MLX fallback.

## Two M5 arithmetic experiments

The [matrix probe](../Review/Research/ProjectMixedIssue/README.md) compares two BF16 matrix interfaces after every 16 terms. It stops before timing if any FP32 accumulator or BF16 result changes. Only an exact match allows the scheduling test.

The [attention probe](../Review/Research/ProjectHistoryFragments/README.md) groups the eight values each SIMD lane needs. It keeps the original cache, measures the cost of building the new layout and checks every output across 18 shapes. To merit a separate full trial it needs at least 10% savings across the long shapes and a win in both orders.

Source checks and mapping proofs passed. Both GPU studies are pending. These synthetic tests cannot establish a first-token speedup.

## Keep the original attention layout

The [M5 conversion and attention test](../Review/docs/prefill/project-cycle2/evidence/fragments-01/verified.json) matched 602,869,760 BF16 conversion values and all 188,426,240 attention results per pass. The proposed layout lost all 144 timing pairs. Summing each shape’s median gave 24.00 to 28.51 ms at 8K and 401.25 to 523.94 ms at 32K. Both timing orders lost more than 30% at 32K. Retire the candidate without a document timing trial.

The [five simulated vector reductions](../Review/Research/ProjectVectorOrder/README.md) matched the simple fixtures and disagreed with the archived FP32 results on both mixed-exponent inputs. This rules out those five accumulation orders under the exactness requirement. It leaves the separate matrix-interface test open.

## Mixed matrix result

The [first M5 fixture](../Review/docs/prefill/project-cycle2/evidence/mixed-01/verified.json) differed after 16 products. Across the 2,621,440 accumulator positions, 976,381 FP32 words differed and 658,038 still differed after BF16 rounding. Stop here. No overlap timing ran and no current engine path changed.

A separate packed-reader comparison stopped at process 11 after a clock gap. The [ten replayable processes](../Review/docs/prefill/project-cycle2/OPERATIONS.md) matched 462 predictions and 26 states but completed only four of the six primary pairs. Exclude all timings and start a fresh, identical registration.

## Fresh reads and completed answers

The [approved roadmap](../Review/docs/prefill/project-cycle2/ROADMAP.md) pairs hardware selection with memory admission. Measured reductions remain 20.02% at 8K and 16.89% at 32K against the original M5 Pro AC control. The [completion review](../Review/Research/ProjectCorrectLatency/README.md) independently scores both paths. Two of four timed requests at 8K and zero of four at 32K ended with correct answers on each path. Completion intervals overlap at 8K. Forced 64-ID timings cannot establish a win on correct replies. Keep the standard path, the MLX fallback and the reserved inputs intact.

## Route identity and compressed tile cost

The [AC route fixture](../Review/Research/ProjectRouteEvidence/README.md) reproduces 16 timed requests and four separate diagnostics. Each reader reserved 45 MiB more KV than a project reader with the same prompt and output length. Preserve the distinction in any memory decision.

A [static layout analysis](../Review/Research/ProjectFreshArchitecture/README.md) shows that a second resident copy would use 6.75 GiB. A projected 3% whole-request change would require at least a 3.72% cut in projection time at 8K and 4.99% at 32K before charging any conversion. No actual layout speedup has been measured. Keep integrated readers unchanged.

## Can a faster measured route safely be compared again?

The [native decision and execution check](../Review/Research/ProjectAdaptiveDispatch/README.md) reconstructed both first-ID totals at 8K and 32K across 16 archived requests. The CPU harness exercised 432 checks, including both memory limits at equality and one byte below, the 45 MiB extra allocation, stale reservations and mismatched dispatch receipts. The grants and workspace allowances were synthetic. No hardware was timed by the replay. The only positive result permits offline comparison. Keep the existing runtime, quality rules and MLX fallback.

Independent review found a counterexample where the total held enough room only by counting a future chat's reserved capacity. The [corrected process comparison](../Review/Research/ProjectAdaptiveDispatch/README.md) now uses model, fixed live bytes, proposed scratch and the actual allocated cache. All 451 standalone checks passed, including each route at its observed sample and one byte below. Both quotas retain the protected foreground capacity.

## Rearranging projection tiles without changing weights

The [device protocol](../Review/Research/ProjectPanelLocality/README.md) tests seven projections on layers 0, 19 and 38, one layer at a time. It includes the input and output reorders in the comparison, alternates timing order and requires exact FP32 and BF16 checks. A second check flags growth samples smaller than the live outputs. A flagged sample holds the candidate for accounting review.

The test harness passed its CPU checks. Device measurements remain pending. Even a successful kernel result needs separate fresh 8K and 32K whole requests and the original quality checks before promotion. The engine and fallback remain unchanged.

## Compressed weight tiles missed both speed gates

The M5 Pro [registered operator comparison](../Review/docs/prefill/project-cycle2/evidence/locality-01/verified.json) used real weights from three layers and synthetic activations. All 84 checked FP32 products and 1,200 BF16 outputs matched. Across the seven operations, resident time fell by 0.75% at 8K and 1.23% at 32K, below the respective 3.72% and 4.99% requirements. Both differences reversed when the experimental layout ran first. Conversion would add more work.

Retire the layout. No fresh-document timing qualifies from this test. Keep the reader and verified fallback unchanged.

## Which projection work can we remove safely?

[An exact cancellation test](../Review/Research/ProjectFFNSkip/README.md) showed a small nonzero contribution changing the final BF16 result. Removing every down projection would still miss 60% at both lengths. Keep the original accumulation order.

[Repeated token IDs](../Review/Research/ProjectFreshElision/README.md) alone can establish only a first-layer opportunity, modeled at no more than 0.48% at 8K and 1.08% at 32K. The [guarded diagnostic](../Review/Research/ProjectActivationCheck/README.md) checks whether later layers may contain enough identical rows to justify a full equality test. It stores aggregate counts only. The portable review includes the two earlier stage generators as source witnesses. No device result, reuse grant, timing or dispatch change is included here.

## Seven packed projections on a shared project

The [completed M5 Pro repeat](../Review/docs/prefill/project-cycle2/evidence/p-packed-32704-02/verified.json) matched 910 predictions and 50 active states. Agent A was wrong in both configurations. On six fresh pairs the first ID fell from 51.470 to 49.941 seconds, a 2.971% reduction with five wins. The mean missed the 3% requirement by 14.92 ms. Packed first gave 0.097% while stock first gave 5.747%. Over all eight loaded pairs, the second agent waited 3.50% longer and final output arrived 0.63% later. Keep the original reader. The improvement cannot be added to AC-02.

The [interval replay](../Review/Research/ProjectPackedDecision/README.md) preserves between-process gaps and the original interrupted attempt separately. The [offline attention bound](../Review/Research/ProjectFreshWork/README.md) finds no basis to drop whole updates or accept a lossy threshold. Neither path earns release credit.

## One binary for fused projections and the K32 reader

The [staged source](../Review/Research/ProjectSharedPacked/README.md) changes only eligible prompt products under an explicit opt-in. The [collector](../Review/Research/ProjectSharedPackedCheck/README.md) refuses incomplete precision, speed, sharing or receiver controls. Ten physical processes are planned on one seen project. The synthetic fixture exercised both orders, stopped answers, repeated callbacks, cancellation and failed registrations. It rejected altered timings and state. No model ran in this milestone.

Require individual wins and at least 3% less time for both fresh first IDs and loaded completion. Protect stopped answers, chat in both directions, active state and maximum loaded sampled memory. Even a clean result would only justify a larger test. The preceding G64 hold and standard route remain in effect.

## Count matrix inputs before adding a reuse path

The [two M5 probes](../Review/docs/prefill/project-cycle2/evidence/count-01/verified.json) checked 624 sites at 8K and 2,496 at 32K. Even with free checks and movement, the model for 64-row tiles gives at most 0.2514% and 0.2182% saved. Both miss the 3% screen. The 64 original predictions and active prompt state matched at each length. The 32K dictionary still scored 0/8. Retire the shortcut. This diagnostic receives no timing or reuse credit.

The [CPU launch rehearsal](../Review/Research/ProjectAdaptiveLaunch/README.md) joined 1,024 archived IDs and four separate active-state audits with sixteen inert launches. It rejected stale or overlapping reservations and a second submission. The real child loads its own model after launch. Keep the ordinary reader until an owner provides independent resident and route bounds and a same-request state receipt.

## Observe the same request before and after drain

The [timed state procedure](../Review/Research/ProjectTimedState/README.md) binds the output clock, active prompt bytes and final generated cache to one fresh request. The original 64 IDs and all existing errors remain the references. Only initialized rows enter either digest. The dictionary also has a prior prompt anchor. Both new logbook runs must agree with one another.

Ten local tests covered source identity, positions, memory and numerical checks. A separate report test checks both digests and preserves a failed attempt. The hardware series remains pending. One pair per document cannot establish the primary speed target.

## A narrower cache and a rolling matrix schedule

The [8K control](../Review/docs/prefill/project-cycle2/evidence/control8k-01/verified.json) checked four cache states and ran four balanced timing blocks on one seen document. With packed projections, G64 averaged 8.256 seconds to first ID and K32 averaged 8.068 seconds. K32 was slower when G64 ran first, by 0.45% to first ID and 0.43% through the forced 64 IDs. This misses both order gates. The initial regression and the fresh-document baseline stay unchanged.

The [rolling activation experiment](../Review/docs/prefill/project-cycle2/evidence/rolling-01/verified.json) preserved all 84 FP32 products and 1,200 BF16 comparisons. All six tested shapes at each size lost time. The aggregate increases were 9.32% at 8K and 8.97% at 32K. Do not promote this schedule. Later work should address the delay between a load and its use.

A [separate synthetic 16K decoder study](../Review/Research/ProjectCriticalPath/README.md) checks reusing a K/V load between five query heads. It has a different workload and no first-token credit. No new kernel is enabled in the application.

## Measuring a completed answer

The [clock collector](../Review/Research/ProjectBackendObserver/README.md) distinguishes the first ID, first printable text and completion. It registers 48 positions across OS Inference, MLX and llama.cpp. Eight previously over-budget positions are recorded without a launch. Preserve timeouts, incomplete output and wrong answers. The [scorecard](../Review/Research/ProjectClockAccuracy/README.md) keeps forced prediction checks apart from freely generated answers and rejects exit before engine completion. The [launch guard](../Review/Research/ProjectClockBuild/README.md) requires confirmed process ownership before any model loading and checks the child exit before releasing the queue. The relay adds launch time to every arm. These are method and fixture checks. No new engine win or runtime eligibility follows from this change.

## Two candidates for reducing prompt work

The [projection candidate](../Review/Research/ProjectMixedOperands/README.md) substitutes one wider Metal call for two narrower ones. The [attention candidate](../Review/Research/ProjectPairedPanels/README.md) shares a key or value fragment between two query panels. Static accounting puts its long-path logical reads 37.34% lower. Per-lane state could rise from 124 to 212 words, which could erase the saving. The CPU checks verify layout and registration. Neither estimate measures GPU bandwidth or first-token wait. Require the separate device screens and fresh full-request gates. Leave native routing unchanged.

## Two reasons to withhold a speed claim

The [activation check](../Review/Research/ProjectFreshStrategy/README.md) limits whole-row reuse within a prompt chunk to about 0.25% of 8K and 0.22% of 32K current wait on two dictionaries. The recorded samples cannot establish that shorter input prefixes match. Even its most favorable 32K scenario misses 60%. Retire this idea until a different observation establishes eligibility.

The [comparison guard](../Review/Research/ProjectClockLimit/README.md) checks supervisory exits separately from the observed replies. A missing or failed return blocks favorable timing credit. The original receipt and all known costs remain visible. Within-task order is fixed and the checked MLX 32K panel exceeds the process limit. No competitive ranking.

## Wider Metal instruction results on the M5 Pro

The [paired operator study](../Review/docs/prefill/project-cycle2/evidence/operand-01/verified.json) used real Qwen3-14B weights and synthetic activations. The wider call matched the checked FP32 and BF16 results. Its weighted time rose from 173.813 to 174.084 ms at 8K and from 686.513 to 686.933 ms at 32K. None of the six shapes at either length showed a reproducible win in both orders. Retain the existing projection. These are kernel timings.

The [natural completion panel](../Review/Research/ProjectNaturalState/README.md) requires a successful state audit before comparing the original and optimized readers in both orders on four known inputs. Failures, missing stops and active-state mismatches remain visible. None of the four input hashes overlap the eight backend requests, so the panels cannot support a head-to-head ranking.

## Eight fresh reads with their answers

The [opening comparison](../Review/docs/prefill/project-cycle2/index.html) shows both readers, zero reused IDs and each document order. On the same M5 Pro, first-token latency fell from 10.320 to 8.255 seconds at 8K and from 54.256 to 45.091 seconds at 32K. The 60% goals remain 4.128 and 21.702 seconds. The two documents at each length appear twice with reader order reversed.

Both readers returned complete correct answers on two of four 8K reads and zero of four 32K reads. The matched results preserve the earlier errors. Expanding each length exposes the original field counts and stop decisions alongside the waits. This change updates the report only.

## Follow-up preparation

The [Metal setup diagnostic](../Review/Research/ProjectFollowUpCompile/README.md) separates time spent creating libraries and pipelines from simultaneous GPU work. The previous aligned run still missed its first visible text target at 424.071 ms. A separate preparation experiment needs a repeatable gap of at least 124.070542 ms in both the visible wait and the uncovered setup time. Missing GPU clocks block attribution. This milestone validates the measurement path on fixtures. It changes no engine setting and claims no latency gain.

## How much additional arithmetic would reach the target?

The [command analysis](../Review/Research/ProjectSpeedFrontier/README.md) replays the original GPU intervals. Useful matrix rates cluster near 30 TOP/s. In a deliberately optimistic scenario, reducing fresh latency by 60% would require roughly 37 and 38 additional useful TOP/s alongside that path. These estimates assume disjoint work and are sensitive to resource contention.

The [half operand experiment](../Review/Research/ProjectHalfExact/README.md) checks both FP32 and BF16 words at every 16-product step. It rejects even an accumulator difference hidden by rounding. Only an exact path can earn a comparison that includes conversion overhead. Source and fixture checks passed. The device screen remains pending and the original arithmetic stays enabled.

## Keep the current matrix helper

In [half-01](../Review/docs/prefill/project-cycle2/evidence/half-01/verified.json), the model-free M5 Pro trial reproduced 84,213,760 FP32 accumulator values and their BF16 casts in 30 synthetic cases. With preconverted operands, both methods sustained about 32 useful TOP/s. With distinct loads, validation and conversion included, the candidate lost all 32 paired comparisons. Its weighted rates were 6.35 versus 13.79 TOP/s at 8K and 5.66 versus 13.21 at 32K. Both failed the 40 TOP/s threshold. Retire this path before model testing. The independent scan confirmed the raw hashes, trial order and arithmetic.

The [mapping observer](../Review/Research/ProjectBoundedRoute/README.md) retains the original checkpoint verification descriptors and rejects substitutions. It covers 16 timed slots in the offline comparison. Without bounded launch overhead, dispatch remains disabled. Measured first-token latencies still come from AC-02.

## Reusing a key fragment across two query panels

The [isolated M5 Pro trial](../Review/docs/prefill/project-cycle2/evidence/pairedattn-01/verified.json) matched every checked output. The sum of 15 long-shape medians including conversion rose from 402.83 to 1,143.07 ms, an increase of 183.76%. Both run orders lost and the paired schedule won zero of 120 long pairs. Retire it. The trial does not measure spills, physical traffic or first-token speed.

The [command review](../Review/Research/ProjectGateWork/README.md) projects only 1.39% and 2.01% savings by matching the fastest observed feed-forward command for each layer, operation and width. A hypothetical 4% cut in both feed-forward and exclusive attention time would produce an estimated 3.14% and 3.33%. These are planning assumptions. The [staggered attention test](../Review/Research/ProjectStaggeredAttention/README.md) requires unchanged checked results, at least 10% lower combined time, both run orders faster and no extra observed allocation growth before a separate whole-reader test.

## Charge the model separately and retire staggered softmax

The [16-ticket native replay](../Review/Research/ProjectRouteBudget/README.md) found that shifting one model page into scratch on both arms preserved the declared total and fooled every original comparison. A checkpoint-specific 8,307,916,800-byte floor now rejects that split in both the selector and the audit, including one-byte shortfalls. The revised policy passed 503 CPU checks. Live selection stays disabled until the host can prove the remaining bounds.

The [M5 Pro operator test](../Review/docs/prefill/project-cycle2/evidence/stag-01/verified.json) compared two four-group schedules across 18 shapes. The 15 long G64 shapes took 404.017 ms in total for the original and 404.029 ms for staggered softmax, including conversion. Exact output and unchanged peak growth passed. The two orders disagree in sign and neither saved 10%. Stop before any reader timing.

The first [follow-up latency build](../Review/Research/ProjectFollowUpCompile/README.md) stopped before registration. The verifier now checks the 195 Release objects and distinguishes the Metal source among three matching basenames. There was no request timing in the failed slot.

## A slower grouped decoder and an unchanged device profile

In the [16K decoder experiment](../Review/docs/prefill/project-cycle2/evidence/g5-01/verified.json) the grouped pass reproduced every checked value, including 59,686,502,400 BF16 words and 928,972,800 FP32 words. It took 11.468 ms versus 11.117 ms on average. Only 7 of 504 pairs improved, with no improvement in any position median. Retain the standard decoder. These are isolated generation timings after the first token.

The [adjacent chunk model](../Review/Research/ProjectOverlapCeiling/README.md) projects at most 3.047% and 1.053% under fixed durations and ideal two-lane scheduling. The [offline timing ranker](../Review/Research/ProjectRouteRegret/README.md) never improved on the fixed profile and underestimated the held-order peaks. Do not select it automatically. Preserve the [follow-up gate](../Review/Research/ProjectPipelinePriming/README.md) and [uncertain observer startup](../Review/Research/ProjectClockPreflight/README.md) until separate measurements are available.

## Three faster historical comparisons still leave the existing policy in place

The [device decision replay](../Review/Research/ProjectDeviceDecision/report.json) links each comparison to one model, device, cache layout, workload, registration and observation. All three alternatives matched their timed predictions and reduced the mean wait. Each reproduced at least one wrong or incomplete answer. The active-state audits were separate launches. The 32K K32 command reserves 47.5 MiB more than the project host for its larger row capacity. The first and second K32 attempts share a registration and have different outcomes. Preserve both. Do not combine their measurements or borrow a memory saving from another reader.

The [cross-chunk calculation](../Review/Research/ProjectCrossChunkFFN/README.md) found no evidence to justify the added cache. Even perfect hits in a 64 MiB fixed table would save at most 1.40% and 1.81% at 8K and 32K under its assumptions. The [matrix](../Review/Research/ProjectDeviceMatrixPlan/README.md), [visible history](../Review/Research/ProjectAttentionSchedule/README.md) and [pointwise](../Review/Research/ProjectPointwise/README.md) experiments have independent arithmetic and refusal checks. The [follow-up pilot](../Review/Research/ProjectTurnCommitTrial/README.md) separates first visible text from completion and return. These designs have no new device speed credit.

## Direct scheduling and the cost of first use

The [18-shape test](../Review/docs/prefill/project-cycle2/evidence/slabs-01/verified.json) retained all checked FP32 values and output words, then took 1.12% longer on the 32K operator work. Both orders were slower. Keep the ordinary reader.

[Three new follow-ups](../Review/docs/prefill/project-cycle2/evidence/compile-02/verified.json) took 439.109, 168.595 and 174.406 ms. The two instrumented calls spent 265.018 and 1.201 ms on Metal setup. Incomplete GPU clocks leave their overlap unresolved. Preserve the original 424.071 ms miss. [Independent accounting](../Review/Research/ProjectLaunchAccounting/README.md) separates the parent intervals from measured child work in 28 processes. The residual includes launch, teardown and waiting for the process to exit. No fresh first-token gain or change to release settings.

## A larger matrix operation lost in both orders

The [M5 Pro matrix comparison](../Review/docs/prefill/project-cycle2/evidence/matrix-plan-01/verified.json) reproduced the selected arithmetic using checkpoint weights and synthetic activations. Projection time increased 49.97% at 8K and 46.86% at 32K. The 64-term collective lost every comparison. Keep the existing kernel. No fresh first-token result changed.

The first [16K follow-up trial](../Review/docs/prefill/project-cycle2/evidence/turn-window-01/verified.json) stopped at process 13 of 15. Keep its 12 verified responses and exclude all timings. The [host study](../Review/Research/ProjectFollowUpSubmission/README.md) places a 263.782 ms setup difference before the earliest recorded submission. It leaves GPU overlap unresolved.

## Pointwise convolution missed the registered threshold

The [50 synthetic commands](../Review/docs/prefill/project-cycle2/evidence/point-01/verified.json) matched 262,144,000 final FP32 words. Weighted time fell 1.52% overall, below 4.99%. The 5,120-term projection won 5/8 pairs. Reject this variant on the M5 Pro. Fresh time to first token stays unchanged.

The [request trace analysis](../Review/Research/ProjectRequestPath/README.md) puts 117.02 and 172.10 ms outside measured GPU command intervals. [An independent CPU worker](../Review/Research/ProjectColumnSplit/README.md) would need exact intermediate arithmetic, a large sustained useful rate after packing and demonstrated overlap. Keep both readers and require [prefix comparisons](../Review/Research/ProjectMatrixParity/README.md) before any packed test.

## Memory savings with unchanged answer errors

[Three 32K pairs](../Review/docs/prefill/project-cycle2/evidence/chunk-01/verified.json) reduced the sampled process high water by 355–368 MiB. The fourth pair did not start. IDs and active state matched within the observed pairs, including the wrong answers. The [independent 8K state experiment](../Review/docs/prefill/project-cycle2/evidence/state-01/verified.json) also stopped on a busy device. Neither qualifies for promotion.

One [narrow dot](../Review/Research/ProjectBulkCritical/README.md) would change operands. [CPU preparation](../Review/Research/ProjectFreshPipeline/README.md) and [interleaved row bands](../Review/Research/ProjectRequestSchedule/README.md) miss the projected threshold under prior operating rates. Keep the verified fallback. The [preflight](../Research/BenchmarkInputs/README.md) matched 104 files and rejected both incorrect Release selections. No launch permission follows.

The [whole-request comparison](../Research/FreshRequestCost/README.md) counts all 54 archived processes across three registrations. It keeps the 12 detached audits separate. Native took 48.490 seconds through observed exit against 53.661 for the reference on the four 32K K32 pairs. The difference is dominated by prompt processing. Both missed the logbook. Verify actual stop receipts and visible text before considering any routing change.

## The CPU accumulator fails a cancellation case

Can the proposed SME worker produce the exact FP32 prefixes required for an unchanged GPU projection? In the [M5 Pro fixture](../Review/docs/prefill/project-cycle2/evidence/parity-01/verified.json), mapping, layout and carry passed. Both panels of the first cancellation case differed. At the first 16-term boundary 448 of 512 words changed. Metal gave 0 and SME gave 12 at the first position. The experiment stopped at case four under AC power with zero additional swap-outs. Six cases stayed unattempted. No model was loaded.

Retire this implementation. The [whole-chunk check](../Research/WholeChunkOverlap/README.md) independently returns `retire_sme_path`. Keep the verified GPU route and require exact operand and active-state controls before any replacement.

## The first K32 completion pair is incomplete

On [32,704 new input IDs](../Review/docs/prefill/project-cycle2/evidence/k32-completion-01/verified.json), the first reference process matched all 28 predictions through its natural stop and scored 4/4. The native attempt was refused as busy. Fourteen other slots are unspent in the stopped study. The [correct-answer review](../Research/FreshRequestCost/README.md) withholds the comparison. Keep this failed registration separate and require a new complete paired run before claiming a time to correct answer.

The [short attention experiment](../Research/ShortAttentionGate/README.md) has seven passing offline tests and 22 pinned objects. Its compilation, physical parity and performance remain unverified.

## A fresh 32K memory control stopped before the first comparison

Could waiting at chunk boundaries reduce the process peak by at least 64 MiB without adding more than 3% to first-token latency? The [new dictionary control](../Review/docs/prefill/project-cycle2/evidence/chunk-02/verified.json) stopped at the swap guard after 17 samples. Its 11,268,392,040-byte observed peak cannot establish a memory bound. No candidate ran. The interruption does not identify which process changed swap activity.

Keep the original policy. The three [earlier memory pairs](../Review/docs/prefill/project-cycle2/evidence/chunk-01/verified.json) remain descriptive. Do not combine them with this attempt. A new decision needs all eight processes, matching outputs and state, both orders, and independent task scores.

## Finer keys helped recall but failed the timing checks

[Sixteen native reader launches](../Review/docs/prefill/project-cycle2/evidence/widths-01/verified.json) ran eight seen prompts of 32,704 tokens each, one process per profile, with zero reuse. Both profiles stored 4-bit keys and values and used groups of 64 for values. Only the key groups changed. All 1,024 predictions matched the earlier IDs of their respective profiles. No active-state equality test ran in this comparison.

| Key group size | Correct fields | Exact stopped answers | First token | Through prediction 64 | Peak sample |
|---|---:|---:|---:|---:|---:|
| 64 | 28/48 | 4/8 | 48.845 s | 52.000 s | 10.948 GiB |
| 32 | 47/48 | 7/8 | 48.373 s | 51.326 s | 11.064 GiB |

K32 still missed a field in the archive logbook. KV allocation grew by 82.5 MiB. The G64 process had already exited at two polling attempts. K32 was faster to the first ID in three of eight pairs. Both K32 means were worse on the four G64-first prompts. Removing chat also reversed the first-ID mean. The order groups contain different prompts. Hold the standard path and the MLX fallback. Neither time is a natural completion measurement.

### The second 16K follow-up ended during sampling

[Process two](../Review/docs/prefill/project-cycle2/evidence/turn-window-02/verified.json) recorded 29 memory samples and no exit status. Only one of 15 requests passed. Keep this separate from the [earlier stop](../Review/docs/prefill/project-cycle2/evidence/turn-window-01/verified.json) at process 13. Both starts used identical plan bytes and separate evidence chains. Neither attempt supports timing or a dependent first-turn experiment.

## The same request now has a first-token clock and a final cache check

**Do both readers end with the same working memory?** The [second fresh-request audit](../Review/docs/prefill/project-cycle2/evidence/state-02/verified.json) checked eight independent processes. All 512 predictions matched the earlier streams. The original and current readers also produced matching prompt and final active-cache digests on each of four documents. Both retained the same errors. They got 15 of 16 fields at 8K and 4 of 16 at 32K. Each reader had one exact answer at 8K and none at 32K. The [first attempt](../Review/docs/prefill/project-cycle2/evidence/state-01/verified.json) remains separate. The audit makes no change to the speed baseline.

| Prepared input | Original mean to first prediction | Current mean | Highest sampled process | Active bytes per request |
| --- | ---: | ---: | ---: | ---: |
| 8,192 | 9.108 s | 8.068 s | 9.523 GiB | 380,390,400 |
| 32,704 | 49.955 s | 44.974 s | 10.936 GiB | 1,509,903,360 |

Each mean uses two different known documents, one per launch order. These observations measure a forced 64-prediction stream on the M5 Pro under AC power. They include no reuse. The cache audit ran **after** the reader drained. Each state contains the prompt and the first 63 feedback IDs. Only dictionary prompts also have a historical prompt-state reference. There were zero swap-outs and one possible exit poll at the final process.

All eight supervised launches exited successfully. The four exact pairs clear the prerequisite for a separate [natural-completion test](../Review/Research/ProjectNaturalState/README.md). Keep the ordinary fallback and the frozen AC-02 comparison. No direct timing, quality or release credit.

### Matching outputs still cost more memory

The [second launch footprint comparison](../Review/docs/prefill/project-cycle2/evidence/footprint-02/verified.json) reproduced all eight prompt digests, eight final active-cache digests and 512 decisions from the timed runs in independent processes. On the 32K dictionary the sampled process peak rose from 10.700 to 10.941 GiB (+246.98 MiB). On the logbook it rose from 10.700 to 10.933 GiB (+238.97 MiB). The 8K increases were 30.44 and 39.11 MiB. The 32K KV allocation held at 1,485 MiB for both readers. At preparation, MLX reported 256 additional active bytes and 201.94 MiB more cache. Its overall peak rose by 147.59 MiB. These counters overlap and their peaks can occur at different times. Adding them would overstate memory. The first lifetime high appeared at preparation in all eight runs. No swaps or missed polls were observed. These samples do not establish a hard allocation bound.

## Backend comparison stopped at 8K

The [comparison](../Review/docs/prefill/project-cycle2/evidence/observer-03/verified.json) stopped when the monitor detected a system swap-out 2.696 seconds into the seventh process, during MLX-LM. The signal alone cannot identify the cause. The seven attempts used 97.900 seconds of recorded observer time. All six completed runs matched the archived predictions, including three incorrect answers.

| Configuration | 8K forced runs | Correct stops | Correct fields |
| --- | ---: | ---: | ---: |
| OS original with MLX prompt processing | 2 | 1 | 9/16 |
| llama.cpp Q4_K_M | 2 | 2 | 16/16 |
| MLX-LM aligned 4-bit | 2 | 0 | 8/16 |

We retained the failed attempt and left 33 eligible positions unrun. These included all natural completions and every eligible 32K run. The original 12 GiB limit excluded another eight 32K MLX-LM positions. Each group completed only two of four scheduled repeats on known inputs. Precision, chunking, delivery and weight formats differ. We cannot rank the backends or claim a speedup from this panel.
