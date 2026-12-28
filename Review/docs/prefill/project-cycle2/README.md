# OS Inference · M5 Pro engineering review

**Keep the standard reader and MLX fallback enabled.** Shared public history and foreground priority deserve further testing together. The short pilot finished sooner and needed less retained cache. Long-context answer quality and the tail of the chat wait still block a release. No result here enables an experimental path in Oscilla.

[Interactive report](index.html) · [Scored evidence](catalog.json) · [Excluded runs](OPERATIONS.md) · [Project goal](../project-cycle/GOAL.md) · [Milestone workflow](HANDOFF.md)

## User-visible results

| Question | Evidence | Decision |
| --- | --- | --- |
| How soon does an answer start on an unfamiliar document? | The [AC comparison](evidence/ac-02/verified.json) reduced the mean from 10.32 to 8.25 s at 8K and 54.26 to 45.09 s at 32K. Both settings won all four pairs. Earlier battery controls reduced the wait by 11.2% at 8K and 10.9% at 32K. | Keep the existing device settings. The target is a 60% reduction against the original for each power source and length. |
| Does a second agent have to read the same project? | In one [8K workload](evidence/c-smoke-8192-01/verified.json) the agents shared 6,144 public tokens. With foreground priority the last output arrived after 14.57 s versus 20.82 s serially. The foreground wait fell from 20.39 s to 206 ms. All three answers were correct. | Expand the test. Retained KV fell from 787.5 to 517.5 MiB. The largest sampled process size with both switches enabled was 9.58 GiB in that case. |
| Does the gain survive a longer project? | The [32K counterpart](evidence/c-smoke-32704-01/verified.json) finished in 56.52 s versus 112.84 s. Chat waited 256 ms versus 112.41 s. Peak sampled process memory with both switches on was 10.77 GiB. | Two of three answers were correct. Agent A reproduced an incorrect reference. Two unshared full histories could not coexist within the KV budget. Their retained memory cannot be compared fairly. |
| Can a user interrupt generation just as an agent finishes? | [Four late 32K arrivals per mode](evidence/h-edge-32704-01/verified.json) averaged 6.51 s with the old policy and 396 ms with the handoff. All four transferred before B began and the slowest took 404 ms. | Verify the revised transition under cancellation. Four events cannot establish a p95. |
| Can the app reopen an edited project? | The [earlier restart study](../project-cycle/README.md) reused 16,352 tokens after a midpoint edit at 32K. Return time fell from 50.83 s to 37.29 s. Charging for the initial save left 7.5% across both visits. The equivalent 8K edit cost 2.9% more over both visits. | Keep storage optional, authenticated and private. This result came from a separate build. |

First-read timing starts with a loaded model and prepared IDs. It ends at the first predicted ID. The two-agent table uses the last emitted ID and the time from a scheduled chat arrival to the first visible text. The restart comparison starts with a new process. The clocks answer different questions. All cases use synthetic documents. The app, file picker and UI are outside the measurements.

## Standard command and fallback

**Hold the standard build.** The [ordinary aligned 14B comparison](aligned/verified.json) at `a21dc7f` preserved 2,890 of 2,890 paired greedy IDs. A follow-up reused 16,388 prompt IDs and matched the one-ID answer from a new conversation. Its first text took 424 ms, above the 300 ms gate. The first ID accounted for 424.05 ms and visible text followed about 0.02 ms later. At 16K the generation ratio was 0.9682 against a minimum of 0.9700. Two of five individual pairs reached the minimum, as did three of five four-pair subsets. All five pairs count. These two failures block acceptance.

| Input | Median first ID, MLX → OS | Median generation, MLX → OS | Peak process footprint, MLX → OS |
| --- | --- | --- | --- |
| 42 IDs, coding | 135 → 155 ms | 33.724 → 34.027 tok/s | 8.00 → 0.61 GiB |
| 16,384 IDs | 19.559 → 20.428 s | 25.142 → 24.343 tok/s | 13.46 → 3.96 GiB |
| 32,768 IDs | 46.774 → 48.747 s | 19.776 → 19.246 tok/s | 18.40 → 6.48 GiB |

These are five pairs per prompt on AC. MLX ran first each time and delivered its first ID sooner in all 15 comparisons. There were no recorded swap-outs. Twelve of 30 GPU observations taken before the launches exceeded 15%, six each on coding and 32K. All ten observations at 16K were at or below 15%. The snapshots cannot establish an idle machine. The [earlier pilot](../project-cycle/evidence/m1-v9/verified.json) passed at a 0.987 speed ratio and 176 ms follow-up. It used separately built executables. Cross-run variation cannot identify the cause of either miss.

A [separate 16K follow-up diagnostic](evidence/follow16-01/verified.json) replayed the same two turns in three processes. The outer runs recorded host timestamps. Their first text arrived at 665.87 and 199.04 ms. The unmodified middle invocation returned in 202.25 ms. The two instrumented calls spent 661.09 and 194.71 ms evaluating and reading the first prediction. This interval accounts for 466.38 of the 466.84 ms difference. The slower process also reported seven page-ins between snapshots and the faster one reported zero. Those counters span work outside the timed interval. Neither causation nor the cause of the earlier 424 ms miss is established. Examine evaluation of the 26 new rows against 16,388 retained IDs before changing text presentation.

Physical footprint excludes clean mapped weights. A small footprint does not establish the RAM needed to load the model. Both the 16K and 32K cargo probes returned the three expected values before the first stop in all five repetitions. Repeating a single prompt does not test new documents. This benchmark uses a 16-bit history and an aligned checkpoint. The research reader uses different settings, inputs and 4-bit history.

[Seven strict checks](stock/verified.json) completed using the ordinary build. Of 144 tests, 88 passed at first and 56 optional cases skipped. An independent complete run of the kernel suite then passed all 91, covering all 144 distinct tests. This preserves the initial exclusions in the [test record](stock/data/suite.json). Four safe diagnostic combinations matched all 10,176 reference tiles. Mixed arithmetic matched 4,684 of 10,176. Keep all mixed variants disabled. These diagnostic tiles do not measure answer accuracy.

The direct 4B MLX and native comparison preserved all 128 greedy predictions. The short C++ comparison also reported 128 matches per model, with a digest for each. Only the 4B digest can be checked against those direct streams. Both follow-ups reused 65 tokens. None of these checks uses the long-context research checkpoint or counts toward the fresh-read target.

One [isolated BF16 attention merge](evidence/merge-01/verified.json) reduced the warm GPU time per 40 dispatches from 447.85 to 377.16 µs. It won 476/504 pairs, and all 232,243,200 BF16 words matched on synthetic data. The saving of 70.69 µs missed the 100 µs threshold for a full comparison. It supplies no evidence of faster first reads or a change in the standard result.

The [second isolated comparison](evidence/shuffle-01/verified.json) used a SIMD shuffle to reuse exponential results. It took 357.38 µs per warm batch versus 474.42 µs for its own standard control, reducing this operation by 24.67%. It won 484 of 504 pairs over 63 positions, saved 117.04 µs per batch, and matched all 232,243,200 checked BF16 words. This clears the 100 µs minimum for a separate decoder comparison. The two variants ran in separate experiments. Neither operation benchmark supplies an end-to-end result.

**Hold the decoder change.** The [one-binary comparison](evidence/shuffle-run-01/verified.json) reproduced 1,346 IDs across 15 launches, including both fallback prompts. The 16K candidate won four of six timed pairs. Pair 3 was the first loss, adding 536 µs per generated ID. Average decode fell from 45.854 to 45.217 ms per ID. Mean savings were positive in each launch order, but the [decision rule](../../../Research/ProjectShuffleReview/README.md) required six wins.

On average the first ID arrived 220.36 ms later, the next 63 took 40.18 ms less in total and the last ID arrived 180.19 ms later. The merge runs only after the first ID. All 12 timed launches sampled 23–92% GPU use before launch. Those snapshots cannot identify the cause of the variation. Both long prompts reached their first stop on ID five. The forced continuation does not measure natural replies. No active cache comparison or new MLX run was performed. Keep the standard path.

The [short attention test](../../../Research/ProjectShortLogits/README.md) asks whether a follow-up with 26 new queries can skip two empty SIMD groups. It preserves the compiled kernel, positions and active lanes. Only a saving of at least 5 ms and 10% across 40 dispatches with repeat wins and exact output could justify a separate conversation test. Fresh long documents use different dispatches.

## Performance

The current routes reduced first-token wait by **20.02% at 8K and 16.89% at 32K** on AC, using two synthetic inputs per length and both execution orders. All 1,024 timed predictions and four active-state audits matched. Both settings still scored 15/16 requested fields at 8K and 4/16 at 32K. Both 32K questions also appear in the smaller-key study. Count each once. At 32K the peak sample increased from 10.70 to 10.95 GiB. This is below 12 GiB on the recorded samples. At 8K the saving differed by order, from 13.28% to 25.62%.

| Input | Further seconds to save for 30% | Further seconds to save for 60% | 60% goal | Required combined projection and attention rate |
| --- | ---: | ---: | ---: | ---: |
| 8,192 | 1.03 | 4.13 | 4.13 s | 2.11–2.14× |
| 32,704 | 7.11 | 23.39 | 21.70 s | 2.15–2.20× |

The [calculation](evidence/ac-02/summary.json) transfers the earlier measured stage shares to this AC comparison. It holds the rest of the work fixed. If only projections change, reaching 60% would need 2.56–2.62× at 8K and 6.44–7.28× at 32K. The 30% milestone requires about 1.15× and 1.19–1.20× respectively across both stages. The rates describe what a new approach must demonstrate. They are estimates.

Even if every other step were free, applying the [fastest measured rate for each operation](../../../Research/ProjectArithmeticRates/README.md) to the useful arithmetic gives 7.373 s at 8K and 39.275 s at 32K. Both estimates miss the 30% goals. Pricing all four operations at one best rate makes 8K appear to pass by just 2.16 ms. These estimates use isolated GPU tests with repeated panels. A new matrix backend could change the rates. Require real shapes, exact results and a complete document comparison before crediting any gain.

The [32K attention budget](../../../Research/ProjectAttentionBudget/README.md) separates the 585 calls on chunks with earlier history from the first chunk, conversion and cache writes. An earlier dictionary trace measured 26.62 useful trillion operations per second including softmax, compared with 30.51 across the seven projections. Reaching 30% by changing those attention calls alone would require 47.73–49.68. Eliminating their entire measured cost would still leave 29.07–29.41 seconds, above the 21.70-second target. These estimates depend on how overlapping commands are attributed. Reordering partial sums can change the rounded answer. Keep the existing ordered reductions.

The [row-maximum study](../../../Research/ProjectMaxima/README.md) found a signed-zero case where regrouping the attention maxima can change bits. Guarding the operation preserves the arithmetic on finite normal maxima. Under an optimistic model the maximum calculation would have to consume at least 20.34% of resident attention time to reach the 10% operator threshold. The existing trace does not isolate that cost. Leave this change off the device queue.

The [Apple affine matrix test](evidence/affine-01/verified.json) stopped on its first shape. The Metal control passed five numerical checks. Preparing transposed views for the candidate failed before multiplication, leaving seven shapes untouched. Drop this layout. The [experiment notes](../../../Research/ProjectMatrixNext/README.md) distinguish this setup failure from arithmetic support and timing.

The [8K packed path](evidence/p-packed-8192-01/verified.json) saved 2.54% in six pairs and lost 2.56% when it ran first. It won four of six, short of the consistency requirement. These are comparisons within the project reader. They cannot be added to earlier first-read gains.

The real-weight matrix tests eliminated full-K device tensors, an affine register table, concurrent independent dispatch and wider producer groups. The last [producer study](evidence/prod-01/verified.json) passed 480 numerical checks but added 15.83% and 11.46% to the tested blocks. A [counterexample](../../../Research/ProjectExactCodes/README.md) also rules out postponing the scale and additive bias until after an integer dot while keeping the existing BF16 rounding. The [cost model](../../../Research/ProjectAmdahl/README.md) explains why a faster projection alone would struggle to reach the long-document target. Only a measured first read counts.

A [seven-product matrix multiplication test](../../../Research/ProjectNextProjection/README.md) ruled out a proposed shortcut before using the GPU. Two legal inputs produced the same seven FP32 values but required different BF16 answers. Even an exact check on the input additions would let both examples through. Keep the original reduction order. This is an arithmetic result with no new device timings.

The [packed word test](evidence/word-01/verified.json) changed only the extraction of four-bit coefficients in the three feed-forward products. At each length it won all six shape medians, including all three full widths, and 17 of 24 individual pairs. All 480 outputs matched. No primary shape needed a larger peak MLX allocation. The [screen](../../../Research/ProjectWordDecode/README.md) still missed its minimum at both lengths. Stop work on this loader family. Keep the installed schedule.

| Input | Less block time | Control first | New loader first | Minimum required | Projected first-token saving |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8,192 | 2.53% | 1.06% | 2.29% | 4.49% | 1.69% |
| 32,704 | 2.71% | 2.61% | 2.79% | 6.19% | 1.32% |

The block numbers use real weights and seeded activations. The last column applies the measured block reduction to an earlier fraction of time spent in feed-forward work. Both estimates are below the 3% minimum for a document trial. The order-specific numbers combine medians within each order, while the overall column takes the median across both orders per shape. No first-token improvement is credited.

The [shared-prefix attention audit](evidence/b-audit-32704-01/verified.json) compared 3,020,000,256 BF16 words on the second agent, plus all 56 delivered IDs and three active cache states. In the [six-pair timing screen](evidence/b-screen-32704-01/verified.json) B's first prediction arrived in 4.34 s versus 4.58 s, 5.10% sooner. All six pairs improved. Both run orders improved by at least 4.07%, and removing any one pair left at least 3.60%. All 672 delivered IDs and 36 active states matched, with a 10.90 GiB sampled peak and no swap-outs.

Hold the timing claim. The unmodified A reader also finished its first prediction 4.73% sooner on average. A [sensitivity analysis](../../../Research/ProjectPrefixSensitivity/README.md) rescales each B time by the ratio of the two A times. The mean saving falls to 0.014% if both agents respond proportionally to machine speed. That assumption is unverified and adjusted results differ by run order. The timing screen cannot identify how much of B's gain came from the new path. Each 32K run reproduced A's known wrong answer. This timing measures only reuse of a verified public prefix.

The [three-prompt follow-up](evidence/b-cross-32704-01-rejected/verified.json) stopped on its first stock control. The unshared second agent printed “ACTIVE” and a blank line before all four requested numbers. The positions were correct. The strict answer was wrong. This prevented any resident audit or timing pair from running. The [rejection replay](../../../Research/ProjectPrefixRejection/README.md) verifies the failure using a redacted record and the unchanged scorer.

## Memory and cancellation

The [memory review](../../../Research/ProjectAdmissionReview/README.md) reconstructs the 2,560 MiB cache budget including the 112.5 MiB chat reserve for new background work. Sharing saved 270 MiB with the same sessions retained at 8K. At 32K the shared path retained both agents and chat in 1,597.5 MiB. Independent admission required 2,992.5–3,015 MiB and deferred B without a callback. Releasing A before retry changed the comparison. Neither release fell inside a memory sample.

The [larger 8K screen](../../../Research/ProjectCombinedStop/README.md) stopped during launch 36 of 42 when the system swap-out count changed. All 85 completed answers were exact. The interrupted schedule is excluded from all timing and release decisions. Its [fresh attempt](../../../Research/ProjectStableScreen/README.md) adds a quiet-period check before starting each command. The swap rule during execution stays unchanged.

**Request order changes who waits.** On the [frozen length corpus](../../../Research/ProjectCompatibleOrder/README.md), selecting a compatible second agent only when the next one would be denied left 8K in arrival order. For eight pairs at 32K, planned private retries fell from six to three in the ticket layout and five to three with notes. Projected input fell by 86,145 and 61,305 IDs respectively. The C++ and Python ledgers agreed on all 1,024 pairs across 128 orders. In 29 of 32 ticket orders and 12 of 32 notes orders at least one previously admitted request would now wait. Keep the scheduler experimental. These counts include the cost of processing a retry but exclude waiting for release, chat and generation.

The [Swift release test](../../../Research/ProjectBackgroundRelease/README.md) retained a private chat and removed both background slots and their mapping from a simulated session. All three reader versions rejected stale state. The complete combined source passed type checking with the experiment disabled and enabled. Real cache contents, process memory, host consent and user-visible latency still need separate verification. A bound live inbox cannot use this operation.

The [isolated release reader](../../../Research/ProjectBackgroundProbe/README.md) compiled on the M5 Pro. The [follow-up experiment](../../../Research/ProjectRetainedChat/README.md) adds a single-use permit for another interrupted read while the private slot remains. The extracted Swift fixture passed with inert cache entries. The [independent replay](../../../Research/ProjectRetainedCheck/README.md) rejected modified synthetic records for four interruption modes. A recorded device run must independently validate the release before a continuation can register. The fixture contributes no device measurements or speed credit.

Keep two agents for now. A third matching 32K agent would require 1,822.5 MiB including the reserve. An unrelated agent would require 3,150 MiB and must wait. These calculations cover cache admission only. A third background slot still needs a new host and process measurements.

The paired pilot matched 762 predictions and 24 active states at 8K, and 720 and 24 at 32K. It uses a single executing lane with scheduled arrivals. The [independent sender](../../../Research/ProjectLiveCheck/ASYNC.md) then delivered seven correct loaded chats per length. One request per length was deferred until both agents finished. Keep deferred arrivals in the denominator.

An independent regression exposed a host failure. A terminal private chat could prevent agent B from starting even after A completed. [The fix and reproduction](../../../Research/ProjectSenderIsolation/README.md) exercise the real producer and inbox against simulated model results. The corrected host continues B after a local chat failure, audits both agents, and reports the chat failure separately. It still aborts on an invalid audit or an engine fault. The [device test](../../../Research/ProjectSenderDevice/README.md) requires real reference IDs, matching active state and no private publication after the fourth delivery. Its intentional synchronization cannot support a latency claim.

The [paired arrival review](../../../Research/ProjectWarmReview/README.md) checks submission, queueing and time to visible text against the same raw clocks. For trials at or above the 95th percentile it compares each delay with that request’s own idle partner. A high queue delay and a high service delay may occur on different requests. Report both agent scores separately from chat accuracy.

Require at least 100 matched busy and idle arrivals **per condition** before evaluating a 1.10× p95 ceiling. Keep prompt and generation arrivals separate. Record foreground loss, deferred work, cancellation, the slowest agent and useful tasks per minute. Guard private grants and histories through the entire request. Allow only the authorized common prefix to become shareable.

## Retrieval

A [separate diagnostic](evidence/panel-01/verified.json) crossed two record names with two positions on each of four 32K logbooks. The standard G64 reader answered all eight Ash requests correctly. It got two of four Elm requests right in each position. Three errors named a different record's code and one was malformed. The [review](../../../Research/ProjectPanelReview/README.md) checks the same 16 prompts in both orders of the two factors. These are four independent documents. A change of name also changes the query, so the test cannot assign the failures to position or name alone.

The [K32 screen](evidence/k32-02/verified.json) kept values in groups of 64 and stored keys in groups of 32. On eight previously seen 32K prompts, fully correct replies rose from four to seven. The original scorer rose from 28 to 47 of 48 fields. Keeping raw slots gave 37 to 47. Looking anywhere in each response gave 40 to 47. K32 still stopped after seven requested logbook codes and left Elm unanswered.

The [two matched questions](../../../Research/ProjectQualitySplit/README.md) share the same prompt hashes, checkpoint inputs and all 64 G64 predictions per question across the speed and precision runs. The executables differ. These questions are already among the eight prompts above. On this subset, the frozen score rose from 4 to 15 of 16 fields and exact replies from zero to one of two. Of 11 gains, six reflect a scoring shift caused by a malformed number, one code moved into the correct slot and four requested codes newly appeared. Counting all visible numeric slots gave 10 to 15 of 16. Counting distinct requested codes anywhere in each reply gave 11 to 15. The remaining miss was Elm in the logbook.

Neither reader attempted a digit for Elm in this eight-item response. G64 used 64 output IDs partway through the sixth code. K32 stopped after 48 IDs and seven correct codes. A [question order test](../../../Research/ProjectListOrder/README.md) moves Elm to position two. A control swaps two earlier names and leaves Elm last. Each intervention changes two name tokens while preserving the document, source positions, total prompt length and scorer. This is a diagnostic on one seen document.

The [independent width review](../../../Research/ProjectWidthReview/README.md) found a difference between G64 and K32 in all nine 64-ID pairs. Five first diverged after the stop. Across all 18 launches, 726 IDs covered the reply through the stop or limit and 426 followed the stop. The latter help verify execution and receive no answer credit. An optimized reader must reproduce its own precision profile. The two active-state studies cover different inputs, so a match in one cannot serve as evidence for the other.

The [K32 native comparison](evidence/fast-k32-01/verified.json) is blocked. Seven fresh launches reproduced 448 of 448 anchored predictions. The first three complete pairs matched the active prompt and final cache. Launch eight was the reference side of the dictionary pair. Its process exited successfully and failed subsequent verification. Only the phase and exit code survive for that launch. The fourth pair cannot be assessed. No timing pair ran, so neither a speed gain nor a numerical mismatch is established. Keep the wider native comparison closed.

The [failure analysis](../../../Research/ProjectFastFailure/README.md) found a 1.450516 s interval between samples in the previous successful run. Adding 50 ms to this interval in a synthetic replay trips the 1.5 s limit. Other checks can fail in the same phase. The cause of the eighth launch's failure remains unknown. A separate observation can test the dictionary again but cannot complete this series.

A [separate dictionary audit](evidence/dictionary-01/verified.json) completed on that same seen 32K prompt. The native and reference routes each reproduced all 64 anchored predictions, returned all eight fields correctly and matched the active cache at 32,704 prompt and 32,767 final rows. The largest sample interval was 0.884 s over 148 samples with zero misses. Sampled peaks were 11.02 GiB for native and 10.70 GiB for reference. The [audit](../../../Research/ProjectDictionaryAudit/README.md) establishes agreement for this new pair. It cannot identify the earlier failure, qualify that interrupted study, establish a speed gain or unlock the reserved inputs.

The [question-only diagnostic](OPERATIONS.md) was interrupted after nine of 24 launches. Wording alone did not recover the required dictionary field. It also changed an incorrect logbook answer to a different error. Keep the original prompts. The incomplete attempt receives no scored credit.

All 19 scored gains came from four replies. In 15 cases, earlier generated text had already changed. [The answer-history review](../../../Research/ProjectAnswerHistory/README.md) finds two direct digit disagreements after the same four leading digits and two word-versus-digit changes at the start. The [matched-history test](../../../Research/ProjectMatchedHistory/README.md) supplies earlier expected IDs and scores only the next prediction. Conditional proposals cannot earn credit toward an unassisted answer.

K32 took 10.7% longer to the first prediction on the initial 8K comparison. The mean 32K wait was 3.38% lower but K32 won only three of eight pairs. It remains ineligible under the [original decision rules](../../../Research/ProjectOutcomes/RETRIEVAL.md). Preserve all four untouched confirmation inputs. The [V32 comparison](evidence/v32-01/verified.json) lost exact formatting on a previously correct reply. The [native position experiment](evidence/range-01/verified.json) changed how the reader represents token positions while keeping the weights and cache settings fixed. After six 32K prompts the score was 35 of 40 versus 28 of 40. Nine fields improved and two regressed. The logbook lost Pine and Oak under the original scoring rule. The test stopped after 14 of 18 launches. Keep the original 4× YaRN setting. The [single digit edit](evidence/first-01/verified.json) failed its own edited control, so it cannot locate the retrieval defect.

## Integration and replay

This is local research on an Apple M5 Pro with 48 GiB and Qwen3-14B 4-bit. All measurements in this cycle use the local queue. No AWS host or cloud spend was requested for them. The [M4 controls](../../../Research/ProjectSelection/README.md) require their own hardware. No benchmark result here transfers directly to Inkling, the signed Mac application, or a different computer.

The native research branches start from OS_Inference `0771ea3`. The project session pilot is `888664c`. Review the combined reader at `17f588f`, the guarded sender at `a21dc7f`, the precommit check at `a612741`, the host correction at `56630cc` and its opt-in probe at `3e5e94c`. These source snapshots have independent controls. Use a disposable checkout for each patch. Keep the stable executable available and select it on any unexpected identity, output or resource change.

For an offline replay, set `PYTHON` to a Python 3.11+ interpreter with tokenizers 0.22.2 and `TOKENIZER` to the registered local Qwen tokenizer.json. From the research root, pass the digest retained separately when the review was created.

~~~bash
bash scripts/project/second_review.sh "$CATALOG_PIN"
~~~

The command checks the raw data, failed-attempt inventory, parent registrations and report. Append `--tests` in the research checkout with the registered Git history. To run the source-dependent Swift and staging tests, also set `OS_PROJECT_MAC_SOURCE=1`, `PB` to the private pbench source directory and `XCODE` to its pinned Xcode build root. The full source tests require the native worktrees named by the sender and background release fixtures. No inference runs as part of this command.
