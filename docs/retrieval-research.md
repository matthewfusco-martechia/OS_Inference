# Retrieval and cache precision

[Selective key and value tests](../Review/Research/ProjectSelective/README.md) · [Independent audit](../Review/Research/ProjectWidthReview/README.md) · [Decision rules](../Review/Research/ProjectOutcomes/RETRIEVAL.md)

On eight previously seen long prompts, reducing key groups from 64 to 32 while keeping value groups at 64 raised accuracy from 28 to 47 of 48 fields. Fully correct replies increased from four to seven. Two of the eight long prompts also appear in the performance panel. The last logbook value was still missing. The first 8K timing pair regressed by 10.7%.

Keep the original precision by default. Check every prediction against its own profile and count incorrect answers even when they reproduce exactly. Preserve the reserved evaluation inputs until the eligibility rules pass.

Run the independent archived comparison from the repository root with Python 3.11 or later.

~~~bash
python3 -I -B -S Review/Research/ProjectWidthReview/review.py
~~~

## Native cache verification

The [four-pair check](../Review/docs/prefill/project-cycle2/evidence/fast-k32-01/verified.json) stopped during verification of the fourth dictionary reference. Seven launches matched 448 of 448 anchored predictions. The first three pairs also matched both active cache snapshots. The last process exited normally and verification failed before a result could be recorded. Its cause remains unknown. No timing pair ran. Keep the native timing and width experiments closed.

The [offline diagnosis](../Review/Research/ProjectFastFailure/README.md) demonstrates several ways the verifier can fail. Reproduce its checks with `python3 -I -B -S Review/Research/ProjectFastFailure/test_diagnose.py`.

## Which requested codes appeared for the first time?

The [matched-question audit](../Review/Research/ProjectQualitySplit/README.md) verifies the same prompts, model inputs and all 64 original G64 predictions on the two shared questions. Their score rose from 4 to 15 of 16 fields under the original rule. Six improvements came from fixing a shift after one malformed number. One number moved into the correct slot. Four missing codes newly appeared. Exact answers rose from zero to one of two. Count the two questions once. The binaries differ, and these records cannot establish identical cache bytes across the two studies.

The [single-prompt follow-up](../Review/Research/ProjectDictionaryAudit/README.md) can retain redacted evidence before the final verification check. Even a successful pair cannot complete the stopped study.

## Separate dictionary check and request order

On [one 32K dictionary](../Review/docs/prefill/project-cycle2/evidence/dictionary-01/verified.json), both readers returned all eight fields, matched 64 predictions and agreed on all active cache bytes after the read and after generation. The two traces had 148 successful samples and no missed polls. This completes a separate correctness check. The interrupted study remains excluded and provides no speed comparison.

The [next diagnostic](../Review/Research/ProjectListOrder/README.md) uses a previously seen logbook. Two name swaps isolate whether the missing field follows its position in the question. Those edits carry no credit on the unseen panel.

## Key precision across independent launches

Two fresh launches per length matched all [256 archived K32 predictions](../Review/docs/prefill/project-cycle2/evidence/audit-k32-01/verified.json). The active rows of all 240 cache planes matched at both checkpoints, after reading and after generation. Of the forced predictions, 112 ran through the first stop and 144 followed it. Peak sampled residency was 10.84 GiB. Both 32K processes had a missed poll at exit. This supports repeatability inside one format. It cannot establish cross-format history reuse or recover a wrong answer.

The [8K control](../Review/Research/ProjectControl8K/README.md) requires independent cache audits before timing each combination of projection route and key width. The first 8K comparison still counts as a regression. Setup and time to the first prediction are separate clocks.

## Which reader missed the project facts?

The [prompt-level cross-check](../Review/Research/ProjectAgentQuality/README.md) matches the same two 32K questions across fresh, restored and shared runs. G64’s first agent already missed two facts on a fresh read. Its two correct codes shifted out of position. All 11 direct prefix-hit checks on that agent reproduced the same forced stream and cache digest.

K32/V64 and BF16 agreed on all 64 predictions for that question. Both agents answered correctly in separate K32 processes. A natural answer from the first agent consuming the other agent’s shared state remains untested in this set. These are two questions from one synthetic project. Keep the four independent confirmation inputs unopened.

## Can the model finish the last code?

On [one of four seen combinations](../Review/docs/prefill/project-cycle2/evidence/schema-01/verified.json) of logbook and cache format, K32 stopped after seven exact entries. Replacing that single stop with a required space produced the correct eighth code. The host provided no digits. The other three combinations never met the intervention condition.

The assisted result is 8/8 on that logbook. The original K32 reply remains 7/8, with 47/48 across the eight seen prompts. The result applies to a known eight-entry schema. There is no general inference accuracy, speed or release claim.

## Correctness under reuse and interruption

A fresh K32 read recovered two correct project answers that the original reader could not produce together. The [isolated shared reader](../Review/Research/ProjectSharedKeys/README.md) now binds its history format to permissions and keeps private updates separate. Its [collector](../Review/Research/ProjectSharedKeysCheck/README.md) requires six fresh controls before eight loaded runs. A complete pass would compare 1,017 delivered IDs plus four cancelled callbacks.

The planned shared allocation is 1,686.25 MiB. The short chat also changes how the first 160 live rows are handled. Compare to its own fresh control. No new device result is included in this registration. The release configuration, original scores and four untouched confirmation inputs stay unchanged.

## Which field moves when the question changes?

On [one previously seen 32K logbook](../Review/docs/prefill/project-cycle2/evidence/order-01/verified.json), the unassisted K32 answer scored 7/8 in the original order. Moving Elm to position two produced 8/8. Swapping Cedar and Oak while keeping Elm last instead reduced the score to 6/8. Elm's code appeared in Birch's slot. G64 scored 4/8 throughout, with different fields correct.

Both controls were unstable. Keep the original query and original score. These 384 predictions cannot establish whether the error follows the name or the position. The independent confirmation inputs remain unused.

## The reverse check remains open

The [third attempt](../Review/docs/prefill/project-cycle2/excluded/reverse-k32-03/plan.json) stopped at its fourth launch under a resource guard. The first three processes matched 192 predictions against the original streams. All three interrupted attempts remain in the [exclusion ledger](../Review/docs/prefill/project-cycle2/exclusions.json). The 8K pairs gave different speed rankings. No complete reverse-order 32K pair exists. No timing, acceptance or confirmation decision uses these partial runs.

## Independent 32K panel review

The [paired review](../Review/Research/ProjectPanelReview/README.md) keeps a first loss visible and rejects measurements after it. A process can exit successfully on an incorrect answer, including on the final question. The catalog checks the failed row or pair in both execution orders. A resource or privacy failure withholds the optional comparisons. The report links each paired study to its own control by plan and evidence digests.

All four crossed questions within each logbook remain dependent. Moving a record preserves its surrounding 512 IDs on each side. It changes more distant context and the distance to the question. This verification change adds no accuracy observations and authorizes no confirmation runs.

## Which 32K errors happen before the stop?

An [independent reconstruction](../Review/Research/ProjectOrderAttribution/README.md) links all 64 original predictions and the exact ordered questions across the three published studies. Over three orders of a single logbook, K32 answered 21/24 fields in place and one strict list. G64 answered 12/24 and zero strict lists. On the control with Oak second, the first wrong digit comes at index 42, six predictions before the stop. No continuation preserving that prefix could correct the list. The original, separately assisted success stays separate. Keep the unassisted scores, stock profile and reserved documents unchanged.

## Does the missing field start earlier?

The [three orderings](../Review/docs/prefill/project-cycle2/evidence/order-01/verified.json) show why changing the stop alone cannot explain every miss. In one reply Elm already displaced Birch. The [new reader](../Review/Research/ProjectEarlyRetrieval/README.md) keeps just the last 64 prompt keys in BF16 for decoding. This costs 5 MiB plus audit overhead. Source records, generated keys, values and the original question remain unchanged.

The [replay](../Review/Research/ProjectEarlyRetrievalCheck/README.md) requires the reference and the shadow to agree on 64 predictions and active state. Preserve both positional and presence checks before the first natural stop. Stop at the first regression or missing gain. The software checks passed. The one-document device diagnostic is pending and cannot authorize unseen inputs or deployment.

## Separate the contribution of values from keys

The earlier 32K logbook exposed two different seven-of-eight answers. One stopped early. Another repeated a field before giving the last code. The [conditional value comparison](../Review/Research/ProjectTailValues/README.md) holds the keys and prompt attention fixed, substitutes only 64 prompt values at decode, and requires fresh reference and shadow predictions. The official score stops at the first natural stop. Supplied histories cannot earn credit here.

The CPU controls passed. Registration requires a prior three-process key test with an intact state comparison and a scored failure to recover Birch. A resource failure, successful key screen or altered witness prevents a comparison. No device result or broader quality gain is claimed.

## What changes before the final two fields

On one previously scored 32K logbook, [the first disagreements](../Review/Research/ProjectLossIsolation/README.md) appeared even with six correct answers and nine matching recent IDs before a wrong digit, or seven correct answers and 35 matching recent IDs before a premature stop. Both the question and older answers changed. In G64 the observed labels left too little room to finish all eight codes by index 23.

The [conditional test](../Review/Research/ProjectCrossHistory/README.md) requires a separate matched-history review, three exact own-history controls and then four reciprocal probes. This milestone includes CPU replay and the guarded protocol only. Supplied prefixes earn zero answer credit. The strict answers, original scores and reserved inputs remain unchanged.

## The last prompt query

The [guarded precision diagnostic](../Review/Research/ProjectQuestionPrecision/README.md) keeps 63 prior key and value rows in BF16 for the one query that completes prompt processing. It leaves the user's text, earlier cache, decoder, original scoring and 64-ID limit fixed. It requires verified first-order failures on both preceding single-plane tests before any device launch.

Controls must reproduce their original outputs and active state. The candidate must preserve the earlier prefix, demonstrate a change in attention with the same inputs up to that layer, and recover all required fields. The 9.84 MiB payload is a calculated size. Device memory and quality are unmeasured here.

## First token and correct completion on the M5 Pro

We checked all 32 attempts on eight previously seen inputs, including the forced suffix after a stop. The [independent replay](../Review/Research/ProjectBackendQuality/README.md) retains both published scorers and records exact replies before a stop. Original OS delivered the first ID fastest in all eight cases. It answered two correctly. llama.cpp answered four and MLX-LM answered zero. Both extra wins were logbooks. Dropping these two cases reverses the correct answers per forced engine-minute comparison between OS and llama.cpp at each length.

These single attempts used different cache and weight configurations. The 32K MLX-LM samples exceeded 12 GiB on every attempt. Keep the failures in the [scorecard](../Review/docs/prefill/project-cycle2/backend-scorecard.json). Neither natural completion time nor energy was observed. No release ranking or change to the independent fresh 60% target follows.

## Repeated 32K queries and backend host clocks

The [independent service review](../Review/Research/ProjectSharedAnswers/README.md) keeps natural answers separate from forced predictions. Agent A failed 22 of 22 completions on the same G64 question. Its first code was wrong and its second was missing. Both later codes moved forward one slot. B passed 22 of 22 and chat passed 24 of 24. The K32 solo controls resolved both agent questions, at an extra 0.453 s and 0.693 s to first token in two fixed-order observations. Shared K32 verification and the separate order-sensitive retrieval task remain open.

The [clock adapters](../Review/Research/ProjectBackendClocks/README.md) distinguish a first ID, visible text, a correct stopped answer and device drain. The source check covered Swift, Python and C++ and the offline tests covered fragmented records and unsuccessful answers. No new backend timing or promotion is claimed.

## Which answer tokens can change a later decision?

The [generated-history probe](../Review/Research/ProjectGeneratedHistory/README.md) starts only after three independently replayed negatives. Its window contains the model's own generated tokens. The control and shadow must match all 64 archived predictions and the original active states. All three orders require a strict eight-code answer with a stop at prediction 55, preserving the correct prefix and prompt bytes. The 9.84 MiB payload and 10 MiB verification data count separately.

Twenty synthetic tests exercised successful and terminal paths, and an additional report test rejected incorrect byte totals. No physical result or permission to inspect reserved examples follows from those checks.

## How many missing codes came back?

On [eight seen 32K requests](../Review/docs/prefill/project-cycle2/evidence/k32-02/verified.json), K32/V64 improved the original positional score from 28 to 47 of 48 and correct answers from four to seven of eight. Only seven requested codes appeared in replies that previously omitted them. The official score still requires the correct slot and format. [Independent scoring](../Review/Research/ProjectPrecisionDecision/README.md) keeps repeated documents, supplied histories, assisted stops and every later failed comparison separate.

On one shared project the two independent replies covered the five distinct facts in aggregate with either cache. With G64, only B got the early and middle codes. With K32, A also got those two codes and placed its other two correctly. [Per-request checks](../Review/Research/ProjectSharedAttribution/README.md) preserve the individual answers. Eight pairs with packed G64 projections reproduced the original error. The first K32 private difference is delivered at 22, so a four-ID cancellation covers only the common portion. Test the next delivery separately before extrapolating cancellation coverage.

Confirmation remains closed. The initial 8K first-ID and forced completion clocks both regressed. Reordered questions, new precision profiles and paired service controls must pass their own gates. No unseen prompt was opened and no default changed.

## Matched project answers and the first divergent digit

The [matched control](../Review/docs/prefill/project-cycle2/evidence/c-smoke-32704-01/verified.json) scored 14/21 natural completions through stop on the same project commands as the [K32 run](../Review/docs/prefill/project-cycle2/evidence/sharedk32-32704-01/verified.json) at 21/21. Removing the solo controls leaves 12/18 and 18/18. The gain is seven repetitions of one answer with 88.75 MiB of additional peak retained capacity. All service gains remain separate from the order-sensitive list.

The [decision observer](../Review/Research/ProjectChoiceMargin/README.md) preserves the prompt, greedy IDs and active state when inspecting two BF16 decisions on that list. The [late cancellation test](../Review/Research/ProjectLateReceiver/README.md) requires both prefix directions before moving cancellation past the first distinguishing digit. These are prepared experiments. No new completion, erasure or latency claim follows from their CPU fixtures.

## Retention across three orders on one 32K document

The [independent answer check](../Review/Research/ProjectOrderGuard/README.md) confirms six K32 fields and two G64 fields correct in all three orders. K32 scored 7/8, 8/8 and 6/8. Its first list omitted Elm. Omitting Birch reproduces the sham output and shifts Elm one place early. Both slot errors count. G64 produced 4/8 in all three orders while changing which fields were right. Keep both order effects inconclusive.

The [regional diagnostic](../Review/Research/ProjectKeyRegions/README.md) separately tests public and private key precision on two shared-project inputs. Every stopped and full control must match before any mixed setting. Synthetic swapped stop witnesses and repeated choice payloads now fail. Device evidence is pending. No new prompt, latency or release claim.

## Where the eighth field went

The [six measured runs](../Review/docs/prefill/project-cycle2/evidence/choice-01/verified.json) replayed three orders of one known document. Each matched all 64 predictions and 240 active cache planes per snapshot with the observer on and off. After seven correct fields the original order favored stopping over a space by 3.375 raw score units. Exchanging Cedar and Elm yielded 8/8 and favored continuing by 30.75. A different exchange left Elm last. The model chose a wrong seventh digit by 4.50 and scored 6/8. These scores describe the decisions. They do not establish a cause or a fix.

The [independent warmed answer check](../Review/Research/ProjectWarmAnswers/README.md) grades three distinct requests at 32K. G64 returned two correct replies and 5/9 correct positions. The same answers repeated across 28/40 successful service checks. Exclude all 16 preloads. Additional tests reject partial digit matches, altered stop comparisons and duplicate vector identities. The warmed K32 comparison is pending.

## Compare equivalent controls before interpreting precision changes

The [control comparison](../Review/Research/ProjectPrecisionJoin/README.md) binds the prompt, 64 forced predictions, first stop, scores and both active cache snapshots for each available order. It retains unavailable comparisons and the first failed attempt. The three observer pairs all matched internally. The earlier order study has no cache snapshot. It cannot prove state equivalence across builds.

The first [key region](../Review/Research/ProjectKeyRegions/README.md) source build failed on a duplicate Swift variable before model registration. The new stage changed that variable and its single reference. The remaining 28 generated files were identical. A successful build and device verification are pending.

## A tied score hides a regression

The [crossover review](../Review/Research/ProjectPrecisionCrossover/README.md) matched eight public prompts and all 512 original G64 predictions across two earlier studies. K32/V64 and BF16 each returned seven exact answers with a stop. BF16 recovered the final logbook field, lost two previously correct fields in a dictionary and reached 14.24 GiB. Keep K32 under test and reject a universal BF16 switch.

Six separate natural runs of A, B and private chat reproduced their own forced streams through the first stop. The logbook lacks that separate natural comparison. The score does not establish timing, behavior on reordered prompts or generalization. No reserved inputs were opened.

## Resume after private feedback

The [interruption review](../Review/Research/ProjectWarmParity/README.md) verifies all eight G64 resumes. Four followed feedback from A’s private answer. In the K32 controls A and B share their first 21 predictions. The first prediction using A’s own private digit is delivery 23. Use the actual pause and subsequent deliveries to check coverage. A four-token cancellation tests a different property.

The [single-layer precision pilot](../Review/Research/ProjectLayerHistory/README.md) protects the previously correct second dictionary answer before testing three question orders. A failed input preflight caught a different filler window at the same record offsets. The original digest and all anchors now pass with the registered tokenizer. These are setup checks. No new 32K quality recovery is claimed.

## Retire the final 64 prompt keys as a standalone repair for the sham order

In [early-02](../Review/docs/prefill/project-cycle2/evidence/early-02/verified.json) the standard K32 reader, shadow and high-precision path reproduced all 64 predicted IDs of the archived sham reply on the M5 Pro. The prompt state agreed on all 240 planes. Using BF16 keys for the final 64 prompt positions during generation changed 234 final planes. Birch was still missing, Elm occupied its slot and all three runs stopped at index 48 with six of eight positions correct. None passed the full task.

The first triplet reached the registered stop. Preserve the six unattempted positions and keep protected documents closed. The next isolated test can change values for the same region while preserving both controls. This result is specific to one previously seen logbook and carries no speed or release credit.

## Two apparent 47 of 48 results diverge under exact scoring

The [field audit](../Review/Research/ProjectFieldStability/README.md) joined 68 scored 32K streams into 43 distinct prompt and reader combinations. On the same eight questions K32/V64 and K32/V32 each got 47 of 48 fields right. They gave seven and five strictly correct answers respectively. K32/V32 finished Elm after it had already substituted Cedar for Birch. The first disagreement at zero-based index 43 predates the stop at 48. The other two exact failures included all required codes in additional text.

Keep K32/V64 as the investigation control. No fixed profile solved every observed question. The [offline coefficient study](../Review/Research/ProjectRecoveryCriteria/README.md) reduced synthetic reconstruction error, but all 98 accepted groups increased the error for at least one tested query. Require independent [operator checks](../Review/Research/ProjectFitOperand/README.md) before a model test. The separate [older-key study](../Review/Research/ProjectOlderKeys/README.md) requires two negative parent studies and unchanged controls. No reserved question was opened and no policy became a default.

## Faster 32K processing preserved one retrieval error

[Native prompt processing](../Review/docs/prefill/project-cycle2/evidence/fast-k32-02/verified.json) brought the average wait from 50.534 to 45.381 seconds across four fresh requests on previously seen documents. Both paths used K32/V64 and returned the same 1,024 predictions including 380 after the stop tokens. All 1,920 active state comparisons agreed. Both readers found 23 of 24 fields and answered three of four questions correctly. Each missed the Elm field. The average sampled memory peak increased by 236 MiB. Keep this as a controlled comparison with the original failed attempt visible. It cannot establish the 60% goal, a memory improvement or general task quality.

[The first differing digit](../Review/docs/prefill/project-cycle2/evidence/digit-01/verified.json) followed 43 identical generated IDs. K32/V64 preferred the correct Birch digit by 5.25 logit units. K32/V32 preferred the other digit by 4.00. Both free responses scored seven of eight fields. These margins rule out a tie on this example. [Restoring just the last 64 prompt values](../Review/docs/prefill/project-cycle2/evidence/tailv-01/verified.json) left the reordered answer at six of eight in both controls and the trial. The experiment stopped after three of nine requests. Preserve the remaining six. Test whether the first divergence comes from earlier context or the generated history before selecting any precision policy.

## More precise prompt history broke a correct dictionary

[The first 32K dictionary](../Review/docs/prefill/project-cycle2/evidence/lh-01/verified.json) gave both controls all eight fields in the right positions. They agreed on every prediction and the active cache. Keeping the earlier chunks' keys and values in BF16 changed the first digit, duplicated Elm, displaced Maple and removed Birch. Six positions remained correct and seven codes were present. All three replies were well formed and stopped at index 55. The combined whole-answer flag fired because exact content changed. The study stopped at the third process. Its remaining nine requests stay unattempted.

The [single-operand checks](../Review/Research/ProjectHistorySplit/README.md) require both registrations first. Each has independent controls and its own stop. The [K32 completion protocol](../Review/Research/ProjectK32Completion/README.md) keeps visible time, stop, drain and exit separate and withholds successful-answer credit on misses. This evidence rules out the joint change on this dictionary. It gives no general quality or deployment approval.

## A smaller reconstruction error can change the winning key

Restoring one exact key coordinate decreased aggregate native squared error by 10.76% in the [synthetic replay](../Review/Research/ProjectKeyCorrection/README.md). It worsened 457 of 1,280 dot products. A controlled pair reversed the ranking in all three arithmetic paths. The pitched correction requires 165 MiB. Keep it out of device selection. This gives no model accuracy result.

The [paired dictionary display](../Review/Research/ProjectSplitPanel/README.md) now distinguishes the source of the first answer, six literal opening IDs plus delimiter, agreement to stop and the complete 64 predictions. Preserve the original question, scoring, historical loss and attempt markers. The independent key and value runs remain separate.

## Reading earlier keys at BF16 reproduced the first error

On one previously scored 32K dictionary, both controls got 8/8. The [key-only experiment](../Review/docs/prefill/project-cycle2/evidence/hsk-01/verified.json) got 6/8. It returned Elm's code where Maple belonged. It matched the first six digits and delimiter of the earlier joint mistake and diverged from that answer at zero-based ID 42. The answer contained eight complete codes and stopped normally. Keep the current arithmetic.

The [deduplicated review](../Review/Research/ProjectStrictAttribution/README.md) binds 98 repeated replies to 12 requests. K32 retained four strict answers and added four on ten paired demands. One of ten failed profile and question combinations ended after a perfect prefix with only the final code omitted. This cohort excludes the new [edited K32 controls](../Review/Research/ProjectRestoreKeyCheck/README.md). Those are fresh-only and cannot authorize project restoration.

The [engineering backlog](../Review/docs/prefill/project-cycle2/ROADMAP.md#engineering-backlog) assigns 25% each to accuracy and native architecture, 20% to memory, 15% to concurrency, 10% to hardware selection and 5% to competitive work. Record each decision at handoff.

## Changed cache state left the 32K answer unchanged

The [older-key study](../Review/docs/prefill/project-cycle2/evidence/older-01/verified.json) gave 6/8 in both controls and the BF16 treatment. The change reached 216 of 240 planes at a shared boundary. The only different ID came after the stop, at 62. Keep the missed Birch and Elm fields. Restrict follow-up to independent, unassisted decisions on the existing scored inputs.

The [coefficient check](../Review/docs/prefill/project-cycle2/evidence/fit-operand-02/verified.json) passed on synthetic operands only. The [split-key study](../Review/Research/ProjectRecallTrial/README.md) needs its own controls and a [separate check of the saved planes and positions](../Review/Research/ProjectRecallReadback/README.md). Neither qualifies a release.

## An opening substitution and a missing answer field

The [V-only prefill](../Review/docs/prefill/project-cycle2/evidence/hsv-01/verified.json) preserved the eight dictionary positions and all 64 IDs. The two changes involving K altered the first proposal before answer feedback. The [last-query intervention](../Review/docs/prefill/project-cycle2/evidence/q-query-01/verified.json) still missed two positions on the reordered logbook. Distinguish [free proposals and supplied digits](../Review/Research/ProjectMissTrial/README.md) and keep original scores unchanged.

The [diagnostic panel](../Review/Research/ProjectPanelStop/README.md) stopped at process 25 because its memory coverage failed. The twelve prior pairs cover three related groups. Do not promote the incomplete result or spend independent confirmation inputs.

Keep the [four-layer value layout](../Research/LongContextRecovery/README.md) disabled. The modeled 2,327.625 MiB charge includes the future chat reserve. It leaves 232.375 MiB for unmodeled KV overhead. Twelve CPU tests passed. Compilation, actual peak and unassisted accuracy remain open. Reconstruct the ABI from the matching archived engine inputs under `Review` and verify real bindings before an isolated build. The stock application entry point has a different initializer. Preserve it.

## An omitted field and a displaced value

The [original logbook](../Review/docs/prefill/project-cycle2/evidence/current-01/verified.json) omitted Elm, scoring 7/8. The [alternate order](../Review/docs/prefill/project-cycle2/evidence/order-scale-01/verified.json) also put Elm’s value under Birch, scoring 6/8. Both controls stopped after 48 visible IDs. The load check blocked the next command in each study. No intervention was scored. Keep the original scores and the reserved material intact.

The [mixed cache audit](../Research/MixedStateAudit/README.md) matched two archived references for each of five cases. The historical control still misses two answers. Ten CPU tests cover the 232 tensor owners, 240 descriptors and the 33 comparable prompt planes. The generated Swift text is disabled. Its borrowed read-only data cannot establish writable native ownership. The [separate writable tail](../Research/MixedTailOwnership/README.md) instead reserves 26.625 MiB for new mixed rows and leaves 205.414 MiB within the modeled KV budget. Thirteen offline tests passed. Require a verified native build, actual operand checks and matching observer-off and observer-on results before trusting any recovery claim. No measured mixed-quality or speed result follows.

## The first precision control stopped

The [registered precision screen](../Review/docs/prefill/project-cycle2/evidence/recall-01/verified.json) asked whether smaller groups could recover the missed logbook positions without hurting the other orders or the dictionary. The first stock process returned the shared resource code before an answer could be verified. The other 11 processes never ran. There are no K16 scores and no timing result. The code combines a duration limit, swap activity and a change in power. There is no evidence to single out one cause.

Keep the original scores, leave reserved inputs closed and retain this failure. Use a separate registration with observability for the resource checks before retrying. Validate the stock and K32 controls, all recorded plane hashes and the independent [answer readback](../Review/Research/ProjectRecallReadback/README.md) before interpreting any K16 difference.

The separate [write audit](../Research/MixedWriteProof/README.md) rejects a wrong write that passes all 6,048 later read checks. Its planned comparisons cover 68 prefill slices and 2,016 decode head rows. The [isolated probe host](../Research/MixedProbeHost/README.md) reproduces the 13-file source manifest. The operator matched 77 Release inputs and rejected the other object inventory. Eleven write-audit and 16 builder tests passed offline. Both components remain experimental and disabled. Compilation, model behavior and measured memory are pending.

## Fresh 32K key precision still needs a complete comparison

The [third K32 control](../Review/docs/prefill/project-cycle2/evidence/rk-32704-03/verified.json) registered the original and edited requests for both agents, followed by a separate private chat control. The inner check saw 99% GPU use at index zero. The first attempt closed with no model sample or prediction. All five requests remain unmeasured in this registration. It contributes no timing, score or memory comparison.

The [second control](../Review/docs/prefill/project-cycle2/evidence/rk-32704-02/verified.json) keeps its three completed requests. Combining partial registrations would break the paired comparison. Keep K32 restoration disabled. Check that the device stays idle before opening any independent registration and require all five requests, all four exact stopped answers and the original state checks.

## Two 32K precision checks stopped before their first prediction

We planned to compare regular K32 with changes to [older prompt values](../Review/docs/prefill/project-cycle2/evidence/oldv-01/verified.json) and [the model’s own generated history](../Review/docs/prefill/project-cycle2/evidence/g-history-01/verified.json). Both started from the same previously seen question order. Each first control stopped at the prelaunch load check. The receipts give the failure code, with no exact load reading. Neither produced a token, a field score, a timing or a comparison. Two and eight later requests respectively stayed unrun.

Preserve both attempts. A new test requires a fresh registration. Keep the original scoring criteria, K32 control and fallback. The report now verifies the older-value stop using the sealed evidence digest alone. That verifier accepts only one of its two replay modes. A regression test distinguishes both unlaunched attempts from scored answers.

## Finer public keys reproduced two answers through stop

The [32K key comparison](../Review/docs/prefill/project-cycle2/evidence/regions-32704-01/verified.json) used two known agent requests on one project. Each fresh request forced 64 predictions with no supplied answers. K denotes groups of 32 key channels and G groups of 64. The first letter covers the 30,660 public tokens. The second covers the private tail and generated history. Values always used groups of 64.

| Key groups | Fields in the correct slots | Exact stopped answers | Coverage |
|---|---:|---:|---:|
| GG | 4/8 | 1/2 | A, B |
| KK | 8/8 | 2/2 | A, B |
| KG | 8/8 | 2/2 | A, B |
| GK | 4/4 | 0/1 | A only |

KG and KK had matching public state for each question. They emitted the same predictions through stop 27, with different active state at the stop and the first forced difference at index 32 on both requests. These indices start at zero. Public precision can change later representations.

GK placed all four codes correctly on A but repeated material, included a malformed run and did not stop. The seventh request failed and the eighth stayed unrun. Neither mixed arm receives recovery credit under the full comparison rule. Keep the ordinary route and MLX fallback. No change to scoring, timing or release status. All four settings used the larger physical backing.

## Why one field disappeared at 32K

**The last 32K field depends on continuing past a stop.** In [four selected replies](../Review/docs/prefill/project-cycle2/evidence/history-01/verified.json) the two readers reproduced all 173 earlier choices checked through each reader’s first error or through its final stop. With the correct preceding text supplied, K32 predicted 144/144 digits, 19/20 spaces and 4/4 stops. G64 predicted 136/144 digits, all spaces and all four stops. K32 wanted to end the archive logbook after the seventh field. Once the space was supplied, the [assisted run](../Review/docs/prefill/project-cycle2/evidence/schema-01/verified.json) agreed with all six next digits and the stop. The original reply still gets **7/8**. This diagnostic used known cases that had previously improved.

| Decisions after a change to the preceding answer | Compared | G64 correct | K32 correct |
| --- | ---: | ---: | ---: |
| Neither changed | 12 | 8 | 12 |
| Only G64 changed | 149 | 146 | 148 |
| Both changed | 7 | 6 | 7 |

These seven observations concern one field in a single reply. The [replay check](../Review/Research/ProjectConditionalReview/README.md) binds the original stdout digest to the pinned trace and checks the redacted file digest separately. The old diagnostic confused the two. Tests reject substitutions of either digest, edited traces, altered attempts, and disagreement after the intervention on an identical prefix. The original scorer is unchanged.

Test question order and the preceding emitted order separately before considering a general correction. No speed, unseen-work, cache parity or deployment claim.

## Earlier prompt values did not fix the missing fields

**Restoring earlier prompt values left the wrong answer intact.** The [earlier-value comparison](../Review/docs/prefill/project-cycle2/evidence/ev-01/verified.json) revisited the same reordered 32K logbook. The stock K32 path, rounded control and BF16 treatment each got 6/8 on both the registered scorer and a separate literal field check. All 64 greedy IDs matched across the three runs. Each produced the correct opening 42 IDs, put Elm in Birch's slot, then stopped at index 48 instead of returning both final fields and stopping at 55. No answer content or history was supplied.

The two controls matched both state digests. The treatment changed both digests and 9,522,389,776 out of 9,795,502,080 historical value words across 585 prefill calls. Repeated uses of an operand contribute separate comparisons to this count. Keys and current rows passed the selection checks. The highest observed process reading was 10.788 GiB with zero swap-outs and zero missed exit polls. All three observations were available when the comparison stopped on its quality rule. The result covers one previously scored ordering and does not test earlier values in decoder attention. No timing, release or unseen credit.

Keep the observed miss in the scorecard. A decoder diagnosis at the first wrong decision still needs its own controls. Wider precision and extra backing remain disabled.

## Fitting key coefficients on two previously tested documents

**Four exact 32K answers after fitting the key cache.** Across [twelve fresh processes](../Review/docs/prefill/project-cycle2/evidence/fit-trial-01/verified.json), the ordinary K32 reader and its shadow each got 2/4 answers and 29/32 ordered fields. The fitted reader got 4/4 and 32/32. Three questions use the same logbook in different orders and one uses a dictionary. All four questions were previously scored. Each reader supplied its own earlier predictions.

| Question | Ordinary | Shadow | Fitted | First changed prediction, starting at zero |
| --- | ---: | ---: | ---: | --- |
| Reordered logbook | 6/8 | 6/8 | 8/8 | 42, fixes Birch and restores Elm |
| Dictionary | 8/8 | 8/8 | 8/8 | No change in 64 predictions |
| Original logbook | 7/8 | 7/8 | 8/8 | 48, restores Elm instead of stopping |
| Exchanged logbook | 8/8 | 8/8 | 8/8 | 60, after the stop at 55 |

The shadow computed new scales and offsets without applying them. It matched every control prediction and both active-state checks per question. Applying the fit changed the state on all four questions. The four-bit cache stayed at 48,640 bytes per row. The implementation added 640 fitting passes per request, with up to 6,094,848 bytes in seven Metal buffers. The largest sampled process reading across all twelve runs was 10.788 GiB. No swapouts occurred. The sampler recorded one possible missed exit poll on the fitted dictionary.

These runs forced 64 predictions to audit behavior. Only the answer before the first stop counts. The result earns a broader check on previously scored questions. It gives no speed, generalization or release credit.

## Three more correct numbers on a 32K diagnostic

**K32 recovered three numbers on the [32K name and position diagnostic](../Review/docs/prefill/project-cycle2/evidence/diag-k32-02/verified.json).** The 16 fresh G64 answers reproduced all 1,024 control predictions. K32 kept every correct answer and improved from 12 to 15 correct without assistance. Four documents contributed four related edits each. Both Elm placements in document 0 and late Elm in document 3 improved at the first prediction. Early Elm in document 1 still produced a valid six-digit answer with the first digit wrong. In the twelve already correct cases the first difference came after the stop.

Mean first-token time rose from 49.888 s to 50.073 s. K32 won five of 16 comparisons. Peak samples were 10.755 and 10.848 GiB, with one possible missed exit sample per arm. These are forced 64-prediction diagnostics. They do not establish equal internal state, natural completion latency or release eligibility.
