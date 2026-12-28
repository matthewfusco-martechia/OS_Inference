# OS Inference engineering plan

27–28 December 2026 · Apple silicon · Qwen3-14B · First review cycle

**Make one loaded model useful to an interactive user and two independent agents.** On a new project, optimize the complete first read. On a returning project, let the owner opt in to verified reuse. During agent work, prioritize short user requests at safe boundaries. Each feature earns its own decision and rollback path.

[One-page persistent goal](GOAL.md) · [Cycle decisions](README.md) · [Evidence and results](MEASUREMENTS.md)

**First review decision.** Choose which features deserve integration in a local OS_Inference release candidate for Qwen3-14B, M5 Pro. Keep the current path available throughout. A private branch must remain isolated across cancellation, restoration and a second agent’s edits. A change that breaks isolation or exact reference behavior is ineligible even when it improves speed. The [decision log](README.md), [measurement tables](MEASUREMENTS.md) and [replay instructions](REPLAY.md) carry the evidence.

## The next 72 hours of engineering

**Put two private histories and interruptible chat into one opt-in candidate first.** This is the next integration experiment. The two-agent patch, one-layer scheduling study and synchronized memory trial are separate builds. A passing result from each does not qualify the combination. Use the ordinary live session for one stream. Keep restart storage and eight-agent execution out of the first product candidate.

| Owner | First day | Second day | Third-day decision |
| --- | --- | --- | --- |
| Coordinator | Start from the reviewed project-only patch on a clean OS_Inference branch. Record the base, instrumented build and rollback switch. | Test the integrated reader with both feature switches off, each on alone and both on. Repeat the same queue without sharing. | Nominate only the passing configurations for a signed Mac trial. Keep the M4 decision independent. |
| Performance engineer | Reproduce both controls at 8K and 32K on AC power. Estimate the best possible whole-prompt saving for a new packed matrix path. | Compare the largest projection shapes and the combined block, including packing and synchronization. Stop early if even the best observed rate cannot materially improve the full prompt. | Advance a candidate only after exact full-document wins at both lengths. If it loses, retain the existing route and record the next cost to measure. |
| Memory and scheduling engineer | Combine two authorized histories with interruption after each layer behind independent switches. Preserve the existing budget and a chat reserve. | Run mixed arrivals with natural stops, private histories, mismatched widths, unrelated projects and cancellation. Test buffer release separately for edited projects under pressure. | Reject any crossover, starvation, post-cancel mutation or unaccounted allocation. Report worst background delay even when p95 chat passes. |
| Independent verifier | Freeze new retrieval tasks before seeing optimized answers. Cross record name and position while fixing code and surrounding text. | Compare original and candidate IDs before and after the stop, final active KV and later turns. Audit revocation, edits, direct and paused chat, cancellation and retry. | Report full answers and per-field scores. Stop any new failure. Reproduce the selected path and the fallback from a clean build. |

The coordinator owns the single test queue. Within a device, give priority to reproducing a defect, then an integration blocker, then a timed comparison. The other owners can continue CPU replay, fixture construction and code review. A 72-hour review may conclude that a feature remains pending. No untested feature advances by calendar date.

### What the first integration trial must show

Run the same two agents with a shared public prefix, then with no common project. Use the same model, prompts and power source for every applicable control. Include the time to construct the shared prefix and charge the work of reloading or restoring it. Independently vary 8K and 32K, read and generation arrivals, and short and longer private requests. Count cancelled, deferred and timed-out work in the workload report.

Require zero private crossover, exact predictions and matching active state for equivalent configurations. Compare chat alone with at least 100 matched loaded arrivals per workload, report p95 and the slowest background job, and reject any lost work. Keep the loader and app-render clocks separate. After the command-line candidate passes, hand the versioned engine, flags, fixture manifest and rollback steps to the macOS team for the same demonstration in a signed build.

## The three demonstrations

| Demonstration | Question | Control | Required evidence |
| --- | --- | --- | --- |
| Open a document for the first time | How much waiting can native code remove? | Original and current engine on the same device and same prepared tokens | Fresh start, zero reused tokens, first ID, command times, active cache, 64 predictions, answer and sampled peak |
| Quit, edit and reopen | How much work remains valid? | A fresh process with the same edited input | Longest safe match, verified hash, read and write bytes, first visible text from launch, memory and reasons for falling back |
| Give a project to two agents and ask a short question | Can chat complete before either agent finishes? | Separate histories, one live session, chat alone and a serial queue | Retained bytes, service order, arrival and completion, exact output, task answers, cancellation and private-state checks |

Keep four clocks distinct. The fresh native test starts with prepared token IDs after loading. The project timer starts at process launch. Interactive wait begins at a simulated arrival. Product latency starts at the user's action and ends when the app renders meaningful text. Only the last one requires a signed Oscilla build. The research CLI cannot measure that last clock.

## Frozen registry

| Control | Definition |
| --- | --- |
| M5 Pro fresh reads | [Research revision f00d709](../scheduling/README.md), 48 GiB, two documents per length on battery. Original waits of 9.046115 and 48.848556 seconds. Current settings measured 8.030480 and 43.518528 seconds. |
| M5 Pro targets | 30% lower means at most 6.332 and 34.194 seconds. 60% lower means at most 3.618 and 19.539 seconds. A new AC pair uses its own recorded original and current controls. |
| M4 fresh reads | [Earlier AWS results](../low-precision/README.md). Original waits of 71.772 and 382.661 seconds. Current controls measured 50.568 and 271.175 seconds. The [24-job M4 plan](../scheduling/m4-plan.json) has no new M4 results here. |
| Project study | [Frozen inputs](../project-verification/manifest.json) contain 22 synthetic cases, with 8,192 or 32,704 prepared tokens for the main cases, Qwen3-14B 4-bit with 4× YaRN, current BF16 chunks, affine 4-bit history, group size 64 and 64 forced greedy outputs. Pin the same executable in each comparison. |
| Accuracy | [Original four documents](../project-verification/scheduling.json) scored 15/16 fields at 8K and 4/16 at 32K. Preserve the original extractor. [Separate wording experiment](../project-quality/README.md) tests two existing and two unseen documents. |
| Mac acceptance | [M1 agreement](../../M1-acceptance.md), standard aligned checkpoint, pinned MLX, separate 4B regression, 16,384-token checks and 32,768 input plus 64 output tokens. Preserve this distinct cache profile. |
| Integration | The local OS_Inference pilot branched from public Qwen research revision `a9fd0ca`. Its core and session sources initially matched `f00d709`. The public default branch at inspection was `0771ea3`. The narrower [project-only patch](REPLAY.md#verify-the-project-patch) starts at that default branch. The local commits are `916874b`, `625f871`, `9cc8e66` and a documentation update at `888664c`. The research and review branches stay separate. |

The [device review](../../../Research/ProjectSelection/README.md) checks the precise model, kernel sources, cache settings and prompt shapes before naming a prior control. Its result never changes the production route. An unknown configuration falls back to the unmodified reader. The M4 still needs to save roughly 0.33 s and 3.31 s to reach 30%. Its 24 pending tests consist of sixteen timings and eight independent cache audits.

## What counts as success

These are proposed product goals in addition to the existing Mac acceptance gates. For waits, percentage saved means one minus candidate time divided by control time. A 60% reduction means the user waits 40% as long. Compare aggregate rates only with the same mix of completed and correct tasks.

| Experience | First checkpoint | Longer-term target |
| --- | --- | --- |
| First read | 30% less waiting on both fresh lengths, zero reused tokens | 60% less on both. Keep the results separate by length and power source. |
| Return after quitting | Beat a fresh read including startup and validation. Report break-even visits after paying to save. | 90% lower engine wait for near-complete hits. Separately test a loaded model below 500 ms. |
| Live follow-up | Below 300 ms at 16K with exact fresh replay | Below 100 ms |
| Generation | 20% higher on the same model, cache, prompt and output length | 50% higher |
| Single session | Below 12 GiB sampled resident and zero swap-outs | Below 9.5 GiB at 8K and 10 GiB at 32K |
| Private agents | Two authorized histories, cancellation, clean retry and zero crossover | At eight agents, 2× aggregate throughput versus serial and 70% less shared-prefix storage versus eight copies |
| Interactive chat | Demonstrate service during agent prefill and decode, bound starvation and measure agent cost | Loaded p95 at most 1.10× chat alone under the registered arrival mix |
| Usable context | Retrieve from the beginning, middle and end at 32K | Verify 64K below 12 GiB and find the minimum practical 128K memory |
| OSLO Inkling 8.90 GB | Sustain 75 tok/s on M5 Pro without a drafter | Sustain 90 tok/s with the same model, routing and all experts |

An eight-agent storage gain uses the bytes occupied by the common prefix. Also report private tail bytes, transient replacements and the process peak. A two-agent time saving cannot establish eight-agent throughput. A forced prediction that lands after the first stop still matters for replay and never earns task credit.

## Ranked backlog and ownership

1. **Correctness and privacy.** The verifier owns the frozen scorer and replay. Investigate substitutions, malformed runs and missing fields separately. Reject cross-account state, an unverified checkpoint, a token outside the approved cap, side effects after cancellation or a divergent active KV byte. No untrusted prompt can grant permission to share. Disable any affected route immediately.
2. **Measure the first read.** The performance engineer pairs clean runs with instrumented ones, measures the share of each stage and bounds the potential gain. Keep the original settings after the fused residual write and alternate K/V layout each missed the paired screen. Test the stock fallback, exact predictions and active KV. A fast operation advances only when it improves both complete documents and remains below the memory target. Replace the mechanism after two unsuccessful rounds.
3. **Choose a safe form of reuse.** The memory engineer compares four routes under identical matrix arithmetic and instruments bytes actually retained. Use the current live route for a single history. Offer immutable sharing only for a proven exact prefix and authorized project. Test restoration with an edit before, at and after a boundary, changed width, missing data, damage, locking and deletion.
4. **Schedule interactive requests.** The coordinator owns the host queue and the latency budget. Compare FIFO, one completed agent and one completed chunk using matched controls in both orders. The [six-arrival screen](MEASUREMENTS.md#targeted-project-and-scheduling-tests) selected one-layer interruption for confirmation. At 8K, [100 matched arrival times per condition](README.md#the-p95-check-at-8k) met the 1.10 p95 ratio. The next step is a mix of requests and prompt lengths. Keep the reserve for private chat, allow background progress, and defer when the cache budget is exhausted. Next, test staggered arrivals during generation and a realistic mix of unrelated projects.
5. **Gate integration by device.** The coordinator owns the single M5 queue and coordinates with Optimizations. Keep Claude Code responsible for the product UI. Use the M4 exclusively under an active authorized lease with a verified release time. An unavailable device stays pending, and CPU replay can continue. No timing result changes a different device's defaults.

## How the work runs in parallel

The proposed allocation is 30% for profiling and native performance, 25% for persistence and shared attention, 20% for verification, 15% for scheduling and platform integration and 10% for hardware adaptation. These are engineering priorities. They confer no cloud budget.

| Work that can proceed independently | Hardware handoff | What stops the next step |
| --- | --- | --- |
| Performance engineer freezes one native change, its arithmetic and a fallback | Coordinator runs each length in alternating order against its matched controls | A single losing document, invalid audit, memory breach or new task failure closes that screen |
| Memory engineer freezes the public-prefix cap, edit cases and history tests | Coordinator replays independent, single live, shared and restored routes with identical math | Changed private state, ambiguous authorization, a mismatched archive or inability to forget blocks that route |
| Verifier reconstructs the token stream, score and allocation independently | Repeat each acceptable result with the executable and inputs pinned | An unexplained discrepancy, skipped release check or unstable result keeps that claim open |
| Coordinator freezes arrivals and resource limits, then reconciles the decisions with Optimizations | One exclusive job per device. Separate M4 and M5 queues can run at the same time. | Another job owns the machine, the device is under pressure or the cloud lease is unavailable |

Keep the control branch read-only. Stage a feature in its own worktree, publish the test registration before looking at results, and record rejected runs. A model session within a concurrency test counts toward the test workload. Running two unrelated benchmarks on one GPU would invalidate the timing.

### Choosing a path at runtime

Start with the existing single-request route. Match an approved configuration by device, available memory, model and tokenizer revisions, position settings, cache format, compute width and prompt range. Before admitting a shared request, independently confirm account, project, current grant, exact public token sequence and budget including any active replacement. Use only completed, compatible chunks. Give the last prediction its original precision.

For an unknown device or unmeasured workload, use the original route. If the request is authorized but an archive is missing, corrupt or incompatible, discard tentative restored rows and read from the provided prompt. A revoked request stops. If memory is tight, defer the new turn and keep committed state intact. A disabled feature must stop new admissions, drain outstanding work and release any private state before switching paths. Erasure remains outstanding until the captured generation and its key are removed.

## What the engine should do with two requests

The [length test](MEASUREMENTS.md#targeted-project-and-scheduling-tests) changes the recommendation. A pair can have identical public files and still require different work. Each branch chooses a chunk width from its complete prompt length. The starting intervals are 8,190–8,193 and 32,690–32,705 for the two controls. Adding two IDs breaks the match. A separate [boundary trial](MEASUREMENTS.md#targeted-project-and-scheduling-tests) used 32,768 fully reusable IDs. The shared reader showed text after 154 ms with one extra ID and 49.62 s with two extra IDs. The long case used a research probe that allowed 2,902.5 MiB before a new chat reserve. The default 2,560 MiB allocation policy must defer that request while the old mapping is retained. This boundary is specific to these token counts. A 34,748-ID prompt returns to the same 2,044 width as the 32,704-ID control. Across 16 synthetic questions with the original private notes, the current matcher could share state in 20 of 240 distinct ordered pairs near 8K and 78 of 240 near 32K. All 16 same-question controls per length had a usable match. This workload tests sensitivity to length. It cannot estimate how often real users will benefit.

1. **Plan before allocating.** Tokenize each actual request. Read the owner permission, exact approved prefix and model identity. Compute the true chunk boundaries and the cost of holding each old answer through replacement. Before reading weights, a host can rule out a combination that cannot fit given its trusted allocation ledger. That early decision is provisional. Revalidate the owner and profile, the sealed mapping, exact token match and live budget under the engine lock before admitting work. The current reader checks admission after loading. Carry cancellation through queueing, validation, prefill and generation.
2. **Admit on verified cost.** With the 2,560 MiB KV ceiling, two compatible 32K branches, the prior short chat, a replacement and the next chat reserve need 1,822.5 MiB. The modeled replacement after a 64-ID extension needs 3,172.5 MiB. Defer that extension. The reported budgets exclude weights and process overhead.
3. **Preserve every active owner.** Do not modify the prompt to manufacture a hit. Do not discard an existing branch or revoke another owner’s lease. Reuse only full matching chunks. When sharing fails, admit an independent read if it fits. Otherwise queue it, allow explicit release and retry from an isolated reader. Expiration or cancellation removes a queued request without editing the previous answer.
4. **Measure the scheduler on mixed requests.** During prompt processing, compare one-layer and two-layer interruptions with the full-chunk control. During generation, compare interruption between tokens with the serial queue at natural stop, then report the forced-token test separately. Test several arrival times, the equal-width case, different widths, an edit and unrelated projects. Protect interactive chat, bound the wait of an older job and track all deferrals. The first 32K test let one younger compatible request run while the oldest could not fit. It saved 43–44 seconds of active service but cost the older request about eight seconds. Repeat under identical release conditions and final state before choosing it. Retain the oldest job at the front and reconsider it at the explicit owner release. At 8K where both can fit, preserve order. Measure the service time spent doing useful work separately from the unobserved time until an owner acts. Require a new registration before changing how the engine chooses chunk sizes.

**Separate execution profile for variable questions.** The [CPU comparison](../../../Research/ProjectPrefixPlan/README.md) kept the public chunk boundaries fixed and balanced only the private suffix. It preserved the two standard prompts and admitted every ordered pair in four synthetic sets. It also changed the shape of 114 of 128 variable prompts. Both [device trials](README.md#a-fixed-boundary-changes-the-reference) matched the displayed answers but changed later predictions and active cache contents. Keep the existing boundaries. Any future alternate profile must use separate archives and new reference runs. Compare unchanged and changed shapes, whole answers, predictions before and after the stop, active state and later turns. A result that changes the old reference is ineligible for the exact route.

### Moving from two histories to eight

The [one-turn and two-turn comparisons](README.md#eight-histories) reached the numerical throughput and prefix-storage targets on a synthetic 8K workload with 6,144 common IDs and distinct private tails. The eight-slot build calls the model serially. As soon as one ordinary history reuses the same chunks, most of the speed benefit is already available. The reason to maintain private branches is preserving each agent’s state. The separate live-reader comparison averaged 84.46 seconds with eight branches versus 83.79 with one live history and 182.28 with no reuse. Both attempts missed a final memory poll on a control, leaving the strict sampling gate open. Revise exit coverage before another trial. The proposed patch supports two agents.

Before widening access, replay a mixture of shared and completely unrelated projects with variable-length private notes. Compare the current single live reader, the independent-slot reader with adequate memory, the same eight branches without grouped computation and then grouped attention. Use natural output lengths and held-out private markers, test replacement and cancellation, and include every blocked request. Report queue wait even when aggregate throughput improves. Add continuous batching only after the independent correctness and interruption checks pass.

### Memory pressure

The [second allocation experiment](README.md#integration-decision) held the two 32K edit workloads below 12 GiB when both modes synchronized at matching boundaries and one mode released unused buffers. Keep the 2.5 GiB KV limit and reserve for chat. Compare pressure-triggered and unconditional release on unseen edits with identical inputs. Price the delay per edit, including the first visible answer, and test deferral and retry. Leave ordinary requests on the current path unless a candidate wins its own trial.

## Promotion rules

* Compare original, current and candidate with the same checkpoint, cache precision, output budget, power source and prepared IDs. Include all starts, including failures. On two wins, repeat with new documents in reverse order. Report the spread and keep the existing path if normal variation can explain a difference.
* Report per-query visible time, queue wait, completed work per minute, aggregate tokens per second, longest wait, time to finish, cancellations, estimated resident peak and swap-outs. Track misses in process sampling. A memory sample is a lower bound on an instantaneous peak.
* For the loaded-chat gate, plan at least 100 completed interactive arrivals per configuration across multiple independent blocks, plus the chat-alone control. Preserve the workload mix and count incomplete and cancelled requests. Publish a 95th percentile with its sample count and block-level variability. Target at most 10% additional p95 wait versus chat alone. A two-order screen can decide which change deserves that study.
* Keep the release gates in force. Require complete greedy output equality, identical active KV where representations match, no new task failures and a tested fallback. Report the aligned 14B coding and 16K speed ratios against the pinned MLX reference, with a floor of 0.97. Require at most half the 16K peak process footprint and a correct live follow-up below 300 ms. Record the separate 32,768-input result. Keep the single-session research target below 12 GiB sampled resident and zero swap-outs.
* A narrower improvement can move forward on its own. Keep project files opt-in, owner-scoped, encrypted and deletable. Keep a single-session route when sharing provides no measured benefit. A successful restart pilot still needs signed Keychain behavior, real cold I/O and a product-level timing test.

## After the first review

| Review window | Decision to make |
| --- | --- |
| Days 1–3 | Freeze the original scores, restore missing tests, attribute the largest stages and identify exact shareable boundaries. |
| Days 4–7 | Reject losing kernels. Demonstrate isolated agent histories, short-turn priority and safe cancellation. |
| Week 2 | Decide whether reopen time justifies validation, storage, save cost and the operational cost of deletion. |
| Weeks 3–4 | Compare 1, 2, 4 and 8 sessions with pressure-aware admission. Compare storage sharing, grouped attention and continuous batching independently. Consider 16 only after memory and responsiveness hold. |
| Weeks 5–6 | Validate a versioned C++ library and Swift interface, the signed product, long runs and rollback. Repeat the matched MLX and llama.cpp comparison, labeling different weight formats. Expand to held-out code, retrieval, multi-turn, tool calls, IFEval, IFBench, GSM8K and HumanEval before a broad quality claim. |
| Weeks 7–8 | After the dense path qualifies, retest OSLO Inkling 8.90 GB with all experts and no drafter. Target sustained 75 then 90 tok/s. Evaluate 64K, 128K and vision separately. |

## Where fresh-read time can still come from

The [square-tile test](MEASUREMENTS.md#change-the-output-shape-for-one-simd-group) achieved 32.22 useful TOP/s under favorable reuse. Holding attention fixed, the projections alone would need about 44.66 at 8K and 54.49 at 32K just to meet the 30% checkpoint in the planning model. The two recent arithmetic screens are closed. Stop changing the shape of a stand-alone multiply for now.

The [complete feed-forward estimate](../../../Research/ProjectBlockBudget/README.md) rules out a specific design. Making one workgroup keep all 64 rows of the final reduction would require 1.25 MiB of FP32 partial sums. Writing the sums out after each hidden slice would add about 21.17 GiB of logical traffic per full block to remove at most 5.65 GiB. Even an optimistic model using the best measured arithmetic proxy gives only 6.36% and 2.47% shorter clean waits at 8K and 32K. These figures depend on the measured proxies. The hardware limit remains unknown.

The [long-attention account](../../../Research/ProjectHistoryBudget/README.md) recorded 0.272 s converting history and 15.981 s attending to it at 32K. Even free conversion saves at most about 0.61% on that trace. The [paired-query screen](MEASUREMENTS.md#sharing-attention-history-between-neighboring-blocks) kept the current chunk’s arithmetic and met every exactness check. Combined medians rose from 401.70 to 599.82 ms at 32K. All 120 pairs lost. The preceding lookahead variant also lost all 120 pairs. Pause both approaches. Reopen them only with evidence for a different way to remove work. The next hardware decision is whether a different matrix backend can sustain the arithmetic needed for the target on the same precision profile. Each proposal should name the work it would remove and bound the benefit for a whole prompt before consuming device time. Require equality on packed values and check the first divergent layer, then apply the existing two-document and reverse-order tests. Revise the latency forecast if no measured work can close the gap. Evaluate any new arithmetic profile separately.

## The next accuracy decision

The 16-request [cache precision diagnostic](MEASUREMENTS.md#answer-quality-and-regression-checks) improved the archived and project cases with BF16 but lost two correct fields on the newer dictionary. The BF16 peak also crossed 12 GiB. The first predicted ID changed in three of eight pairs. Begin the investigation before native decoding. Keep both current controls intact.

The [single-code check](MEASUREMENTS.md#answer-quality-and-regression-checks) found 24/32 exact answers. The beginning, middle and end of the inputs yielded 9/12, 3/8 and 12/12. Each request for Elm returned Maple’s code. Elm appeared at the same position in all four documents. The [label crossover](MEASUREMENTS.md#answer-quality-and-regression-checks) moved three labels without moving codes. Neither the original name error nor the original location error appeared in the four changed layouts. Dictionary lists rose to 8/8 twice. Logbook lists stayed at 4/8 or fell to 3/8. The unchanged Oak request failed twice. Preserve the original score. A [one-name follow-up](README.md#is-a-name-enough-to-affect-recall) on four new 32K documents found two exact answers for Elm and four for Ash. The unchanged neighbor was correct under both names. Next vary the position independently of the label, then change the surrounding text and code separately. Score each document as a unit.

The [smaller 4-bit groups](MEASUREMENTS.md#answer-quality-and-regression-checks) improved field retrieval but failed the whole-answer rule. At 32K the eight cases rose from 28 to 47 correct fields out of 48. Exact answers rose from four to five because three improved and two regressed. Both regressions emitted labels and repeated part of the answer, exceeding 64 predictions. The peak moved from 10.747 to 10.803 GiB. Do not select this profile or change the 64-channel reference. Record the output prefix, first stop, complete visible text, each field and exact contract in every future comparison. Retain malformed and repeated answers as errors even when a parser can recover all requested fields.

**Where to invest next.** Compare the earliest layer at which attention state or the selected token changes across the precise and compressed cache configurations. On a separate engineering branch, measure the effect of preserving selected historical keys at higher precision only if the trace identifies sensitivity and the added memory fits the budget. Keep the arithmetic profile distinct from the exact path. A different profile must pass a new registered quality comparison with no new field or whole-answer loss before proceeding to unseen cases.

## How to compare engines fairly

The [eight-document AC comparison](MEASUREMENTS.md#earlier-m5-pro-comparison-across-four-configurations) is a separate experiment from the battery targets. Original OS Inference led the first-token times on all eight inputs. It gave two exact answers, MLX-LM gave none and llama.cpp gave four. The original field scorer placed OS Inference at 23/42, one behind MLX-LM. A positional diagnostic kept malformed fields in their slots and placed OS Inference at 28/42, one ahead. llama.cpp scored 37/42 either way. Report both rules and retain the strict check. Each configuration ran once per document. The mix of cache arithmetic, prompt chunking and weight formats prevents assigning differences to the runtime alone.

Run the next comparison in two parts. First, where the components permit, fix the checkpoint, precision, maximum context, compute boundaries, amount of authorized reuse and prompt IDs. Compare each change against its own control. Then compare the recommended configuration of each engine under the same physical memory limit and request stream. Record any unsupported task explicitly. In both parts, count correct tasks per minute and first visible text alongside raw decode rate. A response that reaches its cap before the answer counts as a failed task.

Use the supplied llama.blood study as a workload reference. Measure four simultaneous agents as well as eight, and include staggered arrivals and long private histories. Record model-loaded engine time, transport time and product time separately. Keep warm process restarts separate from cold storage. Published results on a different model, Mac or GPU set no target for our engine. An independent reproduction needs the same software, hardware and inputs.

## From the pilot to a release

Preserve the portable C++ runtime and keep Metal decisions behind the backend interface. Keep streaming and cancellation available through a small Swift surface. The experimental probe accepts synthetic inputs only. Bring an approved change into a branch based on the current public default, with a test that the normal CLI and MLX reference still work. Review the diff against that base, then repeat the stock acceptance checks on the exact packaged revision.

For each release candidate, make a signed build, measure launch to visible answer in Oscilla and verify the opt-in, revoke, deletion and failure paths with disposable data. Repeat the competitor comparison on the same documents and hardware. Report distinct formats, numeric precision, output budget, task scores and skipped cases. Publish a scoped claim only for combinations that passed, with a rollback to the previous reader and a decision record for every experiment.

The [standard Mac comparison](README.md#standard-mac-comparison) passed on the pilot `32e6b3b` and the project-only patch `888664c`. The respective 16K generation ratios of 0.975 and 0.987 leave limited headroom over the 0.97 floor. Pin the release build and repeat on that exact binary. Keep physical footprint separate from sampled resident memory. Treat repeated success on the same input as repeatability. New tasks require new evidence.

## Resume from evidence

Read the latest decision first. Verify the recorded plan and registry hashes before accepting any results. Reproduce the matching control before a new screen. Record the owner, code revision, device, profile, input hash, run order, raw record location, checks, elapsed device time and cost. A pending or failed phase remains visible. Resume only from an untouched registration or create a fresh experiment with a documented reason. Share the decisions with Optimizations and keep one queue per physical device.

At each handoff report the user-visible change, the first failing check, memory and device time, cloud charges and remaining lease where applicable, and the next experiment most likely to change the decision. Classify each feature as integrate, revise, retire or pending. A fresh-read miss leaves the independent reuse and scheduling decisions open.
