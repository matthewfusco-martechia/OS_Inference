# OS Inference · First project review

**Prioritize interactive chat and two private agents with compatible project prompts.** Test them together on a separate candidate with a switch for each feature. Keep one ordinary live session for a single conversation. Keep persistence optional and disabled by default. Continue the native first-read work against its own targets. The trial uses a 48 GiB M5 Pro, Qwen3-14B 4-bit and synthetic projects. It has no product sign-off.

[Persistent goal](GOAL.md) · [Development plan](PLAN.md) · [Measurements](MEASUREMENTS.md) · [Evidence catalog](catalog.json) · [Replay guide](REPLAY.md)

## Integration decision

Add a preflight check to the research host before widening access. The C++ matcher and allocator agreed with the independent CPU calculation on [1,090 comparisons](evidence/length-mix.json). With the original private notes, two differently worded questions could share computation on 20/240 ordered pairs near 8K and 78/240 near 32K. Near 8K all 240 pairs fit the regular KV budget. Near 32K only the 78 compatible pairs fit. The other 162 must wait or use a safe independent replay after release. These are enumerated synthetic combinations. No user prompts, inference timings or demand estimates enter this test.

On the actual reader, [all 11 short operations](evidence/ceiling-8192/verified.json) completed. [Nine of 11 long operations](evidence/ceiling-32704/verified.json) completed. The other two returned no tokens and preserved the current histories. All 1,280 generated IDs and 20 final digests for the accepted operations matched. The sampled peaks were 10.628 and 12.547 GiB. Even a correct 2.5 GiB allocation limit for cached tokens leaves other parts of the process outside that limit.

The [two long memory pairs](evidence/pool-32704/verified.json) tested returning unused MLX buffers immediately before a private tail allocation. Sampled process peaks moved from 12.396 and 12.377 GiB to 11.585 and 11.578 GiB. The four paired runs reproduced 2,304 predictions, 36 active-cache digests and eight deferrals. The elapsed time changes were +0.95 and −0.30 seconds. The study failed its coverage and allocator checks. One poll was missed in the separate edit control. Active-byte counters changed during eight of 11 post-chunk observations, including observations with no new intervention. The corresponding pre-tail counts were stable. These observations motivated a new test with a wait before both sampling windows. The failed experiment remains in the record.

The [synchronized follow-up](evidence/pool-fence-32704/verified.json) passed the registered memory screen. Both comparison arms waited for GPU completion at the same points. In forward and reverse order, the paired process peaks fell from 12.486 to 11.586 GiB and from 12.356 to 11.577 GiB. Both runs kept the same nine successful operations and two safe deferrals. All 2,304 predictions, 36 digests and 11 sets of allocator counts across the relevant phases matched the checks. No polls were missed. The two 11-operation sequences took 0.92 and 0.38 seconds longer, about 0.40% and 0.17%. The specific edit waited an extra 0.81 and 0.27 seconds for visible text. Test returning buffers when memory is tight. Measure this added delay on unseen edits before recommending a default. A separate diagnostic with a larger allocation still reached 12.92 GiB.

The [interruption test](evidence/layers/verified.json) found a second opportunity. A 250 ms arrival produced a 2.055 s median wait with interruption at a complete chunk and 0.114 s with interruption after two layers. The full workload took 18.70 and 18.93 s respectively. The matched standalone chat took 0.144 s. At this one artificial arrival offset, the GPU may already have been warm. All 896 prediction checks, including forced post-stop outputs, and 14 active-cache comparisons matched. The [six-block follow-up](evidence/arrivals-screen/verified.json) returned median waits of 1.478 s after a complete chunk, 0.184 s after two layers and 0.138 s after one. Chat alone took 0.147 s. It verified 3,840 predictions and 60 digests. Only the one-layer choice advanced. The larger trial below measured p95.

The [generation interruption](evidence/interrupt-01/verified.json) is a separate experiment. A private chat arriving at predicted ID 8 or 20 became visible in 100 or 102 ms, with 1,024 prediction comparisons and 16 active-cache checks matching. The agent that paused reached its natural stop about two seconds later. The serial control ran all 64 forced IDs, including about 1.24 s after the first stop. Measure a real stop-aware queue before claiming the entire saving. Test both cancellation and immediate retry.

### The p95 check at 8K

In [ten blocks of ten arrivals](evidence/arrivals-one/verified.json), the same 41-token private question arrived either alone or during the first 8K prompt chunk while the second agent waited. The 95th-percentile wait from arrival to visible text was 149.7 ms alone and 147.6 ms under load with one-layer interruption. The ratio of 0.986 met the 1.10 ceiling. Dropping any one block gave 0.985–0.990. The longest loaded queue wait was 51.8 ms. All 100 standalone chats and 300 loaded tasks were correct. The runs matched 25,600 predictions and 400 cache checks. The maximum loaded sample was 9.596 GiB. Three polls were missed after final responses, with no other misses.

Advance to different prompts, multiple arrivals during generation, delayed private requests and 32K inputs. Treat the 2 ms difference as evidence of similar latency under this one workload. No signed app or general latency claim follows. These runs used a research build and 64 forced predictions per task.

### Chat while agents generate to their ordinary stop

The [8K](evidence/stop-8192/verified.json) and [32K](evidence/stop-32704/verified.json) trials allowed each request to finish at its first ordinary stop, with 64 predictions as a cap. An independent short chat arrived 250 ms after two agents. On the two 8K pairs, yielding after the first complete prompt chunk moved chat response from 13.80–13.82 to 2.05 seconds. At 32K the wait moved from 56.30–56.35 to 2.12–2.14 seconds. Completion of the last of the three jobs changed by less than one percent in each pair. All 476 loaded predictions and 24 active cache digests matched. The chat was correct. The 32K agent A answer was wrong in the fresh control. Use these results to select a queue strategy, with broader quality and mixed-arrival tests outstanding.

The [dispatch-order trial](evidence/ready-32704/verified.json) allowed one compatible request to proceed when an older one needed capacity. This avoided processing 30,660 IDs twice. The pair used 43.20 and 44.32 fewer seconds of measured service, with the older request finishing 8.67 and 7.48 seconds later. Both orders returned all 13 fields and four exact answers in the fresh controls. The policies required different releases and preserved different final histories. Owner wait was excluded. A fair product comparison needs equal final states and a maximum bypass wait. At [8K](evidence/ready-8192/verified.json) both requests fit, so retain the original order.

### A fixed boundary changes the reference

Allowing a longer private question by holding the public boundary fixed preserved 13/13 fields at [8K](evidence/anchor-8192/verified.json) and [32K](evidence/anchor-32704/verified.json). In the affected question all 27 IDs before the stop matched. The first difference came after both stops, at zero-based index 32 at 8K and 31 at 32K. The forced streams matched on 32/64 and 39/64 predictions respectively. Active cache contents after the forced continuations differed as well. On the alternate profile itself, both loaded orders reproduced its fresh controls. At 32K they processed 37,017 IDs instead of 98,337, with the same final private slots in each order. Exclude the change from the exact route. A separate arithmetic profile would require separate files, controls, multi-turn tests and an explicit product decision.

### Eight histories

In the [single-turn study](evidence/scale-first/verified.json) eight 8K requests finished in 45.44 s with sharing vs 91.07 s after clearing history each time. A 2.5 GiB limit held six independent histories. The seventh request deferred and the eighth was not run on that arm. With 4 GiB provisioned, all eight independent requests finished in 90.82 seconds. The paired comparisons use equal completed work. The shared route stored all eight histories within the 2.5 GiB limit. The service rate relative to resetting grew from 1.02× at one request to 1.40× at two, 1.75× at four and 2.00× at eight. Each tested combination used a separate process. All 51 completed tasks across these arms were correct. This single-turn study had no missed polls.

The [two-turn test](evidence/scale-replace/verified.json) uses an experimental eight-slot reader and a synthetic common project. Eight agents submit two 8K requests each. Sharing 6,144 public IDs finished 16 exact answers in 84.30 seconds versus 183.39 seconds after releasing each history. The rate was 2.18× the serial control. The shared arm retained 1,170 MiB versus 3,060 MiB for eight independent copies using an increased 4 GiB KV budget. This saved 61.8% of all KV and 87.5% of the common prefix. The shared peak reached 10.365 GiB. One memory poll was missed in the eight-agent serial arm. The last request still waited up to 79.42 seconds before dispatch. These runs used one computation lane and 64 forced predictions. The [same requests with the existing live reader](../../../Research/ProjectEight/README.md) isolate the value of multiple histories. The narrow release patch supports two agent slots.

The stronger [live-session comparison](evidence/eight-01/verified.json) found a service cost of 1.05% and 1.32% over the ordinary live reader, in opposite test orders. Both reuse routes processed 38,912 prompt IDs versus 131,072 with full replay. Keeping eight histories used an extra 742.5 MiB. All 96 task attempts were correct. All 6,144 predictions and 96 active digests matched the frozen earlier control. A missed memory poll just after the last response in the first live control failed the strict sampling rule. The complete registration was repeated once and both results remain visible.

The [second six-process comparison](evidence/eight-02/verified.json) reproduced all 96 correct answers and another 6,144 prediction and 96 active-cache matches. The two shared runs took 0.46% and 0.35% longer than the ordinary live route. One memory poll was missed after the last response of the first serial run. Both attempts failed the strict zero-miss rule. Across four matched orders, the 16 requests averaged 182.28 seconds after clearing every history, 83.79 seconds with live reuse and 84.46 seconds with eight isolated histories. The rate gain over clearing was 2.16×. The mean overhead versus live reuse was 0.8%. The largest sampled shared peak was 10.536 GiB. All shared processes had complete samples.

Keep the eight-slot work in research. Return to it after the collector can distinguish a completed child process from a failed live sample without losing exit coverage. Use a new registration and a mixed workload. The original timing, memory and coverage results stay unchanged.

## First decision point

The initial AC tests below used the same model, matrix path, prompt and output budget for each route within a length. The early 8K and 32K readers were built at different revisions. Use the paired comparison at each length independently. The 8K and 32K labels mean 8,192 and 32,704 prepared input IDs.

| Experience | 8K pilot at `d6c41f7` | 32K pilot at `f695179` |
| --- | ---: | ---: |
| Each agent reads the project again | 9.08 s | 48.81 s |
| Two agents share the authorized prefix | 2.55 s | 4.23 s |
| One ordinary live session | 2.56 s | 4.22 s |
| Complete four-request process, independent → shared | 45.69 → 26.23 s | 208.36 → 75.26 s |
| Retained KV, independent → shared | 1,147.5 → 607.5 MiB | 4,320 → 1,687.5 MiB |
| Sampled process peak, independent → shared | 10.14 → 9.68 GiB | 13.01 → 10.85 GiB |
| Fresh project answers correct | 4/4 | 2/4 |

These are the **first-order measurements**. The mean agent clock begins when each request starts and ends at first visible text. It excludes the seed read and queueing. The four-request process includes loading, the seed, two agents, the project chat, forced continuations and audits. There is one loaded model and one execution lane. Both agents keep private histories. A later question still supplies its full prompt and recomputes the private suffix.

For the long project, agent A and B reused the same 30,660 authorized IDs. They waited about as long as an ordinary live session, with the added ability to keep their own caches. The four requests processed 38,836 IDs instead of 130,816. They took 63.9% less process time and retained 60.9% less KV than three private histories without sharing. The extra storage over one live session was 202.5 MiB. Execution in this experiment was serial. A throughput claim for simultaneous generation needs its own test.

### What happens tomorrow

A new process can load an authenticated file and restore only fully verified chunks. The test launched a separate process for every request. File data could still be warm in macOS. The clock includes startup, model initialization, checking the checkpoint, authenticated reads and generation through the first visible text. The app was outside this measurement.

| Project | IDs reused | Fresh | Reopen | Return visit saved | Both visits saved |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8K unchanged | 6,144 | 9.94 s | 5.52 s | 44.4% | 10.6% |
| 8K midpoint edit | 4,096 | 9.19 s | 7.78 s | 15.3% | −2.9% |
| 32K unchanged | 30,660 | 49.30 s | 8.46 s | 82.8% | 34.4% |
| 32K midpoint edit | 16,352 | 50.83 s | 37.29 s | 26.6% | 7.5% |

The initial 32K save wrote 1,347.4 MiB. Its first text appeared at 50.72 s. The process finished at 58.38 s, compared with 52.62 s for a complete fresh process. On the unchanged return, validating the checkpoint took 3.34 s and reading the state took 0.45 s. The 8K save wrote 270 MiB. A single edited return did not recover that initial cost. For a project with many edits, record how often a usable prefix survives before offering persistence.

The reader preserves the balanced compute boundaries. It stops at the first changed chunk and leaves the private suffix and last prediction to the normal path. The first 32K block checked a save and three restored requests against fresh calls. All 256 predictions and four active-cache digests matched. Looking only at reopens gives 192 predictions and three digests. Both totals describe the same block.

### Verification on the same saved file

At [8K](evidence/hash-8192/verified.json) parallel verification saved 919–1,116 ms over sequential verification on six paired reopens. A new process displayed the unchanged answer in 4.55–4.58 seconds versus 9.20–9.36 for a fresh read. After a midpoint edit this moved to 6.82–6.85 versus 9.19–9.62 seconds. All 20 task attempts were correct, 896 forced prediction comparisons matched and 14 active digests agreed. Admit the 8K candidate to cold-file and signed-host testing only. These repeats used warm OS files.

The [32K paired read](evidence/hash-32704/verified.json) preserved 896 forced IDs and 14 active cache digests. A serial and a parallel verifier opened each encrypted file in opposite orders over two blocks. Parallel verification reduced time to visible text in all six pairs by 557–928 ms. Verification itself took 1.80–1.86 s versus 2.76–2.81 s. An unchanged question took 6.48–6.89 s from launch versus 48.92–49.20 s fresh. Changing the middle of the file left 16,352 eligible IDs and took 30.83–30.86 s versus 48.70–49.08 s fresh. The OS file cache was warm.

The combined 32K rule failed. All six agent A observations were wrong, including both fresh controls. These observations repeat one question. Every other trial in the block was correct. Keep the current route. A faster verifier cannot fix retrieval errors.

### One new token after a complete project

A [separate boundary check](evidence/boundary-16384/verified.json) changed the final ID. The loaded live reader showed text after 121.6 ms and the shared reader after 109.1 ms. The disk route took 2.20 s from a new process with warm files. Raising the input length from 16,385 to 16,386 changed the planned width and returned both readers to full computation. All 640 compared predictions and 10 active caches matched. The [32,768-token check](evidence/boundary-32768/verified.json) gave a similar result. A one-token suffix reached first text after 172 ms in the live reader and 154 ms for the shared reader. Launch with restoration took 2.41 s. With a second suffix token the shared reader recomputed the whole input in 49.62 s. The earlier measurement used a larger research allocation. Its retained 2,902.5 MiB would already exceed the v9 KV ceiling. With the old mapping held, a live app enforcing that ceiling would defer, so 49.62 seconds describes the recomputation cost under the earlier test conditions. Another 640 prediction and 10 active-cache comparisons matched. These single observations do not satisfy the aligned Mac milestone or show a new-document improvement.

### What repeated at 8K

The [second 8K build](evidence/v7-8192/registry.json) completed all ten project phases in both route orders where applicable. It finished 69 requests, cancelled two, matched 3,456 predictions and matched 54 cache digests. The independent four-request process took 47.59 and 47.70 seconds. The shared process took 26.56 and 26.32 seconds. A single live history took 26.34 and 25.97 seconds. Prefer the ordinary live route for one history and use verified sharing for separate branches.

Persistence was sensitive to conditions. Across the two builds, the two-visit result for a midpoint edit went from a 2.9% loss to a 2.4% saving. A width mismatch added 24.1% on return and a failed archive added about 31% in the later build. This small sample cannot establish net savings for routine edits. Avoid writing automatically. The same complete prefix saved time in both builds.

In the [short-chat screen](evidence/v7-8192/chat-8192.json), serving the private question at the next completed chunk reduced median wait from 16.10 s to 1.97 s. Total completion time rose by about 0.10 s. Chat alone took 0.14 s. The two load orders matched 1,280 forced IDs and 20 cache audits. The remaining wait under load justifies a finer interruption boundary. The sample cannot estimate a 95th percentile.

### What repeated at 32K

The [same build at 32K](evidence/v7-32704/registry.json) finished 69 operations with two cancellations and matched 3,456 predictions plus 54 active digests. The four-request processes averaged 207.84 seconds with separate copies, 75.10 with sharing and 74.43 with one live history. Sharing saved 63.9% versus independent histories. The mean agent waits were 48.66, 4.21 and 4.20 seconds in the same order. The largest sample in either direction was 13.81 GiB for private copies and 10.85 GiB with sharing. Three samples were missed near process exit over the ten project phases. All other polls completed.

The unchanged project reopened in 7.41 seconds and a midpoint edit in 31.73 seconds. The earlier fresh controls varied from about 49 to 58 seconds, so prefer the same-file comparison for estimating the cost of verification. A width mismatch required all 32,704 rows again. Two of the four core project responses were correct. Editing before or after the midpoint also reproduced existing wrong answers. In the [forced 64-ID chat runs](evidence/v7-32704/chat-32704.json), yielding at a chunk changed median wait from 59.63 s to 1.99 s with 1,280 predictions and 20 digest checks intact. Keep these timings separate from the natural-stop trial above.

### The best measured reuse case

The [8,192-row boundary check](evidence/boundary-8192/verified.json) changed only the final input ID on an entirely shareable synthetic prompt. For 8,193 IDs, visible text took 10.680 s fresh, 109 ms in a live session and 106 ms with a shared prefix. A separate process restored the prefix and returned visible text in 2.124 s from launch with warm files. Each route has a single observation. Adding a second ID changed the balanced width. Every route discarded all previously computed rows and reproduced the same incorrect answer as a fresh read. All 640 comparable forced IDs and 10 active cache digests matched. This narrow case shows the importance of both token identity and compute boundaries.

### Where precision changes the answer

Sixteen fresh runs changed the [KV setting only](evidence/precision/verified.json). On the two archived station tasks, the 4-bit profile recovered 4/16 fields and BF16 recovered 16/16. On the two newer tasks those figures were 16/16 and 14/16. The four project cases improved from 8/16 to 16/16. The project prompts share most of their input, so these are related cases. Weights remained 4-bit in both settings. The BF16 cache increased the maximum sampled resident size from 10.75 to 14.24 GiB. It exceeded the memory budget and lost two previously correct fields. Keep the existing 4-bit KV research control. The ordinary CLI still defaults to BF16.

Three pairs differed on the very first generated ID. [PromptReader](../../../Apps/BaselineBench/Sources/OscillaSessionKit/PromptReader.swift#L419) selects that ID from the prompt logits before native generation. Later differences might also reflect changes during decode. Compare explicit arithmetic profiles separately. Never mix their archives or report a different profile as an exact replay optimization.

A [second experiment](evidence/groups-comparison/verified.json) changed only the 4-bit history group width from 64 to 32 channels. The long control reproduced all 512 previous predictions. Across the eight long prompts the smaller group recovered 47/48 fields against 28/48. It gained 19 fields and lost none. Exact replies moved from 4/8 to 5/8, with three gains and two regressions. The two regressions gave the four correct values with labels and started repeating them before the 64-ID cap. Both had previously given just the four numbers. A user asking for a specific format would see a regression. Keep the existing profile. Single-process peaks were 10.747 and 10.803 GiB. The control and candidate also ran one separate 8K pair.

### When one code is requested at a time

On [four previously used 32K documents](evidence/recall/verified.json), the model answered 24 of 32 individual questions exactly, including 3 of 8 in the middle third. Five errors returned another station’s code. Every request for Elm produced Maple’s code. Elm and Maple always occupied the same two positions. This is a reason to change the label placement in a controlled test. It does not establish that position caused the errors.

The full eight-code prompts produced exactly the same predictions as before, both on opening a document and after the eight follow-ups. The two newer lists were fully correct even though the corresponding individual questions missed three codes. Replacing lists with more calls would not reliably fix the failure.

A [label rotation](evidence/positions/verified.json) moved three names while holding codes and token positions fixed. Neither of the two specific error patterns occurred in the four rotated layouts. The model got all eight single questions on the changed dictionary right and only two of eight on the changed logbook. Both logbook runs lost the unchanged Oak answer. Semantic accuracy was sensitive to the surrounding context. These two documents cannot establish a general cause.

### What went wrong

* **Answer quality.** At 32K, agent A changed the early code and omitted the middle one. The long project chat emitted an extra label and a seven-digit first number. The strict positional scorer gave 8/16 fields across four fresh cases. All four returned the expected private ticket. A restored answer reproduced the error. The older station task still scores 4/16 fields at 32K and 15/16 at 8K. Keep these two test sets separate.
* **Wording test.** [Changing only the last instruction](evidence/wording/verified.json) improved the two archived documents from 4/16 to 5/16 fields, with no perfect document. On the two new documents, the original recovered 16/16 fields and both exact answers. The revision recovered 15/16 fields and one exact answer. Keep the original. Neither the archived misses nor the new successes can stand in for a general accuracy rate.
* **Memory.** The initial archive prototype reached 17.68 GiB. Bounded input hashing removed that spike. Three independent 32K private histories in the later control still reached 13.01 GiB. The 12 GiB single-reader target and the multi-session admission budget measure different things. Count mapped weight pages once, sample throughout the process and disclose both the peak and any sampling gaps.
* **Deletion and cancellation.** The original host could start file work after cancellation. A failed deletion also prevented a retry through the same reader. Follow-up `32e6b3b` rechecks cancellation during reads, asks for authorization after flushing and allows the same owner to finish deletion without reviving inference. Both fingerprint modes passed the same 96 synthetic storage checks. A host still needs to persist pending deletions across a crash and test real platform permissions.
* **Foreground reserve and rollback.** The first Swift reader reserved spare capacity twice when short chat arrived directly. The [revised probe](evidence/admission-check.json) spends the same reservation in both paths. Under a 225 MiB test limit, five ineligible requests deferred and the largest permitted short request fit exactly. The reader now checks authorization and cancellation again after sealing. A cancelled restore could be retried without a reset. Interrupting a different private suffix twice preserved all three original slots. These are synthetic correctness results.
* **Chat wait.** The early 8K interruption screen brought median wait from 16.88 s in FIFO to 2.08 s when the reader yielded after a complete chunk. Chat alone took 0.15 s. Each route ran twice. This shows why a smaller scheduling interval deserves testing.

## Fresh documents still determine the performance ceiling

[The original battery comparison](../scheduling/README.md) measured 9.046 → 8.030 seconds and 48.849 → 43.519 seconds. That saves 11.2% at 8K and 10.9% at 32K. No reuse contributes to those figures. The first checkpoint needs 6.332 and 34.194 seconds, while the 60% goal needs 3.618 and 19.539 seconds. A faster reopened project does not count toward either threshold.

The new clean and instrumented reads on external power attribute about 82% and 60% of summed GPU command time to projections, with attention at 13% and 35%. Commands can overlap. The trace cannot establish memory bandwidth or a hardware utilization ceiling. [The arithmetic study](evidence/throughput.json) estimates that doubling both groups together, with the other costs held fixed, would still take about 4.41–4.46 s and 24.16–24.64 s. These are scenarios based on the AC profiles. The actual target comparison still requires matched input and power conditions.

The first fused residual screen saved one intermediate write. The 8K candidate took 8.457 s versus 8.268 s on its matched control. At 32K, the paired mean changed from 43.952 to 43.926 seconds. The dictionary gained 556 ms and the logbook lost 505 ms. At each length only one of the two prompts improved. Both 64-ID sequences and the separate active-cache audits passed. Retire this change at both lengths. A separate cooperative matrix probe checked 796,917,760 FP32 words across six shapes. None cleared its timing rule. Keep the existing execution path. The [full block budget](../../../Research/ProjectBlockBudget/README.md) also rules out spilling every partial result while streaming the feed-forward block. Prioritize changes spanning several operations that can reduce both projection and attention cost, and reject a candidate when the complete documents disagree with the kernel-only result.

A [new layout for intermediate activations](evidence/frag-02/verified.json) won five or more shapes at each length. Its weighted improvements over the fused path were 0.047% and 0.018%, far below the 1% gate. Retire the layout without a full prompt trial. The [shared attention test](evidence/vectors-8192/verified.json) concerns generation after the prompt. On captured first-step inputs from four sequential 8K requests, GPU time at layer 20 fell from 555 to 519 microseconds in the median. This excludes packing, queueing and the rest of the model.

The [32K layout comparison](evidence/panels/verified.json) lowered the mean clean wait from 43.854 to 43.687 seconds. The logbook improved by 0.358 seconds but the dictionary became 0.022 seconds slower. Prediction, active KV and fallback checks passed. Keep the previous route because only one of the two documents improved.

Trying to overlap the next attention scores with the current block also failed. Across 15 long shapes, the [lookahead probe](evidence/lookahead-01/verified.json) matched the reference values but took 73.6% longer in summed medians. It lost all 120 timing pairs. The [adjacent query-block test](evidence/adjacent-01/verified.json) also matched the reference. It took 49.3% longer across those long shapes and lost all 120 pairs. Pause both approaches. Continue using the resident path.

### Project-only patch

On the [8K trial](evidence/v9-8192/project.json) the mean wait per agent fell from 9.06 seconds with independent copies to 2.56 with sharing. The single live reader took 2.57 seconds. The full process times were 45.67, 26.30 and 26.26 seconds respectively. All five distinct fresh tasks including the edit were correct. The four phases reproduced 1,536 predictions and 24 cache digests. Two cancellation requests left the previous private state available. A single memory poll was missed during a fresh control. No polls were missed in the three agent processes.

On the [32K trial](evidence/v9-32704/project.json) the candidate retained two independent histories. It reused 30,660 public IDs. The mean per-agent time to visible text was 48.63 s independent, 4.20 s sharing and 4.20 s with ordinary live reuse. The full four-operation process took 208.11, 74.83 and 74.60 seconds respectively. It used a 6 GiB test KV ceiling for comparability. Two of the four original project answers were correct. Across the separate controls, private histories, restart and cancellation phases, 1,536 predictions and 24 cache digests matched, with two cancellation requests. One sample was missed near a fresh control process exit. No polls were missed in the agent comparison. This single order checks the narrower patch and its fallback. Use the wider pilot for reverse order and account-isolation comparisons.

The final input checks re-read all ten pinned inputs for the [full reader](evidence/v7.verified.json), [parallel verifier](evidence/v7par.verified.json) and [narrow patch](evidence/v9.verified.json). The full reader bound 24 phase plans and the narrow patch bound eight. The parallel verifier had a separate two-size registration and its file check covered the executable and model only.

### Standard Mac comparison

The [project-only revision](evidence/m1-v9/verified.json) at `888664c` passed the five-pair comparison at each input length. All 2,890 predictions matched MLX. At 16K, generation reached 24.49 versus 24.82 IDs/s. Peak process footprint was 3.96 versus 13.46 GiB, or 29.4%. The metric excludes clean mapped weights and cannot predict the RAM needed to load the model. The live follow-up returned its single exact ID in 176 ms. All five 32,768-input repetitions answered the same three-value question correctly before stopping. The system recorded no swap-outs. MLX emitted the first ID sooner at all lengths, including 46.66 versus 47.22 seconds at 32K. The [strict Mac run](evidence/stock-v9.json) and its kernel rerun covered 144 distinct tests. The [unsigned iOS build](evidence/ios-v9.json) confirms compilation only.

The [aligned 14B comparison](evidence/m1-v7/verified.json) at `32e6b3b` met the stock performance and parity checks. All 2,890 generated positions in 15 paired trials matched pinned MLX. At 16,384 inputs the median decode rate was 24.47 versus 25.09 IDs/s, a ratio of 0.975 against the 0.97 floor. The process footprint was 3.96 versus 13.46 GiB. The ordinary live follow-up reused 16,388 IDs and emitted its single response ID in 172.5 ms. It matched fresh replay. The 32,768-input control recovered all three requested values before the first stop on five of five repetitions. There were zero system swap-outs.

The fresh first token favored MLX at all three lengths. At 32,768 inputs the medians were 46.68 seconds for MLX and 47.18 for OS Inference. This experiment uses the aligned model, standard cache, a different prompt and process footprint metric. Keep it separate from the 32,704-token 4-bit-history trials. Repeating one document five times tests repeatability. Recall on new documents remains a separate question.

The [public-base quick command](evidence/quick-v9.json) took 36.57 seconds on the existing build. It passed 76 tests, skipped 25 and omitted 43 longer checks. Use the full run and expanded repeat for completeness.

The [warm quick command](evidence/quick-v7.json) finished all seven stages in 35.35 s on an existing build. The [full strict suite](evidence/stock-v7.json) also passed seven stages. The first pass skipped 56 tests. The expanded kernel rerun completed all 91 cases, bringing the combined total to 144 distinct cases. Four diagnostic layouts showed numerical differences and stay excluded. The [short-task comparison](evidence/short-v7/verified.json) matched 576/576 IDs with four exact answers, one wrong answer and one completion that used its 96-token allowance before giving an answer. The [generic iOS build](evidence/ios-v7.json) was unsigned and compile-only.

### Is a name enough to affect recall?

In four [new matched 32K logbooks](evidence/labels-01/verified.json), the name Elm yielded two correct responses. Changing the label to Ash in its record and the question gave four. The prompt length, record position, numeric code and surrounding text stayed fixed within each pair. One previous error supplied an unknown number and one supplied the code of another record. The unchanged Hazel question was correct all eight times. The two shorter anchor documents answered correctly with either name. Retain the original evaluation and test a broader set of names and positions. Do not rename user data to fit the benchmark.

### What the earlier comparison supports

The [32 archived runs](MEASUREMENTS.md#earlier-m5-pro-comparison-across-four-configurations) show the original OS implementation returning the first ID fastest on every document. llama.cpp gave four exact answers, OS Inference two and MLX-LM zero. The original and positional field scorers reverse the one-field difference between OS Inference and MLX-LM. Publish the exact scores and both field counts together. A speed result alone cannot select an engine for user tasks.

## What can move forward

1. **Private live sharing** can move to the next guarded test. A wrong owner, divergent cache, changed checkpoint, cancelled branch that mutates a prior answer or any foreign private ticket blocks it. An unrelated project uses its own state.
2. **Encrypted restoration** stays experimental. Repeat the 8K win with cold files and investigate the 32K reference error. Repeat full hits, edits and forced misses. Require safe fallback when files are absent, damaged or incompatible. Keep real cold-file I/O, signed Keychain behavior, crash recovery and app launch-to-display as explicit product gates.
3. **Scheduling** should prioritize a private chat at a verified boundary, then resume both agents. Measure the penalty to agent completion. Repeat the successful first-chunk screen with at least 100 mixed arrivals per condition. Hold grouped reads, continuous batching and eight-agent performance to separate gates.
4. **Precision and task quality** must be reviewed alongside the speed result. Keep the original scoring and record first-stop and truncation separately. Agreement with a flawed baseline is valuable for diagnosing implementation errors and insufficient for a quality claim.
5. **Platform rollout** remains local to research. Keep the normal CLI and MLX route available. Keep macOS UI changes in the existing app workflow. The M4 has its own pending 24-condition plan. No new AWS host was booked for this review. Public availability requires a separate reviewed integration decision.

For the current decision record, use the source revision, control and recorded samples for each [catalog entry](catalog.json). Restore figures, fresh first-token timings and generation throughput answer different questions. The [tests and reproduction steps](REPLAY.md) explain their boundaries.
