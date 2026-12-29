# Is the first follow-up paying for a new pipeline?

**Keep stock.** This is a conditional, off-by-default research design for the original aligned 16K BF16 two-turn case only. It does not start, build or authorize a trial. The recorded [424.070541 ms first-text miss](../../docs/prefill/project-cycle2/aligned/verified.json) stands. The original target is strictly below 300 ms.

## Replay and decide

Run from the checkout root with Python 3.10 or later. The first command uses synthetic compiler events over sealed public host rows. The others require the complete, separately sealed [FollowUpCompile](../ProjectFollowUpCompile/README.md) export and its two trusted external digests.

```sh
R=Research/ProjectPipelinePriming
python3 -I -B -S "$R/test_gate.py" -v
python3 -I -B -S "$R/gate.py" "$PARENT_DATA" --pin "$PIN" --evidence "$SHA"
# Only after eligible_for_design=true and separate source review
python3 -I -B -S "$R/stage.py" "$PARENT_DATA" --pin "$PIN" --evidence "$SHA"
```

The gate and tests need only the parent scripts and their archived CPU dependencies. No model, vendor checkout or machine-specific paths enter the report. The optional last command reads the parent's pinned public MLX and app sources, renders the isolated change **in memory**, and prints a source manifest. It writes no files. It needs the same source checkout as the parent's dry step. All three commands leave production, the parent and its registered runs untouched.

## Necessary evidence

[gate.py](gate.py) replays the exact three-row parent with [follow.py](../ProjectFollowUpCompile/follow.py#L174). Missing, unsealed or changed rows are errors. An authenticated negative or inconclusive run returns an explicit refusal. The original test must cross its own threshold. Both diagnostics must perform matching first- and second-turn MLX requests and matching follow-up dispatch counts.

For each subset of split-K, split accumulation and 32-row NAX, require one source-builder, one function and one pipeline creation per family on the follow-up, no prior request and no erasure. Count only driver-source intervals unambiguously nested in that family's builder, plus function and pipeline calls. Within graph-to-prediction, stop credit at the first dispatched command submission. Subtract overlap with other creation calls and GPU intervals by interval union. This deliberately forgoes possible savings after a first unrelated submission.

Require **124,070,542 ns** of first-minus-last difference in both attributable intervals and time to that submission. The first eligible intervals must also cover the actual first miss. Prefer the fewest families, then the largest measured difference. The parent's permissive synthetic example crosses its aggregate threshold and fails this narrower screen. Family clocks cannot prove key identity, driver-cache state or causation. A positive result selects a falsifier only.

## Proposed intervention and controls

[stage.py](stage.py) starts with the pinned instrumented Cmlx and Swift overlays. On the same device singleton it invokes the existing kernel-construction helpers for the selected keys after session creation and the original fixture load, immediately before turn one. It uses no model data, dummy prediction, prompt padding, synthetic forward, new encoder or cache reset. Split accumulation uses two unevaluated one-element array descriptors solely for their dtypes.

The source assumptions are MLX Swift 7ede4fd6, Metal backend files `quantized.cpp` lines 22–52, 852–904 and 1232–1270, `jit_kernels.cpp` lines 641, 1052 and 1288, and `device.cpp` lines 826–938. The device caches library and pipeline objects for the process. A cohort would need fresh isolated processes, with the same reviewed binary for both modes. Explicit `OS_FOLLOW_PRIME=0,1,1,0` selects off, on, on, off. The disposable probe rejects a missing or unknown flag. It retains the original fixed CLI, original 16,384 prompt rows and first completion, 16,388 reused IDs, all 26 new rows, BF16 pitch 17,664 and both original answers. The middle unmodified stock process stays visible in the parent analysis. Earlier runs can affect system-wide driver caches. No cold start is discarded.

[Prime.h](Prime.h) records preparation start/end, process CPU counters, initial and follow-up turn boundaries and process entry through both native returns. It tracks MLX commits during preparation. On a follow-up fast cache lookup it compares the returned pipeline pointer with the selected object created at startup. Only counts leave the process. A new pipeline during the follow-up, any recorded cache erase, a missing direct hit, missing clock, changed command/request count or extra submission invalidates the trial. The existing prompt and replay checks remain mandatory.

**Before physical work**, an independent coordinator must review and bind the generated Swift and Cmlx source inventory, build and object identities, executable, complete parent digests and fixed order to a new registration. Preserve the parent's single-use guards, source and model checks, AC checks, terminal failures, swap checks, original per-child deadline and first-attempt policy. No launcher or live registration is supplied here. An inconclusive or failed panel cannot be retried as stock within a touched session. Keep the unchanged production binary for ordinary use.

## Cost and rejection policy

Use `assess(parent_folder, pin, evidence, rows, trial_pin, binary)` only on a **separately authenticated** complete prospective export. This secondary function checks order, clocks and observations. It cannot prove the supplied trial binary or replace the independent collector. Each row uses the parent diagnostic schema with `arm="phase"` and its physical index 0–3. The collector moves `phase.metal` and `phase.priming` from the follow-up into `trace` and `prime` respectively before the unchanged result checks. Emit no token text, pointers, kernel names or local paths. Preserve all failures separately.

* Keep original per-turn ID and first-text clocks. Record startup and the full preparation interval, standalone follow-up ID and text times with that interval charged once, and entry-to-first-ID, entry-to-first-text and entry-to-follow-up-text clocks. The latter already include preparation. Parent child wall time through exit stays separate. The original visible clock measures the first non-whitespace callback in the probe, not terminal rendering.
* Use process user plus system CPU nanoseconds as a work proxy, with wall duration separately reported. The six readings cover entry, preparation start/end, each turn start and after both turns. Setup includes preparation. These are overlapping views. Driver services, GPU energy and actual joules remain unknown.
* In **each** opposite-order pair, require the control to miss and both raw and fully charged candidate follow-up text to clear 300 ms. Cap attributable benefit by the smallest of raw visible gain, earlier first dispatch submission relative to the graph and removed direct exposure. Require this minimum to reach the original gap and still be positive after charging the entire preparation interval. Also require faster entry-to-follow-up, no first-text regression from entry, and no process CPU or child-wall regression. Equal-cost displacement to startup, unrelated work getting faster or a no-op cannot pass.
* A survivor would justify further instrumentation only. Two pairs cannot establish a tail rate, lower total energy, generalization to other prompts or release eligibility. No thresholds, measurements or deadlines from the original comparison change.
