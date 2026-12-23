# Overnight OS Inference tests

This experiment targets the Qwen3-14B adapter and the native C++ and Metal generation backend on a 24 GiB AWS Mac M4. All inputs are generated. No model or application files need to come from a user's computer during the run.

## Decisions to make

1. Can a new 8,192- or 32,704-token document reach the first token 30–50% sooner with the same output and active cache?
2. Does a different assignment of query heads or different Metal loads and stores improve sustained generation?
3. How close can a smaller allocation come to the fastest path? Compare peak process memory and late-generation memory separately.

## Isolated builds

Start with `3369cc7` in a scratch checkout. Apply [attention.patch](attention.patch), [compact.patch](compact.patch) and [decode.patch](decode.patch) in that order with `git apply`. These changes are specific to the research binaries. The ordinary engine and application do not read the experiment switches. Rebuild the C++ and Objective-C++ engine with Accelerate, ARC for the Objective-C++ sources and the same Metal and MLX dependencies as the [earlier tests](../../docs/prefill/reproduce.md). Recompile the Swift wrapper and CLI and run `scripts/check_split_projection.cpp`. Apply the [cache patch](../../docs/prefill/cache-audit.patch) in a separate copy for diagnostics only.

The host layout below is relative to the existing private M4 workspace. Run from `qwen/`, with the aligned 4× YaRN profile in `profile/` and the pinned tokenizer in `vendor/`. The observer comes from `pbench/fastfreshg2/scripts/long_context.py`. Each named directory under `pbench/` contains a separate `oscilla` executable and the same adjacent resource bundles.

| Build | Purpose |
|---|---|
| `ref` | Original packed implementation at `563f23e` |
| `freshb1` | Column split at `9a5f633` |
| `freshg2` | Four chunks grouped at `3369cc7` |
| `state` | Cache-instrumented version of `3369cc7` with the mode selected at runtime |
| `night2` | All three experimental patches, no instrumentation |
| `nightdiag2` | Same experimental changes plus active-cache diagnostics |

The original cache control uses the diagnostic build with both experimental switches off. The timed original is the separate reference executable. The configuration file and model weights are unchanged throughout.

## Experiments

| Name | Change |
|---|---|
| `history` | Append four chunks of packed K/V once, unpack the prefix once and give each attention call its own original BF16 rows. |
| `front`, `back` | Move the first attention output split earlier or later in the 8K input. |
| `balance`, `joint` | Give the CPU more early output rows as 32K history grows. The joint variant also uses the shared prefix. |
| `panels` | Divide attention queries into panels of up to 1,024 rows, retaining the causal boundary of each. |
| `compact` | Schedule two chunks at a time and resize the CPU projection share to lower the temporary live set. |
| `columns` | Use the original single-chunk CPU/GPU split as a low-memory comparison. |
| `dual` | Split five query heads across two Metal workgroups of three and two, keeping each head's original softmax order. |
| `vector`, `dualvec` | Load query and store partial output vectors four BF16 values at a time. The latter also splits the heads. |

## Selection and checks

The [runner](campaign.py) first compares the digest of all active K/V bytes, all 64 forced predictions, the visible response, prompt IDs, cache size and expected scores on a separate routing task for each length. Measurements with cache instrumentation are excluded from timing comparisons. Trials require no swap-outs, no prior prompt reuse, a complete response, and the expected projection and attention counts.

Two further prompts per length select the fastest prompt mode and generation mode separately. The grouped path stays preferred when a speed difference is under 0.5%. This is a screening choice, not a significance test. The memory comparison favors the quicker of the two smaller designs within 1.25 GiB of the sampled original peak. If neither meets that research budget, the smaller of the two advances. A new pairing of prompt and generation changes must pass a further combined cache and token check.

The final comparison varies execution order and uses new inputs. It alternates lengths and cycles through logbooks, dictionary records, conditional route selection and Python arithmetic. The model never executes code. Each held-out request forces 256 predictions, including any after the first stop. This provides a longer sample of decode performance. Scores use only the visible answer. Compare results only within the same block. The registry of rejected variants persists across restarts. No benchmark automatically enables a change in a shipping build.

## Operating limits

The launch uses an AWS Systems Manager command under the dedicated host's inference lock. The worker runs as the regular Mac instance user, uses the existing offline model and writes checkpoints to `results/night1/` on the host and in the existing private pilot bucket. There are no inbound ports, laptop callbacks or new hosts. `status.json` and `trials.json` refresh after each completed trial. `report.md` and `plan.json` refresh periodically. Individual process samplings stay on the instance.

The target is 9 hours 15 minutes from acquisition of the lock, with a duration check on successful workers. Trial starts stop before the earlier of a bounded runtime and the supplied UTC cutoff. An individual worker has a 900-second timeout, checks free space and swap activity, and can only signal its own process group. Storage pressure, repeated failures, an invalid audit control or a `STOP` file in the run directory can end the campaign early. The existing AWS release guard is independent. The runner has no ability to reserve or extend the host.

Use `python3 -I -B scripts/overnight/assess.py <checkpoint-directory>` on a copy of the three JSON files. The [assessment](assess.py) checks the recorded executable and token hashes, audit results and minimum duration. It reports only blocks shared by all eligible modes, so each row uses the same prompts. The live report can include a partly completed block in one pairwise comparison. Use the common comparison for decisions and retain the individual failures. Add `--save <new-markdown-file>` to save a completed report.

On a prepared instance, run `python3 -I -B -S test_plan.py` to check scheduling and rejection behavior with synthetic fixtures. The `validate` command verifies binaries and generated prompt shapes. The `run` command requires the absolute Unix cutoff and the private results bucket as arguments. Set `OSCILLA_MODEL_DIR` to the absolute profile directory, disable network model access with `HF_HUB_OFFLINE=1`, and use the serial inference lock. Use a fresh output directory for a new experiment. A restart with the same runner resumes saved trials.

## Parallel memory review on the M4

[memory_review.py](memory_review.py) runs in a separate low-priority process on the same host. It reads only completed snapshots. It uses no model, GPU or application session. It checks the sampled footprint arithmetic, the cache allocation, positional scores, exact answers and output agreement against the raw records. It summarizes the highest sampled peak, average resident estimate and the integral of estimated resident GiB over the observed seconds. These sample times include process setup. The comparison uses only shared held-out inputs and excludes any path with a failed check.

The first pass checks every request length from 1 to 131,072 tokens with three capacity policies and replays five synthetic usage patterns. The exercise is paced in small CPU slices. Subsequent passes read new traces about every two minutes. Run with `taskpolicy -b nice -n 18 python3 -I -B -S memory_review.py <run-directory>` on the instance. Supply `--until` with an absolute Unix cutoff and `--bucket` with the existing private pilot bucket for the bounded campaign. The reports are written to `parallel/memory-review.md` and `parallel/trace-review.json`. The monitor stops at completion or its cutoff.

### Cache reset follow-up

The allocation simulation suggests that the current engine can retain a 1,485 MiB K/V allocation after moving from 32,704 input tokens to a fresh 512-token conversation. It projects 90 MiB with reclamation enabled. This is a calculation of buffer size only. It does not show how much physical memory returns to the OS.

The [reclaim experiment](reclaim.patch) applies to a separate diagnostic checkout of `3369cc7` with the cache patch. It affects only the extended 4-bit cache on a new independent request with zero reused tokens. Both a 2× reduction and at least 4,096 fewer slots are required. The change allows smaller buffers and clears unused MLX allocations. It stays off unless the test binary receives `OS_TRIM_RESET=1`.

The [hardware test](check_reset.py) waits for the main campaign to finish successfully and takes the same exclusive inference lock. The scheduled wrapper builds the separate `trimcheck` diagnostic on the M4, then runs the test from the host's `qwen/` directory. Use `--prepare-only` to confirm input and capacity shapes without invoking inference. A real test requires an empty `--output` directory and an absolute `--deadline`. It compares both modes in opposite order at the two input lengths. The sequence includes a long document, an exact repeat, two new short chats and a longer request that forces regrowth in the smaller cache. It requires identical active cache digests and all 64 predictions at every step. The result files report allocated capacity, current process footprint, peak footprint and RSS separately. Treat response times from instrumented builds as diagnostics only. No hardware result should be inferred from the simulation if the test is skipped or fails.
