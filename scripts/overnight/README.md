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
