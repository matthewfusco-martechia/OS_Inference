# Reproduce a project decision

## Start with the saved results

Use the OS Inference research checkout that contains this file. Run from its top-level directory on a Mac with the original macOS `web2` dictionary for the 32K station task. Select a Python environment with `tokenizers==0.22.2`. The tokenizer file for these two Qwen3-14B checkpoints has SHA-256 `aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4`. The offline audit reads no weight tensors, accesses no cloud accounts and launches no inference process.

~~~bash
export PYTHON=/path/to/benchmark/python
export TOKENIZER=/path/to/Qwen3-14B-4bit-128K/tokenizer.json
bash scripts/project/review.sh
bash scripts/project/review.sh --tests
~~~

The 32K answer diagnostics use three separate comparisons. The original list question remains the scoring control. The [single-station study](../../../Research/ProjectRecall/README.md) changes only the final question for each of eight independent checks. The [cache precision study](../project-quality/cache-precision.md) changes both prompt and decode cache arithmetic. The [group-width study](../../../Research/ProjectG32Check/README.md) changes only the 4-bit **cache** group width and required layout. Model weights retain their original group size throughout.

The offline verifier reconstructs the paired inputs and checks the native test results against the registered source manifest, generated scalar reference, known checkpoint and executable receipts. Rebuilding the source transformations requires the full research Git checkout with `f00d709` available. The following local checks use a separate clean copy of that revision in `BASE`, plus the pinned `mlx-swift` checkout at `7ede4fd6` in `MLX`. They ran separately from the archive tests.

~~~bash
"$PYTHON" -I -B -S Research/ProjectG32Host/test_stage.py --metal Research/ProjectG32Metal/stage.py
"$PYTHON" -I -B -S Research/ProjectG32Metal/test_g32.py --root "$BASE" --mlx "$MLX"
~~~

The offline bundle includes both registered Swift source inputs under `Research/RegisteredSources`. The source regeneration tests for the two alternative attention kernels look there automatically. For a research checkout with a separate build tree, set `LOOKAHEAD_PARENT` to the absolute path of `sourcem5attnl`. Without either location, those two source checks are skipped. All measured attention samples replay independently.

The first command reconstructs the [catalog](catalog.json) from the individual registrations, timing samples and outputs. It checks every entry against the committed copy and rejects unknown evidence. The second command also runs the synthetic tests. These tests include damaged inputs and incomplete trials. The [separate cross-check](crosscheck.md) recomputes project timing and parity from the raw command rows. For example, inspect the `independent_checks.classic` section in the catalog to see the incremental benefit of returning and the total cost of two visits.

Store a trusted copy of the review commit and the printed digest separately. A matching digest detects later edits relative to that copy. The registry provides no independent attestation that a given machine or executable produced an output. A replay checks the submitted counters and records. Only a repeat on hardware measures a new latency.

### What each record contains

| Area | Evidence | Limit |
| --- | --- | --- |
| Fresh prompts | [Scheduling](../scheduling/README.md), [profile](../project-profile/README.md), [operation counts](../project-profile/throughput.md) | Compare only the matched arm in each experiment. Command timestamps can overlap. |
| Attention and projections | [Attention layout](../project-profile/attention-panels.md), [cooperative matrix probe](../project-profile/hot-tensor.md) | Isolated GPU throughput cannot establish a complete first-read win. |
| Answers | [Original 32K scoring](../project-verification/README.md), [wording](../project-quality/README.md), [cache precision](../project-quality/cache-precision.md), [short tasks](../project-heldout/README.md) | Keep malformed digit runs separate from the unchanged positional score. Precision affects both prompt and generation. |
| Repeated work | [Project fixtures](../project-verification/manifest.json), [authorization and recovery](../project-verification/safety-replay.md), [cross-check](crosscheck.md), [independent history replay](history.md), [KV budget](budget.md) | Inputs are synthetic. New processes can still use warm files. A test key provider cannot qualify signed app behavior. |
| Multiple sessions | [Grouped read probe](../project-grouped-decode/README.md), `scripts/project/scale.py`, `arrivals.py` and `layer_chat.py` | Memory sharing, computational grouping and interactive service are separate tests. |
| Default Mac route | [Acceptance contract](../../M1-acceptance.md), `scripts/project/milestone.py`, `stock_suite.py` | The full-precision cache, aligned checkpoint and 32,768 inputs differ from the compressed project profile. |

## Replaying the capacity decision

The [varying-length test](../../../Research/ProjectLengthMix/README.md) reconstructs the original synthetic project, changes the final user question and computes the set of usable full chunks. The CPU replay checks the saved result against the independent reference. Use the optional `--verify-cpp` command in that guide with the exact local patch checkout to reproduce the comparison against the C++ matcher and planner. It must agree on 1,090 requests and three byte totals per request. The first two test-harness attempts ended before the comparison, one on a Python bytes conversion and the next on absent no-model stubs. The first complete match test and the subsequent native budget comparison agreed on all reuse counts.

The [16-scenario test](../../../Research/ProjectCapacity/README.md) counts the extra space needed for a branch replacement while keeping a prior chat and a new chat reserve. The offline review checks the recorded CSV digest against the test source and the two planner source digests. Rebuilding these CPU tests requires a C++17 compiler and the source checkout. They never load model weights or measure process RSS.

## Repeating a device run

Use one exclusive heavy job per physical Mac. Choose a separate, private output directory for each build and trial. Record source and binary hashes before running. Verify input files again at the end. Keep competing inference, builds and app launchers outside the measurement. A rejected attempt keeps its records. Never silently replace a failed measurement. Use a new trial and record the reason if the power source, sample history or model changed.

Use a separate checkout for each of these histories. The [stream record](evidence/stream-check.json) identifies the first integration delta, the executable and the public base. The [follow-up receipt](evidence/admission-check.json) identifies the tightened chat and restore paths.

| Checkout | Scope |
| --- | --- |
| `codex/project-session` from `f00d709` | Research drivers, command traces, synthetic studies, evidence and offline replay. |
| `codex/project-session-pilot` at `32e6b3b` | Bounded project reader on top of the Qwen research branch at `a9fd0ca`. The v7 study and the original five-pair recorder use this branch. |
| `codex/project-review` at `a11e434` | Source-equivalence check on `0771ea3`. Runtime, package and Swift sources matched the research pilot. Includes Qwen experimental projection options. |
| `codex/project-session-review` at `625f871` | First project-only probe on `0771ea3`. It keeps the original command, public Swift entry points and package manifests. The C++ interface adds optional project calls. v8 is the separate registration for this executable. |
| `codex/project-admission` at `888664c` | Preferred review branch. The binary registered as v9 includes `9cc8e66` for reserve and publication controls. Its follow-up changes only the replay instructions. |

The project-only patch deliberately omits experimental projection controls and the public independent-turn option found in the wider research snapshot. Its aligned recorder checks the original command output shape. Its `chat-contract` probe compares deliberate early stop to an explicit cancellation. Run its own `docs/prefill/project-verification/README.md` in a clean checkout before integration. Do not transfer measured latency or release qualification across branches.

### Verify the project patch

In an OS_Inference checkout containing all four review commits, set `PATCH` to the absolute path of the supplied patch. A separate temporary index keeps the active checkout unchanged. The SHA-256 of the exact patch is `f802967c8ab4d4719ee61b1be9431390fc8c786acd60c856c85c8a305e737086`.

~~~bash
(
    set -euo pipefail
    index_dir=$(mktemp -d)
    export GIT_INDEX_FILE="$index_dir/index"
    git read-tree 0771ea38851b0d985e8f996ffb1c15c5da61319b
    git apply --cached --check "$PATCH"
    git apply --cached "$PATCH"
    git diff --cached --exit-code 888664cc3d97e8681d0f29c0c21ce7994b4ffa1b
    rm -f "$GIT_INDEX_FILE"
    rmdir "$index_dir"
)
~~~

The final comparison requires the local commits. A checkout with only the public base can perform the apply check, then review the diff separately. The patch was not pushed or installed in Oscilla.

The registered host is a 48 GiB Apple M5 Pro on macOS 27.2. Use the actual MLX Swift LM checkout at `f7184693987515412daf57f0fc2f4e2066a57524`. The [release pilot guide](../project-verification/safety-replay.md) explains the input sidecar. Each study needs a fresh plan when the host changes. The [M4 job list](../scheduling/m4-plan.json) is pending until a separately approved, time-limited M4 is available.

### Release pilot on a fresh checkout

Use a disposable private directory outside version control for `OUT`. Set `OSCILLA_MODEL_DIR` to the 4-bit 128K YaRN research model, `TOKENIZER` to its tokenizer and `XCODE` to the existing approved Release derived-data directory. Supply the full commit ID in `SOURCE`. Run the device steps under the coordinating host's exclusive lock after checking external power and available memory. The two queue environment variables tell the harness a lock is held. Setting them alone does not acquire a lock.

~~~bash
set -euo pipefail
umask 077
ulimit -c 0
s=scripts/project
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export MLX_LM_CHECKOUT="$XCODE/SourcePackages/checkouts/mlx-swift-lm"
test "$(git rev-parse HEAD)" = "$SOURCE"
bash "$s/check.sh"
bash "$s/build.sh" "$XCODE" audit-serial serial
probe="$PWD/.build/project/audit-serial/project-probe"
"$PYTHON" -I -B "$s/workload.py" --tokenizer "$TOKENIZER" --output "$OUT/fixtures"
pin=$("$PYTHON" -I -B -S "$s/registration.py" register "$OUT/identity" --binary "$probe")
printf '%s\n' "$pin"
mkdir "$OUT/runs"
~~~

The two lengths can run separately. This example shows one. Hold the hardware lock during each variant or chat invocation. The controller releases it between independent phases.

~~~bash
n=8192
phases=()
paths=()
for action in controls restart agents isolation cancel edits short miss repeat reverse chat-forward chat-reverse
do
  label="$n-$action"
  dest="$OUT/runs/$label"
  cmd=("$s/variant.py")
  case "$action" in
    chat-*) cmd=("$s/chat.py" run) ;;
  esac
  "$PYTHON" -I -B "${cmd[@]}" "$OUT/fixtures" "$dest" "$n" "$action" --binary "$probe"
  phases+=("$label")
  paths+=("$dest")
done
"$PYTHON" -I -B -S "$s/registration.py" verify "$OUT/identity" \
    --binary "$probe" --pin "$pin" --phase "${paths[@]}"
stamp=$("$PYTHON" -I -B "$s/evidence.py" --tokenizer "$TOKENIZER" seal \
    "$OUT/runs" "$OUT/result-$n" --revision "$SOURCE" "${phases[@]}")
"$PYTHON" -I -B "$s/evidence.py" --tokenizer "$TOKENIZER" verify "$OUT/result-$n" --pin "$stamp"
~~~

For 32K set `n=32704`. The first step in each request uses prepared token IDs. The launch clock includes the probe and model initialization. The probe records the first visible decoded text separately. No app window is involved.

### Mac and generic iOS checks

In the pilot checkout run `bash scripts/check.sh --strict --full` with the aligned checkpoints. The rerun in `scripts/project/kernel_regression.py` can provide the model-dependent kernel tests through a temporary process-local fixture home. Keep skipped tests open until a complete rerun. The aligned pair recorder `scripts/project/milestone_capture.py` calls the stock comparison and saves raw streams. `scripts/project/milestone.py` checks the sequence, timings, fixed prompts, MLX and engine IDs, and retrieval before the first stop.

The [generic iOS record](evidence/ios-v7.json) stores only artifact digests, compile settings, tool versions and warning counts. The original machine inspected arm64 objects with `lipo` and `vtool`. Offline verification checks the recorded metadata. Repeat locally to establish a new build. Use the pilot source at `32e6b3b`, the pinned dependencies, and full Xcode. No phone or signing identity is required.

~~~bash
set -euo pipefail
cd "$PILOT/Apps/BaselineBench"
xcodebuild build -scheme OscillaSessionKit -destination 'generic/platform=iOS' \
    -configuration Release -derivedDataPath .build/xcode -quiet \
    'OTHER_SWIFT_FLAGS=$(inherited) -DOSCILLA_LM_F718469' \
    CODE_SIGNING_ALLOWED=NO CODE_SIGNING_REQUIRED=NO > "$OUT/ios.log" 2>&1
echo 'Release, generic iOS compile only, success' >> "$OUT/ios.log"
cd "$RESEARCH"
python3 -I -B -S scripts/project/ios_build.py "$OUT/ios.json" --tree "$PILOT" --log "$OUT/ios.log"
~~~

### Standard and research command comparison

For a warmed checkout with the expanded kernel repeat already sealed, time the quick preset under the same shared device lock. Use a fresh private log. This reuses the supplied model directories and a built checkout. Do not include queue wait in the ten-minute measurement.

~~~bash
python3 -I -B -S scripts/project/quick_check.py "$STOCK" "$OUT/quick.json" \
    --tree "$PILOT" --log "$OUT/quick.log"
~~~

The standard Swift command at `888664c` omits the research prefill flags. Its attached [stock verifier](../../../Research/ProjectStockMac/README.md) rejects such flags. The Qwen research variant at `32e6b3b` requires their control values. Both retain the pinned stock comparison and exact prediction gates. Keep the captures in different private directories and report the applicable source and binary identities.

### Controls by device

The [device control review](../../../Research/ProjectSelection/README.md) binds the archived M4 and M5 Pro records separately. The [feed-forward](../../../Research/ProjectBlockBudget/README.md) and [attention](../../../Research/ProjectHistoryBudget/README.md) calculations keep synchronized command times separate from clean measurements. The [adjacent-query trial](../../../Research/ProjectAdjacent/README.md) is a synthetic Metal study. Its timing decision is independent of the compressed project results.

### Targeted project comparisons

* [Natural stops](../../../Research/ProjectStopCheck/README.md) checks the forced controls, direct natural stops and two paired service orders at a 250 ms chat arrival. A provisional result cannot establish p95.
* [Allocator probe](../../../Research/ProjectReclaim/README.md) checks whether releasing unused MLX storage reduces peak memory when an authorized edit must preserve old state. Replay the original ordinary-budget case before this experiment.
* [Ready queue](../../../Research/ProjectReadyCheck/README.md) compares in-order service with at most one younger authorized replacement. The owner explicitly grants release in each sequence. Elapsed waiting for consent is unknown.
* [Fixed public boundary](../../../Research/ProjectAnchorCheck/README.md) compares two fresh profiles and requires exact replay in both loaded orders for the new profile. Changed math is ineligible for the original path.
* [Matched names](../../../Research/ProjectCrossover/README.md) uses four unseen synthetic 32K logbooks and two 8K controls. The control questions distinguish the effect of an edited name from changes in its neighbor.

### Experimental studies

The [deletion experiment](../../../Research/ProjectDeletion/README.md) runs as part of the offline tests. It persists a synthetic deletion request across abrupt process exits. It uses fake callbacks, with no access to an archive or Keychain. The integration host still needs to drain readers and connect confirmed deletion to the correct account and generation.

The [portable scheduler model](../../../Research/ProjectScheduling/README.md) can run independently on a CPU. The research-only `build.sh` uses the same command form with the third argument set to `layers`, `arrivals`, `scale` or `boundary`. The extra modes have no effect on the default CLI. Review the registered input sets in the scripts before running them.

| Study | Run order | Verification |
| --- | --- | --- |
| Latency of verification | Build `serial` and `parallel`. Run `hash_study.py init` and retain the returned plan pin. Run writer `serial`, then `parallel`, with both binaries present. | Each block uses exactly one temporary encrypted archive. Compare both readers, identical input and both writer orders. |
| Full public boundaries | Generate nine fixtures using `boundary.py`. For each of 8,192, 16,384 and 32,768 completed rows, register `boundary_run.py`, then run `controls`, `loaded`, `disk`. | Match predictions and active cache after one missing input ID. Reject a changed compute width. These prompts are one ID longer than the completed prefixes. |
| Single live history | Use the [registered comparison](../../../Research/ProjectEight/README.md) with the ordinary reader, shared histories and complete reset in both orders. | Keep both complete six-run attempts. Compare wait and retained memory with the live history separately from the full replay rate. |
| Session scaling | Register `scale.py` wave `first`, indices 0 through 12. Register `replace`, indices 0 through 11. | Compare serial release of slots, retained private histories and a shared prefix. The separately provisioned control has a different memory allowance. |
| Chat at a boundary | Run 8K controls on the matching binary. Run both `layer_chat.py` orders separately. | The paired screen has too few samples for a tail percentile. |
| Staggered arrivals | With fresh controls for the arrivals binary, run `arrivals.py` phases `screen-0` through `screen-5`. Select only a method that passes the screen. | Confirm the selected method with blocks 0 through 9. Replay the screen and confirmation separately. Require 100 arrivals in each timing arm for a p95 comparison. |

Each driver provides `--help`. Use the matching `replay` action to validate its registered files and preserve the printed evidence digest. Use `pack_trial.py` to seal the five studies above, and `study_exports.py` for wording, precision, short tasks and aligned stock streams. Retain only synthetic inputs, identifiers, model predictions, active-cache digests and timing and memory counters. Exclude archives, encryption materials, weights, executables, diagnostic streams and machine paths.

### Capture one real decode layer

The synthetic group experiment advanced four inputs at both lengths. The next test uses the [private capture](../../../Research/ProjectVectors/README.md) to collect layer 20 of the first decode step from four sequential synthetic requests. The original baseline and the first agent occupy the same slot at different times. The [separate host](../../../Research/ProjectAttentionReplay/README.md) checks the sampled attention values, including a change to just one private tail. The input and output values do not belong in the evidence package.

Build both executables from their pinned staging instructions. Set `CAPTURE`, `BENCH`, `FIXTURES` and `TRIAL` to the two executables, synthetic fixtures and a new private directory respectively. Keep the model directory and queue environment from the project instructions. Use a new directory for each length. The runner validates the ten model inputs before and after and uses transient owner-only storage. Abrupt power loss or an unhandled process kill can interrupt cleanup. Use only the registered synthetic project.

~~~bash
N=8192
C=Research/ProjectVectorCheck/check.py
args=(--fixtures "$FIXTURES" --capture "$CAPTURE" --bench "$BENCH" --evidence-root docs/prefill/project-cycle/evidence)
pin=$(python3 -I -B -S "$C" init "$TRIAL/records" --size "$N" "${args[@]}")
printf '%s\n' "$pin"
lockf -k /private/tmp/oscilla-heavy-inference.lock python3 -I -B -S "$C" run "$TRIAL/records" \
    --pin "$pin" "${args[@]}" > "$TRIAL/verified.json"
python3 -I -B -S "$C" replay "$TRIAL/records" --pin "$pin" | cmp - "$TRIAL/verified.json"
~~~

No measured speed for one attention layer can establish the time to complete four requests. Keep this result separate from agent scheduling.

### Rollback and resumption

Stop dispatching to the experimental reader if any authorization or parity check fails. Drain the affected request, discard its unfinished private state, then authenticate and start a clean read on the reference engine. A revoked owner cannot fall back into the same project. For deletion, preserve the pending deletion identity and keep access revoked until removal succeeds. Dropping a reader alone does not erase its disk state.

The experimental binaries use separate names. Running the original Release CLI restores the reference path without rewriting any checkpoint. For the next cycle first reproduce the previous control, record new inputs and keep the two-device queues independent. Promote only verified combinations of device, prompt range, model and cache precision.
