# Project sessions on the M5 Pro

This branch adds a research executable for Qwen3-14B. The executable accepts a frozen set of synthetic inputs. The CLI and public Swift interface are unchanged from `0771ea3`. Only the isolated probe requests the independent live control. The C++ core adds a project interface and a package-scoped reader. No project is persisted by default.

## What the pilot does

A user can assign two agents separate questions about a common project and ask a short question while the agents are working. All three use one loaded model. The host admits one request to the model at a time. It can pause an agent after a completed prompt chunk to let chat run to completion. The implementation has no grouped decoding, cross-process sharing or interruption inside an active generation.

| Route | What it retains | What to compare |
| --- | --- | --- |
| Fresh | Nothing from an earlier request | One reference per prompt, 64 greedy predictions and a digest of the active cache |
| Independent | A private cache per slot with no sharing | The cost of keeping separate histories on one model |
| Live | One ordinary mutable session | The existing fast route when one history is enough |
| Shared | A read-only project prefix and private tails for two agents and a chat slot | Total time, queue wait, privacy and bytes retained |
| Restored | Authenticated project chunks loaded in a new process | First visible text from launch, with model loading, fingerprinting and I/O included |

The host submits the complete token sequence on each turn. A branch retains its generated and private data for isolation and inspection. A later request recomputes its private suffix. Reusing a previous private answer as a new shared prefix is outside this pilot.

### Where the code lives

* The [C++ owner](../../../Sources/OscillaEngine/ProjectPrefix.cpp) permits one writer and seals completed planes read-only. The [Metal decoder](../../../Sources/OscillaEngine/Metal/ProjectAttention.hpp) reads the prefix and private tail using separate pitches. The ordinary decode route rejects a project-prepared model.
* The [Swift reader](../../../Apps/BaselineBench/Sources/OscillaSessionKit/ProjectReader.swift) preserves the upstream balanced prefill plan, uses MLX for prompts and keeps the final prompt ID for logits. The [host probe](../../../Research/ProjectSession/Probe.swift) times the requests and checks private branch state before and after cancellation.
* The [admission planner](../../../Sources/OscillaEngine/ProjectBudget.cpp) counts the previous slot until commit, a new mapped prefix, temporary chunk rows, paused requests and a chat reserve. A deferred request leaves the committed slot intact. The integration default is 2,560 MiB of KV with a 112.5 MiB chat reserve. The classic pilot explicitly permits 6 GiB of KV on a 48 GiB machine to measure private controls. The **12 GiB sampled process target** applies independently to each measured route. KV admission alone cannot ensure this target.
* The [archive adapter](../../../Research/ProjectSession/AppleArchive.swift), [input lease](../../../Research/ProjectSession/CheckpointLease.swift) and [file operations](../../../Research/ProjectSession/ArchiveIO.cpp) are research-only host code. They are outside the ordinary library target.

### Reuse boundaries

Only an authenticated host may choose the account, project and public token cap. Matching text grants no access by itself. Of 8,192 input tokens, the fixture authorizes 6,144 across three 2,048-token chunks. For 32,704 it authorizes 30,660 across fifteen 2,044-token chunks. Check the entire preceding ID sequence at each chunk. A changed chunk width forces a fresh read. Once an edit breaks a match, recompute that chunk and the remainder. A corrupt record rejects the restore. A clean read requires a valid model and renewed authorization.

One active cache row occupies 46,080 bytes. At 8K each private-only branch needs 8,704 padded rows for this output allowance. The shared route retains 6,144 public rows plus 2,560 private rows per branch. Padding and the unused part of a partial restore count in retained allocation. Compare active rows for equality. Exclude uninitialized padding from the digest.

### Storage and deletion

A signed host must obtain opt-in before constructing the persistence adapter. Private sessions and disabled policy reject writes and reads before opening a file or accessing keys. The experiment passes a transient 256-bit synthetic key through stdin and deletes its unique directory after each phase. It never installs a key in the user's Keychain. The Keychain path remains unqualified until tested in a signed app.

Registration checks ten checkpoint and tokenizer files before and after the campaign. Save and restore also maintain a live lease, validate the two index-listed shards and check the device, inode and byte count of the mapped files. The live-only synthetic routes do not hold that file lease. Checkpoint files must stay immutable while the reader is alive. Discard the entire reader after a model update. Each archive record binds the account, project, model fingerprint, execution profile, generation and record position. Encrypted records cover only authorized complete chunks. Implementations use [CryptoKit authenticated decryption](https://developer.apple.com/documentation/cryptokit/aes/gcm/open%28_%3Ausing%3Aauthenticating%3A%29). The opt-in key adapter selects the [data protection Keychain](https://developer.apple.com/documentation/security/ksecusedataprotectionkeychain) and [device-only accessibility while unlocked](https://developer.apple.com/documentation/security/ksecattraccessiblewhenunlockedthisdeviceonly).

Use a dedicated local, owner-only directory. The quota counts the old entry and replacement at once and refuses excess writes. Evict only an authorized entry through explicit deletion. If a directory sync fails after rename, publication durability is unknown. A successful authenticated read can establish that the current entry is usable. An opt-out should stop pending work, revoke every live reader for that scope and remove the file and key under one exclusive lease. The host must coordinate multiple handles. Retain a deletion error until resolved. Test crash recovery, account switching, lock/unlock, backup exclusion, disk pressure and revocation across processes before accepting real projects.

## Reproduce

Use Apple silicon, the dependencies pinned in this repository and Python 3.10 or later with `tokenizers==0.22.2`. Use the aligned 14B model and 4B regression checkpoint for the Mac milestone. Generate the extended 4-bit Qwen3-14B 128K profile with the existing [long-context procedure](../../mac-benchmarks.md#try-a-128k-conversation-on-qwen3-14b). The campaign rejects a mismatched profile. Set `PYTHON`, `ALIGNED_MODEL`, `OSCILLA_4B_MODEL_DIR` and `EXTENDED_MODEL` to the chosen interpreter and local folders. Use the original aligned 14B checkpoint for `ALIGNED_MODEL`, distinct from the extended one. Run the blocks in order in one Bash shell from a clean checkout. Keep measurements on AC power, with the device idle and one heavy process at a time.

```bash
set -euo pipefail
umask 077
ulimit -c 0
lock=/private/tmp/oscilla-heavy-inference.lock
: "${PYTHON:?}" "${ALIGNED_MODEL:?}" "${OSCILLA_4B_MODEL_DIR:?}" "${EXTENDED_MODEL:?}"
test ! "$ALIGNED_MODEL" -ef "$EXTENDED_MODEL"
export PYTHON OSCILLA_4B_MODEL_DIR EXTENDED_MODEL
export OSCILLA_MODEL_DIR="$ALIGNED_MODEL"
source_commit=$(git rev-parse HEAD)
test -z "$(git status --porcelain --untracked-files=normal)"
lockf -k "$lock" bash scripts/check.sh --strict --full
export OSCILLA_MODEL_DIR="$EXTENDED_MODEL"
export TOKENIZER="$OSCILLA_MODEL_DIR/tokenizer.json"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
lockf -k "$lock" bash scripts/project/check.sh
lockf -k "$lock" bash scripts/project/build.sh
out=.build/project
"$PYTHON" -I -B scripts/project/workload.py --tokenizer "$TOKENIZER" --output "$out/fixtures"
```

The strict build includes the quick comparison. This branch expects the original native command output. Measurements from the separate research CLI with experimental projection fields belong to its own replay tool. Run the five alternating pairs separately with the aligned checkpoints using `milestone.py` below. The [manifest](manifest.json) pins 22 inputs. Run the following for each of 8192 and 32704, writing to a new directory for each experiment. Reuse the exact same executable throughout. Archive traces only after the child process has completed. Never run a second timing job on the same host.

```bash
export OS_CORE_QUEUE=1
n=8192
dir="$out/pilot"
probe="$out/bin/project-probe"
test "$(git rev-parse HEAD)" = "$source_commit"
test -z "$(git status --porcelain --untracked-files=normal)"
sidecar="$out/identity-$n.json"
identity=$(lockf -k "$lock" "$PYTHON" -I -B -S scripts/project/registration.py register "$sidecar" --binary "$probe")
echo "$identity"
if [[ $n == 8192 ]]; then
    lockf -k "$lock" "$probe" "$out/fixtures" 8192 chat-contract stream agent_a
fi
phases=()
paths=()
for phase in controls restart agents isolation cancel short edits miss repeat reverse
do
    lockf -k "$lock" "$PYTHON" -I -B scripts/project/variant.py "$out/fixtures" \
        "$dir/$n-$phase" "$n" "$phase" --binary "$probe"
    phases+=("$n-$phase")
    paths+=("$dir/$n-$phase")
done
for phase in chat-forward chat-reverse
do
    lockf -k "$lock" "$PYTHON" -I -B scripts/project/chat.py run "$out/fixtures" \
        "$dir/$n-$phase" "$n" "$phase" --binary "$probe"
    phases+=("$n-$phase")
    paths+=("$dir/$n-$phase")
done
lockf -k "$lock" "$PYTHON" -I -B -S scripts/project/registration.py verify "$sidecar" \
    --binary "$probe" --pin "$identity" --phase "${paths[@]}"
"$PYTHON" -I -B scripts/project/report.py --tokenizer "$TOKENIZER" "${paths[@]}"
"$PYTHON" -I -B scripts/project/chat.py replay "$dir/$n-controls" \
    "$dir/$n-chat-forward" "$dir/$n-chat-reverse" --tokenizer "$TOKENIZER"
```

The 8K stream contract uses the first 2,050 prepared agent tokens and a separate 41-token chat. It checks a deliberate early stop against direct two-token controls, then cancels a replacement of each private history during the second token callback. Both branches must retain their committed cache digests. The check uses a synthetic owner and has no role in the latency comparison.

Two more contracts exercise pressure and cancellation. Run them serially after registering the same binary. The first uses an explicit 225 MiB KV ceiling to leave exactly 112.5 MiB for a private foreground turn. Direct and interrupted chats must agree, five ineligible or over-budget requests must defer before emitting anything, and a full slot cannot be overwritten while another live allocation occupies its space. Only private foreground requests in slot 2 with zero public allowance, at most 2,048 input IDs and at most 256 output IDs can spend the reserve.

The second contract cancels a restore immediately after sealing a partially populated mapping, then retries without a reset. Its disposable synthetic records never enter inference. It then resets and creates three distinct private histories with actual prompts. Replacing one history is cancelled after the final private prefill chunk and again during decode. Check all three hashes after each interruption and check the successful retry against the direct control. The seal hook is available only in the standalone probe build.

~~~bash
lockf -k "$lock" "$probe" "$out/fixtures" 8192 chat-capacity capacity agent_a
lockf -k "$lock" "$probe" "$out/fixtures" 8192 chat-isolation isolation agent_a
~~~

The replay verifier is pinned to the original 48 GiB M5 Pro and OS version. Register different hardware separately before evaluating it. The fresh reference uses identical prompt arithmetic. It is independent of the native experimental projection screens. The chat workload uses a 41-token question arriving 250 ms after two agents. The question has no shareable prefix. All requests force 64 IDs even past a stop token. Score the visible answer before the first stop, and check every ID and active cache row separately. Earlier audits remain inside the time subsequent requests wait. Short screens cannot estimate p95.

### Freeze and verify local evidence

```bash
test "$(git rev-parse HEAD)" = "$source_commit"
test -z "$(git status --porcelain --untracked-files=normal)"
dest="$out/verified-$n"
pin=$("$PYTHON" -I -B scripts/project/evidence.py --tokenizer "$TOKENIZER" \
    seal "$dir" "$dest" --revision "$source_commit" "${phases[@]}")
"$PYTHON" -I -B scripts/project/evidence.py --tokenizer "$TOKENIZER" verify "$dest" --pin "$pin"
```

Record the source revision when the executable was built. The example assumes that revision is still checked out. Keep the generated registry hash, the separate ten-file `$sidecar` and its `$identity` digest outside the bundle. The hash detects changes relative to that record. It supplies no independent proof of which machine executed a job. Raw stderr and scratch state stay private.

Inspect the individual length entries in `project.json`, including `fresh_quality`, `pending_phases`, `missing_fresh`, failures and the sampled memory observations. A one-length export is a diagnostic subset of the campaign. An intact bundle can still describe wrong answers or an excessive memory peak.

### Aligned Mac milestone

With the Release build and the original aligned model, use a fresh output folder and a separate exclusive interval. These checks use 16-bit history and different prompts. Include recorded failures in the decision. If `capture` exits early under `set -e`, run `replay` separately on the saved files when present. A missing stream or report keeps the gate open.

```bash
export OSCILLA_MODEL_DIR="$ALIGNED_MODEL"
mkdir "$out/aligned"
lockf -k "$lock" "$PYTHON" -I -B -S scripts/project/milestone.py capture \
    --output "$out/aligned/report.json" --raw "$out/aligned/streams.jsonl"
"$PYTHON" -I -B scripts/project/milestone.py replay "$out/aligned/report.json" \
    --raw "$out/aligned/streams.jsonl" --tokenizer "$OSCILLA_MODEL_DIR/tokenizer.json"
```

### Rollback

Stop accepting project work. Cancel the current turn, wait for GPU drain, release all project readers and use a new normal `PromptReader` with the original model profile. Only a recoverable archive miss or rejection permits replay. Revalidate the live lease and authorization and reset all provisional rows before rereading the supplied tokens. A revoked or denied request stops immediately. A changed checkpoint requires reloading a verified model. Defer a request rejected for memory and discard a cancelled turn. If the problem concerns isolation, disable sharing and persistence for the entire scope. Explicit forget also removes stored entries and keys. A rollback must never re-enable storage consent.

The host must distinguish an intentional early end from cancellation on both agent and chat streams. Returning `false` from the token callback ends a successful stream. To cancel and roll back, signal the task or latch the cancellation flag before returning, and keep it set through the final post-decode checks. The [existing Mac acceptance gates](../../M1-acceptance.md) still apply.
