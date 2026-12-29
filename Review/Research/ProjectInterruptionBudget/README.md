# Which part of a delayed prediction can yield?

The [ten-layer 8K screen](../../docs/prefill/project-cycle2/evidence/y-screen-8192-01/verified.json) already rechecks the inbox immediately before the final submission in **both** arms. The split arm also checks before and after layers 10, 20 and 30. The final ten layers, vocabulary projection and token feedback then travel together. A second identical hint cannot interrupt that command once submitted.

## What happened at callback 16

These are measured host-clock intervals in milliseconds, rounded. The deadline is 22 ms after the original signal. The autonomous producer wakes on its own thread. The queue covers submission to claim, including the agent's actual drain. Service starts at the private claim. Callback includes CPU checks and dispatch in addition to native work. None of the intervals measures isolated GPU time.

| Sealed index | Arm | Due to submit | Submit to drain | Drain to claim | Claim to first callback | Claim to visible | Due to visible | Drained ID |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 04 | full | 10.025 | 4.682 | 0.019 | 175.335 | 175.347 | 190.074 | 17 |
| 05 | quarters | 10.014 | 4.350 | 0.018 | 175.788 | 175.798 | 190.180 | 17 |
| 11 | full | 5.016 | 19.514 | 0.018 | 219.644 | 219.654 | 244.202 | 17 |
| 10 | quarters | 10.020 | 5.217 | 0.019 | 175.500 | 175.513 | 190.769 | 17 |

The first comparison lost 0.106 ms. The second saved 53.433 ms. In that second comparison, 44.142 ms came **after admission**, 14.295 ms came from a shorter queue and producer lateness cost 5.004 ms. Both agents delivered ID 17. Neither pair met the interruption rule. The split receipts landed 7.378 and 6.601 ms after the final precommit checks. There were only 2.372 and 3.402 ms left before ID 17. Both callback-8 pairs did interrupt during the second ten-layer block. The original 2/4 decision stands.

The earlier immediate-sender screens support the distinction. At 8K, one outstanding step reduced mean decode queue from 104.07 to 43.29 ms in the [warm comparison](../../docs/prefill/project-cycle2/evidence/w-screen-8192-02/verified.json). A precommit recheck reduced its own [paired queue](../../docs/prefill/project-cycle2/evidence/v-screen-8192-02/verified.json) from 36.64 to 1.84 ms. At 32K the corresponding [warm](../../docs/prefill/project-cycle2/evidence/w-screen-32704-01/verified.json) and [precommit](../../docs/prefill/project-cycle2/evidence/v-screen-32704-01/verified.json) comparisons were 105.43 to 58.77 ms and 49.65 to 4.24 ms. Both precommit screens hit all four encoding windows and failed their peak condition. These are separate panels. They cannot supply a control for a delayed submission.

## One bounded change

The new 8K G64 candidate checks after 20 layers and again **after 40 layers and final normalization, before the vocabulary head**. Each block drains before the next hint. The ordinary full arm has exactly the existing depth-one final hint. Both arms retain the same precommit check on their last command. On normal completion, the layer-40 output remains in the same native scratch while the separately submitted projection reads it. The projection and argmax alone write prediction and feedback. On interruption no activation is retained for the foreground. A successful continuation starts from the last delivered seed, recomputing all unfinished private rows from layer one, even after 40 completed layers. The original admission, checkpoint lease, private ownership, pending hint, terminal cancellation and post-drain validation still apply.

The [overlay](stage.py) pins the existing ten-layer stage, changes only the cut condition inside MetalBackend.mm, records the actual layer passed through the C++ guard, and keeps the three timing fields for each completed block. It rejects malformed or missing block records during replay. The new arm requires the separate opt-in, depth one, an empty ring, the initial segment and the supported packed model. The control never splits. The resumed segment remains depth two. The sender's deliberate delay is guarded by the research compile flag. The ordinary checkout is unchanged.

**The prior trial did not time layer 40 separately.** A sensitivity check sums the three observed host submission-to-completion spans on each missed step and adds a fourth equal to its shortest or longest prior span, dropping all host gaps. This places a hypothetical completion only 0.412–0.520 ms or 1.477–1.614 ms after receipt. This is a narrow opportunity. Combining blocks, scheduling jitter or a different final-layer cost could remove it. Only a newly recorded layer-40 witness can establish coverage.

| Across four loaded jobs | Prediction commands | Extra partial commands A / B | Total | Redone layers |
| --- | ---: | ---: | ---: | ---: |
| Sealed full | 220 | 0 / 0 | 220 | 0 |
| Sealed quarters | 220 | 142 / 324 | 686 | 40 |
| Proposed, if both checkpoint targets hit twice | 220 | 94 / 216 | 530 | 120 |

Totals count the two native agent decoders only. They include speculative terminal work. Every completed partial command counts even when the token is abandoned. The proposed scenario would reduce partial submissions by 156 against quarters while adding 80 redone layers. It still adds 310 commands and 120 layers relative to full. The second agent keeps its ordinary eligibility. The code assumes no advance knowledge of who will receive a request.

## Registered decision

Use one binary and sixteen processes, in the prior order with signal ordinals 8, 16, 16, 8. Each block pairs both arms under load and alone, reversing arm and idle ordering as before. The producer waits until the original signal plus 8 or 22 ms. No waiting is added to the reader. Preserve every late submission. A missed or post-window request gets no interruption credit.

- A pair must have a full-control receipt between the return from submission and the next token, with detection beyond the target. The candidate receipt must land at or after return from submitting the block and before confirmed completion, with immediate detection at that boundary and the original ordinal. Signal 8 needs layer 20. Signal 16 needs layer 40. This is a host bracket, without any claim about command execution on the device.
- Demand strictly shorter time to drain from **both** submission and deadline, shorter time to private claim from both clocks, and shorter waits to visible output from both clocks. Sender or service variation alone cannot pass. The clock breakdown includes lateness, receipt, hint, drain, private claim, callback and visible text.
- Require at least three wins spanning both ordinals, at least 10 ms mean scheduled saving including misses, and actual in-generation service and resume in every loaded arm. Mean last-delivery cost may grow by at most 5%. Sampled residency, MLX high water, process lifetime RSS and process lifetime footprint must each stay within 2% of control maxima separately for direct and loaded runs.
- Retain all prior checks on ownership, grants, memory, one ticket, depth, completion, no missed samples, no swap-outs, sampled residency below 12 GiB, and identical natural predictions and active digests. Require all 32 answers correct, 560 delivered IDs, 32 matching active states and 112 separately counted warm-up IDs. The trial cannot qualify a release or the 1.10× p95 target. A miss provides no reason to advance to 32K.

## Reproduce

Run from the research root. The [diagnostic](review.py) authenticates the five published indexes and all referenced data, then reconciles reported waits with the raw clocks. The default tests require only Python and published synthetic data. The optional C++17 test uses the generated gates and the existing fake device with both new cut points. It simulates overwrite, an aborted resume, a device failure at each boundary and invalid ring state. It cannot establish Metal correctness or latency.

~~~bash
R=Research/ProjectInterruptionBudget
BASE="$PWD/../project-before-commit"
python3 -I -B -S "$R/review.py"
python3 -I -B -S "$R/test.py" --base "$BASE" --native
~~~

The following commands are reserved for a separately supervised experiment. Use native source a61274113d180e1e5567b6edd9ad4be4ddcefcc8, the approved exclusive AC queue and pinned Release dependencies, the original synthetic G64 fixtures, and new private OUT, D and SEALED directories. Stage SHA-256 must equal f04c5edca84713376755000b075608f0da0c52a8a1b266365b47becdee8f5a0a. The [study adapter](study.py) uses the existing [sender driver](../ProjectPathCheck/sender_study.py) and all original warm and veto checks. It selects OS_PROJECT_INTERRUPTION_BUDGET=1 with OS_PROJECT_VETO set to full or postnorm. Its marker is PROJECT_INTERRUPT.

~~~bash
set -eu
python3 -I -B -S "$R/stage.py" --base "$BASE" --out "$OUT"
bash "$LOCK" bash "$OUT/scripts/project/build.sh" "$XCODE" postnorm veto
python3 -I -B -S "$R/stage.py" --base "$BASE" --out "$OUT" --check
probe_live() {
    bash "$LOCK" "$PYTHON" -I -B "$R/study.py" "$@" --tokenizer "$TOKENIZER" \
        --native "$OUT" --model "$OSCILLA_MODEL_DIR" --fixtures "$F" \
        --binary "$OUT/.build/project/postnorm/project-probe"
}
probe_live init "$D" --n 8192 --profile screen > "$D.begin"
PIN=$(tail -1 "$D.begin")
# One unspent index I from 0 through 15 in order. Preserve any interruption.
probe_live run "$D" --pin "$PIN" --index "$I"
"$PYTHON" -I -B "$R/study.py" partial "$D" --tokenizer "$TOKENIZER" --pin "$PIN"
# After all 16 verified observations only.
"$PYTHON" -I -B "$R/study.py" seal "$D" "$SEALED" --tokenizer "$TOKENIZER" --pin "$PIN" > "$D.stamp"
"$PYTHON" -I -B "$R/study.py" replay "$SEALED" --tokenizer "$TOKENIZER" --stamp "$(cat "$D.stamp")"
~~~

Keep the registration and evidence digests independently. Do not repeat spent indices. An interrupted or failed attempt retains its original files and cannot substitute a later run.
