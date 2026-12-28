# Independent chat sender

The [earlier contract](README.md) synchronizes callbacks to force specific interleavings. This separate research host sends one private question from a different thread. A background callback can wake the sender. It never waits for that thread to send. A second agent is already waiting in the host queue. Both agents and the chat turn end at their first ordinary stop or at a cap of 64 predictions.

## Registered arrivals

* A direct chat opens and uses a private slot alone. The wait starts just before submission.
* For arrivals during the prompt, an independent sender waits until a monotonic deadline measured from opening the first agent's service window. Both the scheduled and actual submission clocks are preserved.
* At a generation arrival, a token callback releases a one-way signal. The producer then attempts to submit. If generation stops before the requested ordinal, the producer is notified after the first agent returns. A late attempt and any subsequent deferral are retained. An authorized off-window refusal can be retried once directly. No accepted or cancelled request can be retried.
* The first and second agent have distinct grants and only their first 6,144 or 30,660 prompt IDs are shareable. The foreground uses an entirely private 128 or 160 ID prompt. One device lane runs the model. The response timer includes observer overhead and the publication path includes active-cache checks.

The nine-process pilot at each input size uses two direct controls, prompt deadlines at 250 and 1,250 ms, generation signals at IDs 8 and 16 and three boundary cases. Deadline zero tests the first eligible admission. ID 20 tests the point near the long reference's stop at ID 21. ID 64 cannot occur before either registered first stop. It exercises the late-arrival path. The 32K first agent is already wrong in isolation. Its 21-ID answer and the correct second agent and foreground answers remain independent references.

## Promotion rule

For each profile, require all jobs, exact token streams and matching active cache state. Reject private markers from any other request. Reject swap-outs, missed samples and sampled process memory at or above 12 GiB. The four ordinary arrivals must be served by the first agent at the intended stage. Generation service must involve a genuine resumption after the private chat. Timing remains descriptive for the pilot.

For prompt and generation separately, the next stage uses 100 matched direct and loaded pairs in alternating orders, split into ten blocks of ten. The prompt permutation covers 100 deadlines from 50 to 1,436 ms. The generation condition has 50 arrivals at each of IDs 8 and 16. For each clock, compute the 95th ordered duration out of 100 in each arm. Require each loaded p95 to be no more than 1.10 times its direct p95. Publish the slowest background completion and sensitivity to removing each block. No late or deferred run may be silently excluded. These are dependent repetitions on one synthetic workload and one machine.

## Reproduction

Use OS_Inference revision 9f17222ff54424e67bccfbd1bca74d44f76f4cf0 and the host variables in the [combined setup](../ProjectCombinedCheck/README.md). Set S to the host checkout, P to its private executable, N to 8192 or 32704, D and OUT to unused directories, and R to Research/ProjectLiveCheck/interactive.py. Use the same release objects and local 128K checkpoint. All reference payloads already exist in the research checkout. Keep each registration digest PIN separate from its measurements. Never write an observation twice. Retain failures in their own folders.

~~~bash
bash "$LOCK" bash "$S/scripts/project/build.sh" "$XCODE" interactive interactive
P="$S/.build/project/interactive/project-probe"
bash "$LOCK" "$PY" -I -B "$R" init "$D" --n "$N" --profile pilot --native "$S" \
    --tokenizer "$T" --model "$M" --binary "$P" --fixtures "$F"
# Record the registration, then run the registered indices in sequence.
for i in {0..8}; do
    bash "$LOCK" "$PY" -I -B "$R" run "$D" --index "$i" --pin "$PIN" --native "$S" \
        --tokenizer "$T" --model "$M" --binary "$P" --fixtures "$F" || break
done
"$PY" -I -B "$R" seal "$D" "$OUT" --pin "$PIN" --tokenizer "$T"
# Record the printed archive digest as STAMP.
"$PY" -I -B "$R" replay "$OUT" --stamp "$STAMP" --tokenizer "$T"
~~~

For a qualifying follow-up use profile prompt or generation and indices 0 through 199. Each launch rechecks the binary, native source inventory, model and fixtures. A final handshake lets any pending memory sample finish before the host exits. The seal contains normalized relative times, synthetic job data, recorded samples and SHA-256 receipts. It excludes the host executable, raw diagnostic logs, KV payloads, weights and user data.
