# Which answers survive shared service?

**Keep the agent answers and list-order test as separate gates.** The [K32-02](../../docs/prefill/project-cycle2/evidence/k32-02/index.json) forced streams for the two 32K project questions give 8/8 positions through the first stop, versus 4/8 with G64. This is one seen project. It provides neither a shared-state test nor evidence that K32 always recovers the final field. No hardware route qualifies here.

| Published G64 request | Natural correct through stop | Forced correct through first stop | Natural prefix hits | Positions and anywhere on one answer |
| --- | ---: | ---: | ---: | --- |
| Agent A | 0/22 | 0/3 | 0 | 0/4 and 2/4 |
| Agent B | 22/22 | 3/3 | 19 | 4/4 and 4/4 |
| Private chat | 24/24 | 3/3 | 0 | 1/1 and 1/1 |

Counts are repeated checks of three requests in the [combined smoke](../../docs/prefill/project-cycle2/evidence/c-smoke-32704-01/index.json), [warm screen](../../docs/prefill/project-cycle2/evidence/w-screen-32704-01/index.json) and [transfer cancellations](../../docs/prefill/project-cycle2/evidence/transfer-32704-01/index.json). The project questions contain 32,704 IDs each. The separate private chat contains 160. The two warm arms each include two solo chats. One cancelled B attempt delivered four callbacks before the successful retry. Two B attempts deferred with zero callbacks and retried successfully after A was released. The two cancelled private chats delivered zero and four IDs with neither retry nor commitment. The table counts each completed retry once. The service roles and attempts remain separate in the output.

Agent A needs **372841 694512 852376 839527**. G64 produces **372854 852376 839527**, then stops. The first code ends in 54 instead of 41, the middle code is absent, and both late and private codes are present one slot early. An empty last slot and a missing last code are different errors. The same failure occurs in a fresh reader and every service replay here matches its corresponding fresh state. These G64 runs never exercise A receiving B's prefix. K32 first differs at prediction index 4 and answers A correctly. B agrees through stop at index 27 and first differs at index 31, outside visible scoring.

Both standalone K32-02 agent pairs ran K32 first. Its measured first-token waits were 54.181 s on A and 51.258 s on B, versus 53.728 s and 50.565 s on G64. K32 allocated 82.5 MiB more for each 33,792-row standalone cache. These are single observations with fixed order. They cannot isolate the cost of a width change or measure service latency to a correct answer.

| One seen [logbook](../ProjectOrderAttribution/README.md) | G64 ordered fields | K32 ordered fields | K32 exact and stopped | K32 empty final slot | K32 missing code |
| --- | ---: | ---: | --- | --- | --- |
| Original | 4/8 | 7/8 | No | Yes | Elm |
| Exchange Cedar and Elm | 4/8 | 8/8 | Yes | No | None |
| Sham swap of Cedar and Oak | 4/8 | 6/8 | No | Yes | Birch |

The K32 original and sham both stop at index 48. Sham already gives Elm in Birch's slot starting at 42. G64 caps at 64 without stopping in all three orders. No continuation after 48 can undo a wrong seventh answer. All comparisons use IDs before the first 151643 or 151645. The original whole-answer test requires exactly the requested space-separated words. Frozen positions use complete six-digit runs. Raw positions keep malformed runs in place. Anywhere credits a distinct expected code at most once. Only an exact answer with an observed stop passes correct_stop. A forced success is evidence about that prefix, not a natural completion measurement.

## Offline use

Run from the checkout root with Python 3.10 or later. No tokenizer, prompts, hardware or model files are needed.

~~~sh
R=Research/ProjectSharedAnswers
python3 -I -B -S "$R/review.py"
python3 -I -B -S "$R/test_review.py" -v
~~~

The reader pins the five public package indexes, their consumed files, the project verification manifest and the order parser from ProjectOrderAttribution/review.py. Only jobs 04, 05, 12–15 are needed from K32-02. Optional packed checks and their synthetic tests use the pinned ProjectSharedPacked/verify.py. Supply the root of docs/prefill with --root if needed.

After complete successful primary replays, optionally append the following triples in parent order. The first alone or the first two together are also valid.

~~~sh
python3 -I -B -S "$R/review.py" \
  --shared "$SHARED_DATA" "$SHARED_PIN" "$SHARED_STAMP" \
  --receiver "$RECEIVER_DATA" "$RECEIVER_PIN" "$RECEIVER_STAMP" \
  --packed "$PACKED_DATA" "$PACKED_PIN" "$PACKED_STAMP"
~~~

The Python entry point is review(root=ROOT, *, shared=None, receiver=None, packed=None) with the same (data directory, plan SHA-256, evidence SHA-256) triples. Absent supplements are null. Each requires its entire authenticated sequence and parent links. A failed, partial or changed bundle cannot supply a success table. Keep its primary failure report. The standalone tests fabricate these three supplements locally. They carry no measurement or registration status.

The supplemental review rechecks numeric IDs and the first stop, complete forced tails, slots, prompt hashes, reported reuse, callbacks, interrupted attempts, matching retries, released and final states. Four cancelled IDs alone cannot identify the agent because A and B share those digits. Role evidence also depends on the registered command, audited slots and subsequent response. Active-state equality applies within a logical cache profile for the same prompt, emitted stream and active length. K32 launches require their own controls including private chat. Only the chat prefix is anchored to G64 across widths. The private path also changes live attention precision. Standalone K32-02 supplies no active state. K32/V64 costs 48,640 bytes per row versus 46,080 for G64, or 88.75 MiB more for 36,352 retained rows. These checks supplement the primary tokenizer, build, authorization, timing and resource audits. They cannot attest physical memory contents or identify a causal operator.

## Next authorized test

First review the matched and crossed histories and the final prompt precision pilots. If the order losses remain and the evidence supports a history effect, one distinct intervention is to preserve **only previously generated** K/V rows in BF16 for this private decode. Earlier tail probes address prompt rows. At native step s keep the current append and prompt arithmetic unchanged, substituting only rows [32704, 32704+s) in attention. No supplied history, answer labels, extra tokens, forced separator or reranking. The first two predictions must be identical. A 63-row side buffer for 40 layers, 8 KV heads and 128 channels costs 9.84375 MiB for K and V, before scratch or binding overhead. Discard it per turn, including cancellation.

Use fresh reference, capture-only shadow and candidate, sham first, then original and exchange, at most nine launches on the same seen requests. Require both controls to reproduce every archived ID and agree on active planes. Bind the candidate to the same prompt state, audit real attention reads and guard memory and swaps. Preserve every previous field, exact answer and private boundary. Stop at the first unsafe trial or incomplete recovery. Require all eight correct through stop in every order. Report any divergence before 42 or 48 separately because its later history has changed. A successful pilot would justify further study only. It would still need fresh service and cancellation controls, latency and memory comparison, and separate authorization before any independent evaluation.
