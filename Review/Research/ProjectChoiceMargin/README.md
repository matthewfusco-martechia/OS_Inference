# Choice of a digit and a separator at 32K

This observer measures **two greedy decisions on three already scored versions of one synthetic document**. It offers no alternative to the decoder. The ordinary K32/V64 projection, argmax, feedback, prompts, prior outputs and scoring rule stay fixed. A distinct disposable build accepts only the three [order-01](../ProjectListOrder/README.md) input hashes.

| Runs off, on | Question | Archived positional score | Prediction 42 | Prediction 48 |
|---|---|---|---|---|
| 0, 1 | Sham | 6/8 | 7 instead of 2 | Stop after a wrong seventh field |
| 2, 3 | Original | 7/8 | 2 | Stop after seven correct fields |
| 4, 5 | Exchange | 8/8 | 2 | Space, followed by field eight |

Indices start at zero. Each invocation starts a fresh process. Both modes must match **all 64** archived greedy IDs, including the first stop and the forced audit tail. Only output before the first 151643 or 151645 counts for quality. The stop decision itself is observable. Later decisions cannot explain a visible failure. Every accepted pair must agree on all 240 logical cache planes after prefill, on the rechecked prompt prefix and on 240 final planes after 63 decoder appends.

## Interpreting the numbers

The [six measured processes](../../docs/prefill/project-cycle2/evidence/choice-01/verified.json) reproduced every pinned prediction and active cache check. In the original order, stop led space by 3.375 after seven correct fields. With Elm moved to second, space led the strongest stop by 30.75. The separate control already preferred the wrong seventh digit by 4.50 before it stopped. These gaps exceed a single adjacent BF16 step. A leading 2 is compatible with both Birch and Cedar. Count full codes under the original scoring rule. Keep all three questions in the seen set.

Use the replay's pairs array. At index 42, expected_minus_alternative is the first digit of Birch minus the first digit of Elm (IDs 17 and 22). At 48 it is space minus the ordinary observed stop (220 and 151645). Space_minus_best_stop also accounts for the other stop ID. A negative difference favors the competing choice. Winner_minus_runner_up uses the entire vocabulary. Values are raw, rounded BF16 logit differences before greedy reduction. There is no softmax or confidence estimate. Separation describes equality, one adjacent representable step, or multiple BF16 steps with signed zeros folded together. It is a precision diagnostic. Even a close pair does not establish that changing arithmetic will fix a task.

The 48 decision on sham is conditional on an already incorrect prefix. Only original provides the missed-field contrast after a correct seven-field prefix. Exchange changes the requested order and the generated history. No comparison isolates a cause, estimates unseen quality, changes prior failures or earns speed credit.

## What gets copied

MLX emits ID 0. The native engine queues up to two commands, with three token slots and a single logit buffer. Reading that buffer on the CPU after waiting can observe a later step. In on mode only, a Metal blit immediately after the existing argmax in the same command copies the vector and seven witness words before the next command overwrites scratch. Steps 41 and 47 read ID slots 2, write slot 0 and consume positions 32,745 and 32,751. The witness includes position, row count, disabled force word, next slot, argmax result, consumed token and feedback. The two score arrays stay in memory only. Nominal extra allocation is 622,592 bytes on, zero off. Each 311,296-byte page range contains 303,872 score bytes plus 28 witness bytes. Nominal bytes exclude temporary CPU structures, the allocator and normal caching.

The host checks every score for finiteness and independently scans in ID order using strict greater-than to retain the lowest ID on ties. It returns scores and greater/tie counts for ten digits, space and both stop IDs. The other entries contribute only a gap and tie histogram, their maximum and the count of listed IDs preceding the earliest such maximum. Replay independently reconstructs ranks and the winner, rejects lower-ID tie violations, and requires agreement with the copied result, feedback and emitted ID. The payload digest binds the original vector and witness. Export excludes the vector, so replay cannot recalculate its hash or independently attest to the original GPU memory. It trusts the pinned observer and linked objects. Callback times, measured peaks and paired peak differences are diagnostic checks only. Sampling cannot bound every transient.

## CPU checks

From the research root, the first command uses synthetic scores, plane digests, clocks and the three archived prediction streams. The second additionally renders the private source overlay in memory and checks that the projection and argmax text is intact.

~~~sh
R=Research/ProjectChoiceMargin
P=../project-quality2/.build/project/select-k32
python3 -I -B -S "$R/test_study.py" -v
python3 -I -B -S "$R/test_study.py" --parent "$P" -v
~~~

## Supervised build and registration

Only the queue owner builds or launches. Use a new private directory and the original K32-02 Release objects including OscillaKernels.o. XCODE denotes that matched Xcode build directory. Require stage SHA-256 bcefcf8ff6f51f164b89ab0017321180349e96f96da8e713ed7660a2b33fab4c. The manifest records the inspected Argmax.metal.swift SHA for the tie rule. Runtime identity uses the linked-object receipt. No package resolution or production edits are required.

~~~sh
B="$PWD/.build/second/choice-build-01"
D="$PWD/.build/second/choice-01"
OUT="$PWD/.build/second/choice-01-sealed"
PY=../inkling-native/.build-inkling/m5-backends-01/pbench/backend/venv/bin/python
T="$OSCILLA_MODEL_DIR/tokenizer.json"
python3 -I -B -S "$R/stage.py" --parent "$P" --out "$B"
bash "$B/build.sh" "$XCODE"
python3 -I -B -S "$R/stage.py" --parent "$P" --out "$B" --check
"$PY" -I -B "$R/study.py" init "$D" --tokenizer "$T" --cli "$B/oscilla"
~~~

Record the printed plan SHA externally as PIN. With the registered 128K profile and all of OS_CORE_QUEUE, OS_LOCAL_M5_QUEUE and OS_REQUIRE_POWER set to 1 inside the existing exclusive AC supervisor, run one index per acquisition. Set I to the next index, 0 through 5, in order. The collector sets OS_CHOICE_MARGIN internally. Stop on any failure. No started attempt can be reused.

~~~sh
"$PY" -I -B "$R/study.py" run "$D" --pin "$PIN" --index "$I" --cli "$B/oscilla"
"$PY" -I -B "$R/study.py" replay "$D" --tokenizer "$T" --pin "$PIN" --partial
~~~

The inherited process checks include host, disk, ten-file input identity, fresh executable, GPU busy at most 15% before launch, AC, no swap-outs, 360-second process limit, at least two memory samples, 1.5-second maximum gap and only a confirmed terminal poll miss. Sampled peak, resident size, ledger footprint high-water and reported MLX peak must each stay below 12 GiB. A drift or guard failure stops subsequent jobs. A started but interrupted index is spent. A clean incomplete sequence cannot seal. Preserve terminal failures, which exit 1.

~~~sh
"$PY" -I -B "$R/study.py" seal "$D" --tokenizer "$T" --pin "$PIN" --out "$OUT"
"$PY" -I -B "$R/study.py" replay "$OUT" --tokenizer "$T" --pin "$PIN" --evidence "$SHA"
~~~

Use the seal's evidence_sha256 as the independent SHA. The programmatic entry point is runpy.run_path on study.py followed by Study(tokenizer_path).replay(data_path, pin, evidence). Paths are pathlib.Path. Preserve this directory, [the early-key checker and its portable dependencies](../ProjectEarlyRetrievalCheck/README.md), ProjectGeneratedHistory/review.py, the archived order-01 and K32-02 evidence and the pinned tokenizer for replay. Portable tests also use the early-key synthetic fixture helpers. No binary, weights, private source tree or reserved question is needed for replay.
