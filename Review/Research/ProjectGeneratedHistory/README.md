# Does precision of the model's own answer history matter?

This is a conditional, fresh-process diagnostic on **one already seen logbook**. It changes one decode operand policy. Earlier probes preserve selected prompt rows or alter the last prefill query. Matched and crossed histories supply tokens. This probe consumes only its own greedy predictions. It imports no proposed answer, grammar, stop suppression, reranking or private session. Only the external scorer sees expected codes. The three allowed input files are byte-identical to the K32 order-01 originals.

## When to stop

Each action independently replays the frozen order controls and the linked, externally pinned key-only, value-only, and last-query studies. Each earlier study must have exactly a scored sham negative with Birch still missing, valid controls, and intact resource and comparison checks. The query comparison must show an actual attention-output change. A missing, successful, inconclusive or operationally failed parent blocks registration. The owner must review the outcomes and separately authorize any device work. A dry source render does not qualify this study.

For each row below launch **reference, shadow, bf16** in separate processes with one binary. Stop immediately after a failed control or failed candidate. At most nine launches.

| Indices | Order | K32 control before first stop | Required unassisted candidate |
| --- | --- | --- | --- |
| 0–2 | sham | 6/8, Elm in Birch's slot, stop at 48 | Preserve IDs 0–41, recover Birch at 42 and Elm in the last field |
| 3–5 | original | 7/8, Elm absent, stop at 48 | Preserve IDs 0–47, continue at 48 and supply Elm |
| 6–8 | exchange | 8/8, stop at 55 | Preserve all IDs through index 55 |

All indices are zero-based. Require all eight fields exact on each candidate, plain formatting and the same ordinary stop ID at index 55. The frozen scorer stops at the first 151643 or 151645. A separate check retains each official position, raw slot, and code found anywhere, plus strict and visible-answer checks. A failure remains a failure even if later forced IDs contain a missing code. Keep the full 64-ID trajectories, first disagreement through stop, and first disagreement anywhere. No result authorizes deployment, unseen cases, performance claims or overwriting a prior score.

## Changed arithmetic and checks

The same 32,704-token prefill writes the ordinary 4-bit cache with K32/V64. It emits prediction 0. Native step `s=0…62` consumes generated token `s` at `32704+s` and proposes prediction `s+1`. All modes keep the normal affine append, current row, earlier prompt and pass-two reduction. The reference uses the existing first-pass kernel. Shadow and BF16 copy the generated post-RoPE K and projected V after the affine append. Shadow keeps the unpacked affine operands. BF16 replaces both operands immediately before the dot product and accumulation only for `32704 <= t < 32704+s`. The first possible changed prediction is 2. Token 63 is never consumed.

* Reference and shadow must match the archived 64 IDs, including those after stop, and each other on all 240 active planes at 32,704 and 32,767 rows. Their sham states must also match the three earlier reference controls. Every run must retain its original packed prefix through decode and satisfy the native consumed-prefix cursor.
* The candidate must match prefill and both first predictions. The first packed generated row must match both controls. All BF16 words of that row and its sampled affine boundaries must match shadow. Later rows can legitimately change after attention, even before an ID change. Layer 0 projects before attention, so at each decode position its BF16 digest must agree exactly when the consumed ID agrees. The first 63 emitted IDs are hashed and checked against the actual Metal input ring reads across all heads and layers.
* The kernel stamps 624,960 prior K/V row-head pairs and 40,320 boundary pairs. The host checks a rotating channel per head per eligible row against the independent BF16 sidecar and requires untouched padding. Both K and V need at least one observed operand change by the first disagreement or earlier ordinary stop, whichever comes first. Sampling does not attest every channel or establish that a particular changed word caused a prediction. Replay checks metadata, linked digests and counts. It cannot rehash absent GPU memory.
* Packed allocation is 1,643,642,880 bytes. Shadow and BF16 each add 10,321,920 bytes of independent copies plus 10,485,760 bytes of diagnostic stamps per process. No MLX slice is retained. The sampled resident estimate, physical-footprint peak, reported resident size and MLX prefill peak each must be below 12 GiB. These counters overlap. The payloads are separate from the packed allocation and the in-process MLX peak. Sampling can miss brief peaks.
* All 64 callback offsets are DispatchTime nanoseconds from runTurn start. The first stop offset is observed during a forced run. Startup, instrumentation, queued GPU work and final audits preclude natural-latency inference. Keep process wall time separate.

## CPU only

Use Python 3.10 or newer with the frozen helpers, their tests and public order-01 and K32-02 evidence. The optional source comparison renders only in memory.

~~~sh
R=Research/ProjectGeneratedHistory
S=../project-quality2/.build/project/select-k32
python3 -I -B -S "$R/test_study.py" -v
python3 -I -B -S "$R/test_study.py" --parent "$S" -v
python3 -I -B -S "$R/stage.py" --parent "$S"
~~~

Expected stage digest `88046a383aeb663316a941111ac77348a5969286a20ee86716795b8401bb09d5`. The source comparison starts from the pinned selective stage `82da699b…` and regenerates order stage `c29426cc…`. CPU tests use synthetic process receipts and digests. They do not compile Swift or Metal.

## Conditional queue-owner procedure

Use a new private B under .build, fresh working folder D and separate new OUT. XCODE must supply the same pinned release objects and local dependencies as order-01. PY must be the existing isolated interpreter with tokenizers 0.22.2. Use the approved single-device AC lock and supervisor with OS_CORE_QUEUE, OS_LOCAL_M5_QUEUE and OS_REQUIRE_POWER all set to 1, and OSCILLA_MODEL_DIR pointing to the original 128K profile. KD, VD and QD are the three sealed data directories. Supply their plan and evidence hashes from outside those folders.

~~~sh
python3 -I -B -S "$R/stage.py" --parent "$S" --out "$B"
bash "$B/build.sh" "$XCODE"
python3 -I -B -S "$R/stage.py" --parent "$S" --out "$B" --check
T="$OSCILLA_MODEL_DIR/tokenizer.json"
parents=(--keys "$KD" "$KP" "$KH" --values "$VD" "$VP" "$VH" --question "$QD" "$QP" "$QH")
"$PY" -I -B "$R/study.py" init "$D" "${parents[@]}" --tokenizer "$T" --cli "$B/oscilla"
~~~

Record the printed plan SHA externally as PIN before launching. Issue exactly the next index I under the queue. The runner supplies OS_GENERATED_HISTORY and validates the registered stage, binary, ten-file profile, offline flags, device, preflight GPU load at most 15%, AC, zero swap-outs, samples, chronology and attempt chain. No CPU idle threshold applies. Each started index is spent even after process failure or interruption. Never skip or replace an attempt. A torn record fails closed.

~~~sh
"$PY" -I -B "$R/study.py" run "$D" "${parents[@]}" --pin "$PIN" --cli "$B/oscilla" --index "$I"
"$PY" -I -B "$R/study.py" replay "$D" "${parents[@]}" --pin "$PIN" --tokenizer "$T" --partial
"$PY" -I -B "$R/study.py" seal "$D" "${parents[@]}" --pin "$PIN" --tokenizer "$T" --out "$OUT"
~~~

Seal complete or terminally failed series only. A scored failure returns nonzero after writing the replayable export. Keep the evidence_sha256 externally as SHA. Replay with only the pinned scripts, published anchors, earlier sealed exports and tokenizer. No executable, checkpoint, private source tree or device is required. The export retains synthetic output IDs and receipts, excluding raw prompts, text, buffers and paths.

~~~sh
"$PY" -I -B "$R/study.py" replay "$OUT" "${parents[@]}" --pin "$PIN" --tokenizer "$T" --evidence "$SHA"
~~~

Programmatic API from study.py is `Study(tokenizer,(KD,KP,KH),(VD,VP,VH),(QD,QP,QH)).replay(Path(OUT),PIN,SHA)`. Preserve the independently verified parent reports and all failed outcomes separately.
