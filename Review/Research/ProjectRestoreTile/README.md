# Restore ticket vocabulary tile

This source-only comparison is confined to the **2,048-token private foreground ticket** of the unchanged 32,704-token stock restore, command 06 following canonical save 05. It is distinct from the older 128/160-token service, a fitted restore or the edited 09 measurement. No checkpoint, token arrays or native output are included.

[RestorePeak](../ProjectRestorePeak/README.md) placed the job 06 peak sample 59 ms before the ticket's first callback. The stock process peaked at 10,975.986 MiB sampled and 10,592.189 MiB in MLX. Removing every sample in that ticket's pre-callback window could only lower that historical sampled maximum by 217.187 MiB if the other samples stayed fixed. This cannot address the panel maximum. The original uncapped failure and incorrect A answer remain failures. The synthetic foreground fragment has no natural-answer score.

## Scope and arithmetic

The input remains the original agent A prefix of 2,048 IDs, constructed inside the pinned service. A pauses at 32,703 after restoring 30,660 authorized rows. The private ticket uses zero shared rows and its own 2,560-row pitch. The 112.5 MiB paused tail and 112.5 MiB ticket remain charged while that ticket runs. Every layer sees all 2,048 positions. The generated reader still calls the original cache finalization, 240-plane checks, native generation, checkpoints, slot audits and original admission ledger. B starts after A returns.

* No flag preserves the original service path and response shape, including command 05. Only on command 06 at size 32704 can OS_RESTORE_TILE be set to full or tail64. Invalid or empty selections and mismatched jobs fail before loading. After the authenticated restore, the reader arms one foreground operation under its owner lock. Wrong profile, projection geometry, cache shape, missing or repeated invocation, bad output or bad lease is terminal. There is no retry after a touched cache.
* The full arm calls the original nextTokenLogits. The candidate calls the same Qwen3ModelInner over the complete input, including its final normalization. Only its final 64 hidden rows feed the original untied affine4 g64 lm_head, with unchanged 5,120 input columns and 151,936 output columns. This elides 1,984 unused output rows, nominally 602,882,048 bytes of BF16 logits and 3,086,756,085,760 multiply/add operations. These are logical quantities. They establish neither peak reduction nor latency.
* Inspect the pinned MLX LM LLMModel.swift around line 38 and Qwen3.swift lines 157–174 and 202–234. At the 2,048 step there is no preparatory chunk. The untied head receives full hidden states. In pinned MLX quantized.cpp lines 89–118, 827–855, 1075–1090, 1180–1214 and 1903–1916, both widths exceed the matrix threshold. Even the smaller 64-row call has 9,496 candidate 32×32 threadgroups and a split factor of one. If NAX is available, BM, BN, BK are each 64 with an aligned 2,374-column-tile grid. The final 64 rows have identical within-tile indices and no partial rows or changed K partition. Slice offset 1,984 × 5,120 × 2 is page aligned. Source geometry cannot attest physical dispatch. Keep the exact Release inputs, same 48 GiB M5 Pro host and compatible macOS (26.2 or later for the NAX availability check), with no architecture override.
* Both arms explicitly evaluate the consumed final row, copy the native BF16 data, check **every** exponent for non-finites and hash all 303,872 bytes with SHA-256 before argmax. The same row goes to the original argmax. Signed zero differences remain observable. The original closed service has no vocabulary witness. Require digest equality between instrumented full and tail64, and match all 384 forced IDs, active digests, prompts, snapshots, admissions and disk reads to authenticated 06. The 256th foreground ID has no KV row, giving 2,303 active ticket rows. Each agent has 32,767 active rows.

## Reproduction

Run from the research root. The optional source check uses a disposable directory under this folder only. Omitting --parent in the tests skips local checkout composition. Omitting --out in stage.py is a dry check.

```sh
D=Research/ProjectRestoreTile
P=../project-admission
python3 -I -B -S "$D/test_tile.py" --parent "$P"
python3 -I -B -S "$D/stage.py" --parent "$P" --xcode "$XCODE" | shasum -a 256
```

The parent revision is 888664cc3d97e8681d0f29c0c21ce7994b4ffa1b with RestoreCap stage 2ced01d02605878e36f0fef0b5f0be12411ee856f4b6ed0cb1e21b090b8b67d8. The new source inventory is 86a6a9fbf280ba74ea5ed7276a8ab6267cb728b31a0ffb9616f1cf788aa81d06. Canonical stage SHA-256 is eba7417df4b4f340bb6d54180c69a7124a867c77f2acd3a949c81deb9aa563b8.

Only the coordinator may build in a new absolute private S using the approved absolute Release tree XCODE under the original queue. Preserve both parent source copies and compare all 20 Release and six native object hashes with the original before collecting. Never overwrite a prior slot.

```sh
python3 -I -B -S "$D/stage.py" --parent "$P" --out "$S" --xcode "$XCODE"
python3 -I -B -S "$D/stage.py" --parent "$P" --out "$S" --check --xcode "$XCODE"
bash "$S/scripts/project/build.sh" "$XCODE" service serial
python3 -I -B -S "$D/stage.py" --parent "$P" --out "$S" --check-build --xcode "$XCODE"
```

## External collector contract

Use a new registration and the original AC, device, power, checkpoint, fixture, natural-stop authority where applicable, restore owner, encrypted archive, sampler, phase, resource, attempt and terminal checks. Do not infer successful calls from stdout alone. Require a complete replay of rc-32704-01 under the exact PIN and SEAL in review.py including its fresh references. Use canonical save 05 with no flag and command 06 with the original arguments, archive identity, phase descriptor, slot and ordering. Apply the predeclared arm on each registered occurrence, with an independent process each time. No other activation variable or job. Preserve every miss and failure. Reject partial coverage, changes in inputs or state, an unexpected refusal, swap, either observed peak reaching 12 GiB, or any resource failure. Keep the original 192 MiB allocator setting and 2,560 MiB KV budget.

After the original parent capture converts entry_ns to entry_offset_ns, each augmented response contains one extra tile dictionary. Its check_start_ns and check_end_ns are relative to child entry, like turn timestamps. The interval begins after evaluating the final row and includes the copy, finite scan and digest. The added synchronization, common head lookup, guards and validation all remain charged on their applicable clocks. No audit costs may be subtracted.

1. Load review.py with runpy. Use strip_marks(row,n=32704,i=6,arm=registered_arm) to get a clean copy for the existing response and service checks. Retain the augmented evidence. The archive source, registered arm schedule and current plan must be authenticated separately by the supervisor.
2. For every successful augmented command call analyze(rec,reference), using the complete original 06 record as reference. Both records include relative row, phases, elapsed_ns and full trace. This repeats the phase and sample validation and compares the original service fingerprint. chat_first_ns and chat_last_ns end at the first and last forced callback respectively. chat_ns runs through nested completion. All three start at the original ticket offer. done_ns is elapsed from child entry and elapsed_ns is the original process clock.
3. Require the entire registered sequence and one digest across both arms using consensus on the full list of analyzed records. Consensus cannot detect a missing registered repetition by itself. An unequal word, active state or prediction rejects the screen even if argmax matches. No time or physical-memory credit follows from this audit alone. No claim about live arrivals, ordinary chat correctness, cancellation or release eligibility.
