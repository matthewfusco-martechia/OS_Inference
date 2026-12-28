# Fresh K32 and V32 cache audit

The original [precision screens](../ProjectSelective/README.md) saved predictions and allocation sizes. They cannot show that two applications of a given recipe write identical active cache bytes. This separate diagnostic reruns **only the two previously seen project baselines** for one registered arm. The four fresh processes use 8,192, 32,704, 32,704 and 8,192 input IDs in that order. Every output must match all 64 forced predictions from that arm of the earlier screen, including predictions after a stop.

## What the probe measures

* The stager starts from the pinned asymmetric probe. It instruments only PromptReader.swift, Oscilla.swift and Command.swift. It leaves the earlier executables, native engine, kernels and arithmetic unchanged. The prompt allowlist shrinks to two hashes. No turn reuses cache state.
* After evaluating the prompt logits, the probe hashes the active rows of the 240 borrowed planes. Once synchronous decoding has completed, it hashes the same prefix again, checks that it is unchanged and fingerprints the final cache. The native prefix must match the input plus the first 63 generated IDs. The 64th prediction has no subsequent evaluation.
* For each layer, the plane order is K codes, scales, biases, then V codes, scales, biases. The 4-bit codes occupy 64 bytes per head per token. Each coefficient plane takes 8 bytes for a group of 32 or 4 bytes for 64. Both layouts use 48,640 bytes per token across 40 layers and eight KV heads. The header binds the checkpoint, exact input SHA-256 including newline, lengths, geometry and both group widths. Each plane hash includes layer, role, byte width and active bytes in head-major order. It excludes padding at the end of every head. The root binds the ordered list of plane hashes.
* The probe reads one plane view at a time and verifies its pointer and extent against the borrowed engine buffer. It keeps digests only. The device checks the actual buffer contents. Offline replay checks the metadata, reconstructs both roots and compares the two measurements plane by plane. It cannot derive a plane digest from missing raw bytes or establish that a repeatable state is numerically correct. It makes no comparison of digest equality across profiles.

## CPU tests

Run at the repository root. Python 3.10 or newer suffices for the synthetic replay. The optional Swift test runs only the tiny procedural fixture through CryptoKit.

~~~bash
R=Research/ProjectActiveKV
python3 -I -B -S "$R/logical_test.py" --swift
python3 -I -B -S "$R/audit_test.py"
~~~

The tests cover padding, each plane role, first and last active bytes, swapped widths, missing or stale metadata, cross-language digest agreement, prior-arm selection, changed inputs, mutated post-stop IDs, a different but internally consistent final layer, process overlap, swap and the memory threshold. No checkpoint or real trial record is needed.

## Separate build and registration

Only the device queue owner performs these steps. Use the same pinned source blobs and Xcode Release dependencies as the earlier screen. Set PY to the existing interpreter with tokenizers 0.22.2, OSCILLA_MODEL_DIR to the registered Qwen3-14B-4bit-128K directory and XCODE to the earlier Xcode build tree. Set OLD to the prior **screen records directory** for the chosen arm. OLDPIN and OLDSHA are its externally recorded plan_sha256 and evidence_sha256. Use a frozen directory including at least the first four records and no unfinished attempt. A later failure on another input still counts against that screen.

~~~bash
R=Research/ProjectActiveKV
A=k32
B=".build/active-kv-$A-bin"
D=".build/active-kv-$A-records"
T="$OSCILLA_MODEL_DIR/tokenizer.json"
python3 -I -B -S "$R/stage.py" "$A" --out "$B"
bash "$B/build.sh" "$XCODE"
"$PY" -I -B "$R/audit.py" init "$D" --screen "$OLD" "$OLDPIN" "$OLDSHA" \
  --tokenizer "$T" --cli "$B/oscilla"
~~~

Use fresh directories for each profile. The stage SHA-256 must be e8cb845763b58f2f78758d12436a119219ee13ba37de9c0063b2e28de2b8b3de for k32 or ac603444b9d5cfb6419064ad33e1b441d84696692a2013dcb0731e8b113b95ff for v32. Save the printed plan hash externally as PIN before launching. The probe profile follows OLD. The stage recipe, executable and all 20 linked object identities must agree with registration.

Run once per I in 0, 1, 2, 3 under the exclusive M5 lock with OS_CORE_QUEUE and OS_LOCAL_M5_QUEUE set to 1. Stop on failure. A started attempt consumes that index.

~~~bash
"$PY" -I -B "$R/audit.py" run "$D" --screen "$OLD" "$OLDPIN" "$OLDSHA" \
  --pin "$PIN" --cli "$B/oscilla" --index "$I"
~~~

## Portable replay

~~~bash
"$PY" -I -B "$R/audit.py" replay "$D" --screen "$OLD" "$OLDPIN" "$OLDSHA" \
  --pin "$PIN" --tokenizer "$T"
~~~

Keep the reported evidence_sha256 separately. Append --evidence "$SHA" to validate a transferred copy. Use --partial for a completed prefix of attempts. Partial replay never establishes repeatability. Keep reports outside both input directories.

Offline replay needs the two record directories, the pins, the registered tokenizer JSON, tokenizers 0.22.2 and this checkout's pinned scripts and groups-comparison/records/plan.json in their repository layout. It requires no Git history, weights, executable, raw cache, external dictionary or device. The runner regenerates the previously public synthetic project workload, verifies both prompts and independently reconstructs the first four prior CLI results, including the G64 control ID hashes. Other prior records are covered by the external evidence digest and attempt chain. Their quality is outside this replay. It never opens the reserved panel. The saved result files omit raw prompt IDs and decoded text.

A full pass requires two matching prompt and final fingerprints per size, the prior profile's 64 predictions, no foreign marker, an unchanged checkpoint and route, chronological valid AC trials, no swap-outs and sampled resident peaks strictly below 12 GiB. Only a confirmed final exit poll may be missed. Polling can miss short-lived peaks. The three hash passes touch memory and alter the timing. This test establishes neither speed nor permission to promote a profile, reuse a prefix or access another session.
