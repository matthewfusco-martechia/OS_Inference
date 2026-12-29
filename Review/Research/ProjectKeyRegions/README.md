# Does the 32K answer change follow public or private key precision?

This is a diagnostic on **two previously scored requests for one project**. Agent A's original answer corrupts the early code, omits the middle one and gives the late and private codes one place early. K32 restored all four. B was already correct through stop. The criterion here is reproducing that recovery on A while retaining B. The experiment cannot establish performance, general accuracy or suitability for release.

## Build record

The first source build stopped before registration. A diagnostic snapshot in the generated ProjectReader.swift reused the name of an existing cancellation error. The original stage began with fae9a0d9489d. The next stage renames that local and its reference to regionAtStop. No model process ran on the failed build. The experiment, schedules, eligibility and arithmetic are unchanged.

## Fixed experiment

One isolated binary, eight fresh processes, no sharing, no supplied history, no stop intervention and no retry. G and K denote affine4 key groups of 64 and 32 channels respectively. Values always use 64. The first letter applies to the original 15 complete public chunks of 2,044 rows. The second applies from row 30,660 through the remaining prompt and all generated feedback.

| Indices | Mode | Purpose |
|---|---|---|
| 00 A, 01 B | GG | Reproduce G64, including the wrong answer |
| 02 A, 03 B | KK | Reproduce K32, including post-stop IDs |
| 04 A, 05 B | KG | Fine public keys alone |
| 06 A, 07 B | GK | Fine private and feedback keys alone |

Run only in order. Every process forces 64 greedy predictions. Score only the visible prefix before the first ordinary stop. Keep exact whitespace-tolerant answers from the original scorer, literal ID sequences, stop index and identity, malformed digit runs, and each requested field's correct, shifted or missing status. Track losses and first differences against **both** controls. No retrospective rescoring. The originally correct codes must remain present. A new loss versus GG, foreign marker, missing stop or visibility, invalid receipt or resource violation terminates the screen. A return to the known G64 error is a loss against KK and a valid negative observation. Continue to the other registered arm in that case.

`complete` means all observations passed the comparison and safety checks. Each `mixed[mode].recovered_without_loss` requires complete coverage, no losses and both exact KK sequences through the ordinary stop. A failed or partial screen earns no positive decision. The four totals include only observed answers. A KG-only recovery supports sufficiency of changing the public region in this setup. A GK-only recovery supports private-region sufficiency. Both recovering leaves necessity unresolved. A missed replication can still be a correct answer with different whitespace. Only losses in A’s content in both mixed arms can support a joint effect on that content here, and the independent field and stopped-answer columns remain authoritative. The public intervention also changes later hidden representations. Private prompt and feedback change together. This cannot isolate a particular layer, prove a mechanism for order-sensitive station lists, or estimate a general recovery rate.

## What the hashes cover

The physical layout and readers are always K32/V64. In G regions the original 64-channel quantizer produces the packed codes and each scale and bias is duplicated exactly into its two adjacent 32-channel slots. The physical 32,768-row reservation remains **1,520 MiB** for every case, plus 118.75 MiB chat reserve. Logical canonical sizes count 46,080 bytes per G row and 48,640 per K row. They do not represent memory savings. Timing is ineligible.

The probe checks live buffer addresses and extents. In layer, K/V plane, head and position order, it hashes only active bytes. It first verifies equality of every duplicated BF16 pair, then retains one member in the canonical hash. It requires observed unequal pairs in every nonempty K region. Padding and the unconsumed final prediction are excluded. The public prefix must match every observation with the same first letter. Across different runs, no other physical or canonical witness may repeat, including the stopped slice. Different extents must never reuse a witness. At fixed public width and input the private prompt's first 2,043 rows attend through live BF16. Their V bytes must remain identical. The final prompt singleton may see the changed private keys.

Both uniform controls must reproduce all 64 IDs from [K32-02](../../docs/prefill/project-cycle2/evidence/k32-02/index.json) and their own independent [G64](../../docs/prefill/project-cycle2/evidence/c-smoke-32704-01/index.json) or [K32](../../docs/prefill/project-cycle2/evidence/sharedk32-32704-01/index.json) forced and natural controls. The latter supply two active commitments. Compare the final 32,767-row state and the active slice through the first stop, with **32,704 plus the zero-based stop index** rows. The original archives do not expose separate prompt-only hashes for both profiles. The new prompt-only hashes must agree before and after native decode. The two original commitments cover those prompt rows within the whole history. A stop-length slice of a forced trajectory does not independently measure a natural completion or its time. Offline checks cannot reconstruct unsaved tensor bytes. Failed canonicalization or changed arithmetic in either uniform arm blocks the mixed comparison.

## Offline checks

Run from the repository root. Python 3.10+ is sufficient for the synthetic tests, including the optional in-memory source composition. They check public controls with synthetic receipts and a digit decoder. They do not run engines, read model files, test Metal arithmetic or establish device evidence.

~~~sh
R=Research/ProjectKeyRegions
python3 -I -B -S "$R/test_regions.py" -v
python3 -I -B -S "$R/test_regions.py" --combined ../project-combined -v
python3 -I -B -S "$R/stage.py" --combined ../project-combined
~~~

The last two commands require the privately pinned combined source from 17f588fd5390862e688b91859d83eeaf2ef7096e. The dry stage must be `e70c87a0dc9b5ab8a1c34bcf10eb6b0601df5a86280697a9b5e05a61f301902f`. Neither command writes a slot. Public replay uses this folder, ProjectSharedKeysCheck and its frozen source and scoring helpers, the standard project verification manifest, the three linked evidence packages and the pinned offline tokenizer. No model weights, binary, stage directory or private parent source are needed for replay.

## Coordinator only

Use new private locations for SLOT beneath .build, D for records and OUT for a separate export. Use the existing approved M5 queue, AC protection, pinned Release dependencies and offline interpreter. Assert OS_CORE_QUEUE, OS_LOCAL_M5_QUEUE and OS_REQUIRE_POWER at 1 under the actual lock. FIXTURES needs only the unchanged registered manifest and 32704/agent_a.json and agent_b.json. Do not supply arbitrary requests.

~~~sh
python3 -I -B -S "$R/stage.py" --combined ../project-combined --out "$SLOT"
bash "$SLOT/build.sh" "$XCODE"
python3 -I -B -S "$R/stage.py" --combined ../project-combined --out "$SLOT" --check
COMMON=(--native ../project-combined --model "$OSCILLA_MODEL_DIR" --binary "$SLOT/project-probe"
        --fixtures "$FIXTURES" --tokenizer "$TOKENIZER")
"$PY" -I -B "$R/study.py" init "$D" "${COMMON[@]}"
~~~

Record the printed PIN externally before the first launch. Supply a single index I under the lock. No started index can be retried. Review the full controls before index 4. Every launch requires pinned sources, the same binary and ten checkpoint files, the registered device, AC at both ends, zero swap-outs, complete sampling with gaps at most 1.5 seconds through acknowledgement, and both the sampled estimate and MLX peak below 12 GiB. Sampling cannot rule out transient process peaks.

~~~sh
"$PY" -I -B "$R/study.py" step "$D" "${COMMON[@]}" --pin "$PIN" --index "$I"
"$PY" -I -B "$R/study.py" partial "$D" --pin "$PIN" --tokenizer "$TOKENIZER"
"$PY" -I -B "$R/study.py" seal "$D" --pin "$PIN" --tokenizer "$TOKENIZER" --out "$OUT"
~~~

Seal only when complete or after a terminal failure. Keep the reported stamp externally as STAMP. Invalid or interrupted launches retain a spent marker and a fixed reason. Scored quality holds retain the full synthetic observation. No raw cache, prompt, stderr or personal paths enter the export.

~~~sh
"$PY" -I -B "$R/study.py" replay "$OUT" --pin "$PIN" --stamp "$STAMP" --tokenizer "$TOKENIZER"
~~~

The equivalent Python API is `runpy.run_path("Research/ProjectKeyRegions/study.py")["replay"](folder, pin, stamp, tokenizer)`. A replay of a valid failure still reports failure. Inspect `controls_verified`, `complete`, `failures`, `pending`, `runs`, `totals` and `mixed` separately.
