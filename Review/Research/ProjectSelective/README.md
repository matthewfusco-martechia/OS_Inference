# Isolating the width of the key and value groups

The [earlier comparison](../../docs/prefill/project-cycle/evidence/groups-comparison/verified.json) changed both groups from 64 to 32. At 32K it recovered 19 fields and lost two previously exact replies. Both losses began with a label at the very first prediction, before native decoding. Test the two roles separately on identical inputs. A change in reply does not establish which layer caused it.

| Name | Channels per key group | Channels per value group | KV bytes per row | Source |
| --- | ---: | ---: | ---: | --- |
| G64 | 64 | 64 | 46,080 | Original control, run again for every pair |
| K32 | 32 | 64 | 48,640 | First intervention |
| V32 | 64 | 32 | 48,640 | Complementary diagnostic |
| G32 | 32 | 32 | 51,200 | Earlier diagnostic only |

Each coefficient pair is BF16. The codes stay at four bits. A 33,792-row mixed cache adds 82.5 MiB of allocated history over G64. In the prompt adapter, the current chunk still attends to its original BF16 rows. The adapter quantizes each tensor once with its own width. In the native backend, two groups of 32 channels on one tensor accompany each group of 64 on the other. Both attention kernels use the matching coefficient stride. The staged changes are restricted to the nine original synthetic prompt hashes, fresh turns, 4-bit KV, independent processes, 64 forced predictions and the pinned model. No project branch, live cache, credential, app or installed engine is involved.

## Before the first measurement

Run from this repository root with Python and tokenizers 0.22.2. The pinned dependencies and source blobs for the previous [G32 host](../ProjectG32Host/README.md) are required. Use its **same** Release object files. The source, executable, object and checkpoint digests must agree even when another installation reports the same version. The preflight reconstructs the existing precision controls with the original macOS dictionary. Set OSCILLA_MODEL_DIR to the aligned 128K Qwen3-14B profile.

~~~bash
R=Research/ProjectSelective
T="$OSCILLA_MODEL_DIR/tokenizer.json"
"$PY" -I -B "$R/panel.py" --tokenizer "$T"
for test in screen repeat heldout diagnose; do
    "$PY" -I -B "$R/$test"_test.py --tokenizer "$T" || exit 1
done
~~~

The reserved manifest digest is 3063e6144e8d59468ca5bbd0259b25cbf3a9c892a46a5e991529d917f878accc. It was frozen in e985429. The device builds here cannot accept those inputs.

Choose A as k32 or v32, S as a new private location below .build and G64 as the exact earlier control executable beside its stage and build receipts. Only the queue owner builds and executes the probes.

~~~bash
python3 -I -B -S "$R/stage.py" "$A" --out "$S"
bash "$S/build.sh" "$XCODE"
"$PY" -I -B "$R/screen.py" init "$D" --tokenizer "$T" \
    --g64 "$G64" --candidate "$S/oscilla" --profile "$A"
~~~

Check the stage digest before building. Save the separate init PIN externally before a single process starts. D must be a new directory. Keep all logs and derived reports outside D.

| Input | SHA-256 |
| --- | --- |
| Original control executable | e0f635d23af76b93aa70f12b74530810f4c0248cb7ff27d73966ddaea26d8651 |
| K32 stage | 82da699b311446c61e414d65218d9aff48cb74c454df8350c0c539bda2427637 |
| V32 stage | 4d064f9b502329bedd1ddeb7804ba97f88177b327a5a9ec07b5240ab7d6e57c5 |

## Matched trials

Run one index I at a time under the exclusive queue on AC, with both OS_CORE_QUEUE and OS_LOCAL_M5_QUEUE set to 1. Use indices 0 through 17 in order. The 8K baseline comes first. At 32K, run the prior baseline and agent B regressions, the two previously exact lists, the two archived lists, agent A and chat. The earlier held-out inputs have already been seen. At each length use one control for every candidate. At 32K alternate the first profile in blocks of control, candidate, candidate, control.

~~~bash
"$PY" -I -B "$R/screen.py" run "$D" --index "$I" --pin "$PIN" \
    --g64 "$G64" --candidate "$S/oscilla"
"$PY" -I -B "$R/screen.py" replay "$D" --pin "$PIN" --tokenizer "$T" --partial
~~~

Stop on the first new failure. Preserve incomplete evidence. Partial replay cannot qualify a profile. For a completed screen omit --partial. Keep its evidence_sha256 externally. Add --evidence SHA to check the records again. The comparison tool below accepts complete pairs from a partial screen and validates their 64 control predictions. Add a second --arm triple for a complementary screen.

~~~bash
"$PY" -I -B "$R/diagnose.py" --tokenizer "$T" --arm "$D" "$PIN" "$EVIDENCE"
~~~

The diagnostic compares token identities, strict transitions and first differences. G32 and its G64 pair come from a different measurement session. Do not combine their times with the new pairs.

If the complete quality check passes, use repeat.py in a new directory with the same init, run and replay commands. Remove --profile and add --first FIRSTDIR --first-pin FIRSTPIN --first-evidence FIRSTSHA to each command. This reverses the two processes for each input and requires the same executable and all 64 predictions for each arm. A time loss in the first round remains visible after the repeat.

## Interpretation

* The original positional extractor and whole-answer score remain unchanged. Check raw digit runs separately, so a malformed entry cannot silently disappear. Evaluate visible text before the first 151643 or 151645. Preserve the first stop, all 64 IDs and the complete pre-stop response. Sampled resident peak must stay strictly below 12 GiB. A confirmed exit poll is listed separately. A gap above 1.5 seconds, a swap-out, a changed power source or a control drift invalidates the run.
* The seen quality screen requires a strict or field gain on the eight long prompts, no field, raw-slot, strict, format, nonempty or stop regression at either size and no other private marker. The time screen compares arithmetic means of matched 32K first-ID and 64th-ID times, both no slower. Repeat reports both orders and both sizes separately. Two trials per input cannot establish latency equivalence. Process sampling can miss transients. These probes expose no active KV digest. Any arithmetic change requires a distinct opt-in decision even if the tasks improve.
* The [reserved panel](panel.json) contains four logbooks with the same target code under Elm and Ash at positions 14,050 and 18,138. Each pair of locations has the same offset in a 2,044-ID chunk and the same 512 IDs immediately before and after the target. Position exchanges the target with a neutral line. Name edits only the two one-token labels, in source and question. Seven other records stay fixed. More distant context, attention distance and the neutral line move relative to the target. Compare both contrasts within each document. Treat a document as one unit.
* Two independent eight-code lists and two independent four-field journals guard the strict reply contract. The [held-out checker](heldout.py) parses the records and request directly from each generated prompt, checks the frozen key and evaluates synthetic failures on CPU. It detects labels, shifted fields, early stops, malformed runs, truncation and foreign tickets after a stop. New device trials require a passing earlier study and separate preregistration. The inventory of generated questions is not evidence of an answered task.
