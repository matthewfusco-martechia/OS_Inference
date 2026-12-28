# 8192-token projection and key-width control

This diagnostic reuses exactly one previously scored synthetic baseline document from K32-02. It asks whether the earlier 8K loss repeats using the original projections, and whether changing only the multi-token projection implementation helps K32 while preserving each width’s own predictions and logical cache. It cannot promote a profile or open an unseen panel.

The original G64 → K32 comparison remains **9.600741041 → 10.628976167 s** to first token and **12.060626583 → 13.126472375 s** to the 64th token. Both answered correctly and emitted the first stop at prediction 28. Predictions 33–64 all differed. Each new process must match all 64 archived IDs for its width. Time outside the original turn-start to token-64 interval, calculated as process elapsed minus time to token 64, was 0.301 and 1.702 seconds. That residual includes unobserved startup and completion work. It cannot identify the cause of the TTFT difference.

## Frozen comparison

|Cell|K / V affine4 group sizes|Multi-token projections|
|---|---|---|
|A|64 / 64|Original|
|B|64 / 64|Packed|
|C|32 / 64|Original|
|D|32 / 64|Packed|

Within each width one executable selects the route. The packed code uses the archived seven m5extended modes at layers 0–38 for three 2048-row chunks and the 2047-row tail. It must record all 1,092 products including 273 tails. The reference registers zero. The final-logit call uses the original linear path. The parent cache writer, attention, and native decoder remain specific to each profile. The CPU source test checks their pinned bytes and the single-prompt allowlist. Graph counters show which wrappers executed. They do not independently prove GPU instruction issue.

1. Indices 0–3 run A B D C, each in its own audited process. Every layer contributes six ordered, head-major logical planes. Compare the full 8,192-row prefix before and after decode and all 8,255 active rows at completion. Skip pitch padding. Require prefill and final equality **within** G64 and **within** K32. The two formats have different byte layouts. There is no archived active-state proof for the original K32-02 pair.
2. Indices 4–19 run **A B D C**, **B C A D**, **C D B A**, **D A C B** in four consecutive blocks. These processes must emit no cache audit. Every cell appears once in each ordinal position and twice on each side of every other cell. Exclude the four audit times from every timing comparison.
3. Stop on the first failure. The 12 GiB cap applies to the sampled resident estimate in every process. Use the original 0.75 s polling, maximum 1.5 s gap, independently recomputed peaks, confirmed exit-race exception, fixed host, AC power and zero observed swap-outs. Sampling can miss transient peaks. The wrapper checks the device, verifies the two binaries and Release receipts, and rehash-validates the ten checkpoint inputs around each process. Queue ownership is external.
4. Only a complete, valid set yields a timing diagnostic. Negative deltas mean the second cell is faster. To warrant another 8K test, D must strictly improve on C and be no slower than B and A for TTFT and forced completion, in the four-block aggregate, both pair orders, and each three-block omission. Report the descriptive interaction `(D−C)−(B−A)` in seconds per block. All blocks use one document. There is no independent-document accuracy or long-context claim.

The new entry-relative offsets measure setup around session initialization, turn start and return. TTFT begins at turn start. Forced completion is TTFT plus 63 divided by the measured decode rate. Entry-to-first excludes work before entering the command. No timestamp here attributes delays to a particular library or retroactively measures earlier setup.

## Portable CPU checks and replay

From the repository root with Python 3.11+ and the pinned offline tokenizer environment for real evidence, use the following commands. `T` points to the approved tokenizer JSON and `PY` to the interpreter with tokenizers 0.22.2.

```sh
R=Research/ProjectControl8K
python3 -I -B -S "$R/test_study.py"
"$PY" -I -B "$R/test_study.py" --tokenizer "$T"
"$PY" -I -B "$R/study.py" replay "$DATA" --tokenizer "$T" --pin "$PIN" --evidence "$EVIDENCE"
```

The portable reader uses this directory, `Research/ProjectG32Check/g32.py`, `Research/ProjectFastK32Check/launch.py`, the frozen scripts referenced by the G32 reader, and the K32-02 evidence index, plan, and 00/01 attempts, results and traces. No private source stage, original executable, weights, or new documents are needed. Import from a trusted checkout and treat the records as data.

```python
from pathlib import Path
import runpy
module = runpy.run_path("Research/ProjectControl8K/study.py")
review = module["Study"](Path(tokenizer)).replay(Path(data), pin, evidence)
```

The reader regenerates only the 8192 baseline, checks native output reconstruction and the attempt chain, and recomputes active roots from the 240 ordered plane commitments. Raw vectors are never exported. The verifier trusts the pinned collector and executable for the actual observed values. A failed or interrupted run can be sealed with a failure report. An incomplete successful prefix is inspectable only with `--partial` in place of `--evidence`. Always check `complete` and `failures`. The flags `release_qualified`, `eligible_for_unseen` and `timing_eligible` are always false.

## Private staging and single-command collection

For the original operator only. Set `G` and `K` to the archived G64 and selective K32 parent source stages, `P` to the original pbench tree, and `XCODE` to the matching Release build directory. The source check additionally needs the pinned private `scripts/first_read/m5_extended.py`, m5extended plan and generated Swift pair, and the ActiveKV and FastAudit Swift sources. Omit `--out` for a dry source check.

```sh
R=Research/ProjectControl8K
S="$PWD/.build/control8k"
"$PY" -I -B "$R/test_study.py" --tokenizer "$T" --g64 "$G" --k32 "$K" --pbench "$P"
python3 -I -B -S "$R/stage.py" g64 --parent "$G" --pbench "$P" --out "$S/g64"
python3 -I -B -S "$R/stage.py" k32 --parent "$K" --pbench "$P" --out "$S/k32"
```

The expected stage SHA-256 values are `62ad1ea5af3663ecaf52450cfad80ab7a9ef45e67ef99ba88670e01c3cc69ab9` for G64 and `735de963c041dca9492c2b8acd29b7276cdb934cc59ebc2c9f9719b8648d8bd0` for K32. In the exclusive build queue, build once per width. Choose a new private directory `D`. Register and record the printed plan hash externally as `PIN` before launching any trial.

```sh
bash "$S/g64/build.sh" "$XCODE"
bash "$S/k32/build.sh" "$XCODE"
"$PY" -I -B "$R/study.py" init "$D" --tokenizer "$T" --g64 "$S/g64/oscilla" --k32 "$S/k32/oscilla"
```

Under the operator's exclusive lock with `OS_CORE_QUEUE=1`, `OS_LOCAL_M5_QUEUE=1`, and `OSCILLA_MODEL_DIR` set to the original 128K profile containing `T`, issue one command per index `I` from 0 to 19. The two queue flags alone cannot acquire a lock. Never rerun a started index. Stop on nonzero exit.

```sh
"$PY" -I -B "$R/study.py" run "$D" --tokenizer "$T" --g64 "$S/g64/oscilla" --k32 "$S/k32/oscilla" --pin "$PIN" --index "$I"
```

Seal into a separate new directory `DATA`. Retain `evidence_sha256` from the result externally for replay. The compact export contains the registered plan and redacted per-process files, with no prompts, decoded text, absolute paths, model files or raw cache bytes.

```sh
"$PY" -I -B "$R/study.py" seal "$D" --tokenizer "$T" --pin "$PIN" --out "$DATA"
```
