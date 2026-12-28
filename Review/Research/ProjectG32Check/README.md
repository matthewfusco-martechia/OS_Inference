# Affine4 KV group-size diagnostic

The two standalone research probes keep the same Qwen3-14B weights and four-bit KV. G64 is the control. G32 doubles the scale and bias count and changes arithmetic during both prompt ingestion and generation. This study can authorize another experiment on unseen inputs only. It never qualifies a release or changes an engine setting.

## Registration

Use the trusted research checkout, the original macOS dictionary, Python with tokenizers 0.22.2 and the ten-file aligned 128K profile in OSCILLA_MODEL_DIR. The checker pins the previous precision helpers and their dependencies before importing them. It reconstructs the [redacted precision evidence](../../docs/prefill/project-cycle/evidence/precision) in memory and validates every original CLI response against its trace. The two stage receipts and their source files must match. Both builds must use the same linked object digests. Keep each executable in its own stage directory alongside stage.json and build-inputs.json.

Set G64 and G32 to those executables and D to a new evidence folder. These commands assume the checker and the trusted research scripts are in the same checkout. For a separate checker checkout, append `--repo PATH` to each command, pointing to the trusted research repository. No code is loaded from the evidence folder.

~~~bash
R=Research/ProjectG32Check/g32.py
T="$OSCILLA_MODEL_DIR/tokenizer.json"
python -I -B Research/ProjectG32Check/g32_test.py --tokenizer "$T"
python -I -B "$R" init "$D" --tokenizer "$T" --g64 "$G64" --g32 "$G32"
~~~

Record the printed SHA-256 externally as PIN before starting. Each index needs the exclusive M5 Pro queue, both OS_CORE_QUEUE and OS_LOCAL_M5_QUEUE set to 1, AC power and an idle host. Only the run command launches inference. A failed attempt cannot be repeated in place.

~~~bash
python -I -B "$R" run "$D" --pin "$PIN" --index "$i" --g64 "$G64" --g32 "$G32"
python -I -B "$R" replay "$D" --pin "$PIN" --tokenizer "$T" --partial
~~~

Run indices 0 and 1 first and check the partial report. Then run indices 2 through 17 in sequence. For the complete replay omit `--partial`. Record the printed evidence_sha256 outside D. Add `--evidence SHA` to check an existing export.

| Indices | Prompt | First group |
| --- | --- | --- |
| 0–1 | 8,192 project baseline | 64 |
| 2–3 | Archive dictionary | 64 |
| 4–5 | Archive logbook | 32 |
| 6–7 | Previously held-out dictionary | 32 |
| 8–9 | Previously held-out logbook | 64 |
| 10–11 | Project baseline | 64 |
| 12–13 | Agent A | 32 |
| 14–15 | Agent B | 32 |
| 16–17 | Chat | 64 |

The final eight prompts each contain 32,704 IDs. All probes use fresh processes with 64 forced predictions, zero reuse and no stop flag. The short control must reproduce the [earlier baseline](../../docs/prefill/project-cycle/evidence/v4-8192/8192-controls/results.jsonl). The eight long G64 controls must match all 512 earlier affine4 IDs including those after a stop. G32 predictions may differ. Original input files are regenerated with their exact byte hashes, including the project files’ final newline. Compact result records replace the prompt and decoded text with null. Replay reinstates both and checks the original stdout digest.

## Decision rule

Report gains and losses against each corresponding G64 response using the unchanged positional and strict scorers. The four project prompts share text and codes. All inputs were previously evaluated, including the historical held-out split. Only one pair is measured per input. The short control can veto progression and cannot add gains. Progression requires higher long-input field or strict totals, zero individual field or strict loss, no other owner’s synthetic ticket anywhere in any output, all nine valid pairs, no swaps and every sampled peak below 12 GiB. A missing or invalid trial or changed G64 output blocks progression. The report retains memory breaches and quality regressions. A partial replay is diagnostic only.

The process sampler polls after 750 ms waits. Each sample recomputes the prior resident estimate from total and mapped counters. At most one missed poll is accepted at the end after a complete answer, successful exit within the original 250 ms confirmation window and unchanged bytes. Gaps above 1.5 seconds invalidate coverage. The estimate can miss transient peaks. Native footprint and resident counters measure different quantities. Forced first-text timing may include text after an ordinary stop. No latency or memory improvement follows from these timings alone.

Both model files and executable identities are checked before and after each command. The local runner and build receipts supply provenance. The CLI has no active-cache digest and does not attest to which internal arithmetic produced a token. The groups allocate 46,080 and 51,200 bytes per cache row for G64 and G32 respectively. At 33,792 rows this is 1,557,135,360 and 1,730,150,400 bytes. The additional 165 MiB of cache allocation does not predict the process peak.
