# Single-station recall on four seen 32K documents

This research diagnostic separates a single-code response from the ordered eight-code task. It leaves [the wording study](../../docs/prefill/project-quality/README.md) and its scores unchanged. The original prompts come from jobs 00, 03, 05 and 06 in that study. Both splits have already been evaluated. The historical split label `held_out` describes the earlier experiment only.

Each document gets one stock probe process. The first request asks the original eight-code question. Nine `--independent-ids` options then ask for each station in the original order and repeat the original question. Every request contains 32,704 IDs. All IDs through offset 32,655 and all eight source positions stay fixed. The next requests must each reuse 15 complete chunks of 2,044 IDs. The final chunk is replayed, including the last source record. Earlier generated answers never enter the next prompt.

The 48-ID replacement tail uses the original assistant template and this question.

> Use the eight station records in this document to answer the following question. What is the six-digit code for Station {name}?
>
> Reply with only the six digits, without spaces or labels.

The station appears in its source spelling and encoding. Alder takes two IDs so its blank line takes one ID. The other names take one ID and use two newline IDs. The decoded wording is otherwise identical. This balancing keeps the final instruction at the same offset. It is a small tokenization difference between stations.

## Reproduction

Use the research checkout with the original CLI, macOS dictionary and offline Python with tokenizers 0.22.2. Set OSCILLA_MODEL_DIR to the Qwen3-14B 4-bit 128K YaRN research profile and CLI to the executable registered for the wording study. D must be a new folder. Keep the printed plan and evidence hashes and any redirected output outside that folder. Each index is single-use, including a failed attempt. Only run the four device commands under the shared serial lock with OS_CORE_QUEUE=1.

~~~bash
T="$OSCILLA_MODEL_DIR/tokenizer.json"
R=Research/ProjectRecall/recall.py
python -I -B Research/ProjectRecall/recall_test.py --tokenizer "$T"
python -I -B "$R" init "$D" --tokenizer "$T"
# Record the printed SHA-256 externally as PIN before running.
for i in 0 1 2 3
do
  python -I -B "$R" run "$D" --pin "$PIN" --index "$i" --cli "$CLI" || break
done
python -I -B "$R" verify "$D" --pin "$PIN" --tokenizer "$T"
~~~

The primary pin is `80f2a851f338468a90d7cb5abf639a5d908b858e9fc583f93e2b08cf95e7405f`. Add `--wording PATH` to init or the tests for an additional direct comparison against the prior registration and four original result files. The [frozen controls](controls.jsonl) retain all 64 prior predictions per document and the original raw output hashes. Verification regenerates prompt IDs and forced text to check a digest of the normalized CLI object. The archive omits those two fields. Supply `--evidence SHA` to verify against a previously recorded evidence digest.

The optional second stage checks a fresh single question per document. The primary plan fixes Alder, Hazel, Pine and Maple before any answers. After the primary replay passes, use a new folder F and register the exact parent evidence. Each index launches one fresh stock process.

~~~bash
python -I -B "$R" init "$F" --primary "$D" --tokenizer "$T"
# Record the printed SHA-256 externally as FRESH_PIN before running.
for i in 0 1 2 3
do
  python -I -B "$R" run "$F" --primary "$D" --pin "$FRESH_PIN" --index "$i" --cli "$CLI" || break
done
python -I -B "$R" verify "$F" --primary "$D" --pin "$FRESH_PIN" --tokenizer "$T"
~~~

## Interpretation

All 64 IDs must agree across the original wording control, fresh list and reused list, including IDs after a stop. The optional stage requires the same full agreement on its four singletons. Other singleton responses have no fresh counterpart. The CLI exposes a reuse count and allocation size, without a per-turn cache digest. File and process checks rely on the local runner.

Score only the stripped visible text before the first im_end or endoftext. Exact credit requires the target alone. The bare-code count includes incorrect six-digit responses. A lone numeric run identifies the target, another station or an unknown six-digit code even if a label breaks the format. Multiple runs, missing visible text, malformed numbers and unfinished target prefixes at the limit stay separate. The original list score keeps the frozen six-digit extractor. Its additional per-station diagnostic counts every digit run, so a malformed number can affect the two views differently.

Source regions use thirds of the 32,704 input positions. A single answer reduces ordering and output demands and changes the question. A success shows that the code was produced under this particular prompt. It cannot establish a general retrieval gain, an internal cause of a prior error, a speed improvement or release eligibility.
