# A fixed-length wording test at 32K

## Question

Can an explicit request for six-digit codes without labels recover more fields within the existing 64 predictions? The intended eight-code answer needs 55 tokens. The [archived original](../project-verification/scheduling.json) scored 4/16 fields and 0/2 exact answers. This study keeps that result and [its scorer](../../../scripts/long_context.py) unchanged.

* In the dictionary response a seven-digit first run shifted six otherwise correct fields under the scorer. The final code belonged to a different station. Generation stopped before the limit.
* The log response printed labels, supplied another station’s code for Hazel, then exhausted the budget on a five-digit prefix of Alder’s code. The last two stations were missing.

The dictionary response stopped early, so extra output space alone looks unlikely to resolve both failures. This experiment changes the final instruction alone. Both versions take 11 IDs including the sentence boundary. All IDs before position 32,684 and after position 32,694 remain identical within each pair.

| Arm | Final instruction |
|---|---|
| Original | Reply with only the eight numbers separated by spaces. |
| Revised | Output six-digit codes with spaces. No labels. |

## Registration

[Manifest](manifest.json) SHA-256 is `13e1e401a9520c23b1ce6e5e7dad0d0c294b5fcd7fd323ed1739f17c853ddf15`. [Study script](../../../scripts/project/quality.py) SHA-256 is `977add8f4d11d9cbc11ccb34765c459913faecdb96752fd18adbcf690ee0f87e`. Both were recorded before evaluation. The manifest pins the original generator, scorer, checkpoint, archived controls and every input.

Run both archived pairs, then the unseen dictionary and log pairs in the registered order. Each pair shares all eight codes, record locations, distractors and requested order. The four pairs use distinct codes and permutations. The new dictionary uses the next disjoint slice of eligible words from macOS `web2`. The new log regenerates tickets and maintenance text. The three reporting regions are thirds of the prepared prompt.

## Reproduction

Set `OSCILLA_MODEL_DIR` to the registered aligned Qwen3-14B 4-bit 128K profile, `CLI` to the original Oscilla executable and `RUN` to a new directory. Use Python with `tokenizers==0.22.2`. Record the executable and model checksums alongside the manifest before inference. The probe output does not attest to the binary or model. Run the loop only on the serialized benchmark queue.

~~~bash
TOKENIZER="$OSCILLA_MODEL_DIR/tokenizer.json"
python -I -B scripts/project/quality_test.py --tokenizer "$TOKENIZER"
python -I -B scripts/project/quality.py prepare "$RUN" --tokenizer "$TOKENIZER"
for i in 00 01 02 03 04 05 06 07; do
  "$CLI" probe "$RUN/$i.ids.json" --kv-bits 4 --max-tokens 64 > "$RUN/$i.result.json" || break
done
python -I -B scripts/project/quality.py score "$RUN" --tokenizer "$TOKENIZER"
~~~

All eight requests must start fresh. The two archived original answers must reproduce all 128 raw IDs, including IDs after a stop. The primary scores compare visible output using the original six-digit extraction and whole-answer checks. A separate diagnostic counts every numeric run in sequence. It distinguishes malformed runs, unfinished prefixes at the limit, missing slots, other stations’ codes and unknown codes. Those observations cannot identify an internal cause.

Advance to more documents only if one held-out total improves and neither total declines. An archive-only gain leaves the original in place. These two new documents cannot establish a general quality gain. No performance or deployment decision follows from this screen.
