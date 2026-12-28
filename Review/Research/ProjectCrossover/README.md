# Single-label station comparison

The [earlier rotation](../ProjectPositions/README.md) changed three labels at once on two previously evaluated inputs. Both rotations of the same logbook lost the unchanged Oak answer. This screen changes a single source label and measures whether the answer to the neighboring question changes too. Four new synthetic maintenance logs form the primary panel. Each document counts once.

The two target names, Elm and Ash, have three letters and use one token each including the leading space, 64229 and 14595. The target record keeps its physical position and six-digit code. For that question the source label and query label change, at the record start plus three and at the prompt length minus 25. For the Hazel control only the target source label changes. Every other input ID must agree, including all seven neighboring records, question formatting, filler and assistant template. Maple remains at 22,858 on all four long documents.

| Document | Input IDs | Target record start | Elm or Ash code | Hazel control code | Maple code | Fresh indices |
| --- | ---: | ---: | --- | --- | --- | --- |
| 4, anchor | 8,192 | 3,510 | 295275 | Unasked | 514417 | 0–1 |
| 0 | 32,704 | 14,050 | 122489 | 718255 | 852793 | 2–5 |
| 1 | 32,704 | 18,617 | 956330 | 950157 | 248975 | 6–9 |
| 2 | 32,704 | 18,617 | 278506 | 224821 | 423006 | 10–13 |
| 3 | 32,704 | 14,050 | 617569 | 625082 | 557234 | 14–17 |
| 5, anchor | 8,192 | 4,645 | 376265 | Unasked | 889838 | 18–19 |

All offsets are zero-based. Hazel occupies the other middle slot. The panel assigns each combination of layout and question to each ordinal once across the four long documents. Two documents start with each label, one at each target position. The separate short anchors use different codes and reverse label order. The registry fixes the exact order, all 48 codes and every prompt digest. There is no adaptive stopping, prompt search or tuning.

## Scoring

Use the [original single-question scorer](../ProjectRecall/recall.py). Exact credit requires the target six digits alone after stripping outer whitespace before the first ordinary stop. Count both correct, Elm only, Ash only and neither across four documents. Report the Ash exact count minus the Elm exact count. Show the same comparison for the unchanged Hazel question, bare Maple substitutions, pre-stop visible changes and differences anywhere in the 64 forced predictions. After-stop differences alone cannot change exact scores. Report the two short pairs separately.

A changed target response can reflect the name in the question, the name in the record, or their interaction. A changed Hazel response shows sensitivity to an edit elsewhere in the document. Across documents, physical location remains tied to code, chunk and surrounding text. Unseen means these generated inputs were reserved for this panel. Their template and the Elm hypothesis were already known. The sample supports descriptive comparisons only.

## Collect and replay

Use Python with tokenizers 0.22.2. Set OSCILLA_MODEL_DIR to the aligned Qwen3-14B-4bit-128K profile and CLI to the original stock oscilla binary with SHA-256 `7bde10beeacaffb3ce3ea487a7f522f91c68956d7ae2cb6efb7c2975631cec90`. This uses the stock prompt reader with 4-bit KV. Every process starts fresh with no reused tokens. Its one probe request forces 64 predictions. The CLI provides counters and no active KV digest.

Use new folders D and OUT. Record both printed digests externally. The pre-run PIN must be `a6a3a740d4a05d0f92220d905e25a8e840aa7a1b4df24c410469c93e10add4c9`. Append `--repo PATH` to each command if the trusted helper checkout is separate.

~~~bash
R=Research/ProjectCrossover/crossover.py
T="$OSCILLA_MODEL_DIR/tokenizer.json"
"$PY" -I -B Research/ProjectCrossover/crossover_test.py --tokenizer "$T"
"$PY" -I -B "$R" init "$D" --tokenizer "$T"
~~~

Run each index I from 0 through 19 once under the shared serial hardware lock on the registered M5 Pro, with AC power and both OS_CORE_QUEUE and OS_LOCAL_M5_QUEUE set to 1. Stop on any process failure and preserve the partial folder. Keep logs and receipts outside D.

~~~bash
"$PY" -I -B "$R" run "$D" --index "$I" --pin "$PIN" --cli "$CLI"
~~~

The following CPU-only commands seal the complete package and verify it using the STAMP printed by seal.

~~~bash
"$PY" -I -B "$R" seal "$D" "$OUT" --pin "$PIN" --tokenizer "$T"
"$PY" -I -B "$R" replay "$OUT" --stamp "$STAMP" --tokenizer "$T"
~~~

The archive retains synthetic prediction IDs, counters and hashes. Replay regenerates the prompts and full decoded text in memory for the normalized output digest. It needs the original tokenizer, this folder, Research/ProjectRecall/recall.py, scripts/project/{quality,workload,support}.py and scripts/{long_context,context_capacity,compare,weight_residency,resident_memory}.py. No dictionary, checkpoint weights, device or previous results are needed for offline replay.
