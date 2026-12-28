# Project reuse and isolation checks

## Decision from saved evidence

Keep the existing M5 Pro routes. The [offline replay](scheduling.json) checked all 72 files in the scheduling registry at revision `f00d709`. The regenerated M5 summary was byte-identical. None of the four schedule changes won either timed document. All 512 candidate predictions and four dictionary cache audits matched. The 24-job M4 schedule remains unmeasured on M4 hardware.

| Prepared prompt IDs | Original mean | Current mean | 60% target | More time to save | Current sampled peak |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8,192 | 9.046 s | 8.030 s | 3.618 s | 4.412 s | 9.530 GiB |
| 32,704 | 48.849 s | 43.519 s | 19.539 s | 23.979 s | 10.958 GiB |

These are earlier battery measurements on two documents per length with zero reuse. The original ran after the paired screen. A sampled peak can miss short spikes. The M5 timings describe first generated IDs after initialization with prepared inputs. They exclude tokenization and display.

### What went wrong at 32K

The [original scorer](../../../scripts/long_context.py) extracts isolated six-digit numbers and compares them in order. Its score remains **4/16 fields and 0/2 exact answers** at 32,704 and **15/16 and 1/2** at 8,192. We regenerated all four prompts and expected answers with the pinned tokenizer. The additional diagnostic keeps malformed numeric runs in their own positions.

* The dictionary response began with `8610593` instead of Elm’s `861026`. Six subsequent answers were in their requested slots. The last answer repeated Elm’s requested code in Maple’s slot. Filtering out the seven-digit run shifts the score comparisons and leaves **0/8** under the benchmark.
* The maintenance log returned Maple’s `509424` for Hazel. The following four numbers were correct. It printed station labels despite the numeric-only instruction and exhausted 64 predictions after `70769`, a prefix of Alder’s `707697`. Birch and Elm were absent. The original score is **4/8**. The trace cannot tell us whether a longer generation would have finished correctly.
* At 8K the dictionary was exact. The last maintenance-log number for Birch was wrong.

These describe observable formatting, assignment and completion errors. They do not identify a cause in the model or KV implementation.

## Reproduce on CPU

Use the benchmark Python with `tokenizers==0.22.2` and set `TOKENIZER` to the Qwen3-14B-4bit-128K `tokenizer.json`. The original dictionary prompt also needs the same macOS `web2` file. Run from the engine repository. The commands read no weight tensors.

~~~bash
python -I -B scripts/project/schedule_diagnostic.py --tokenizer "$TOKENIZER"
python -I -B scripts/project/verify_test.py --tokenizer "$TOKENIZER"
python -I -B scripts/project/workload.py --tokenizer "$TOKENIZER" --output "$NEW_DIR"
~~~

The diagnostic uses [saved trial reports](../scheduling/) and recomputes the published scores. The tests exercise the [frozen inputs](manifest.json) and synthetic evidence, including tampered files. Synthetic timing values never enter a performance result. The generator requires a new directory. Its manifest SHA-256 is `87530ae67ae9ab049e51177dfcdc42e6b9d84122288f23dd0cd92d402ad173a7`. Each prompt file is a flat JSON array of prepared IDs. Hash the exact file bytes including the terminal newline.

### Frozen workload

The manifest binds 22 cases to the model profile, vocabulary and balanced 2,048-token ceiling. Reserve the last prompt token for logits. Divide the preceding count by the smallest number of chunks that fit the ceiling, rounding up. Only whole matching chunks from the same authorized project are reusable. The first different ID is zero-based. A changed width invalidates all previous chunks.

| Nominal size | Width | Public cap | First different ID before / at / after | Reusable IDs before / at / after | Changed length and width |
| --- | ---: | ---: | --- | --- | --- |
| 8,192 | 2,048 | 6,144 | 4,095 / 4,096 / 4,097 | 2,048 / 4,096 / 4,096 | 8,224 at 1,645 |
| 32,704 | 2,044 | 30,660 | 16,351 / 16,352 / 16,353 | 14,308 / 16,352 / 16,352 | 32,736 at 2,046 |

The synthetic project has three ACTIVE codes near the beginning, middle and end and build notes as distractors. Each edit changes exactly one digit of the middle code. Each agent and the interactive chat append a distinct private ticket beyond the cap. Their answer must contain the three public codes and their own ticket in order. `foreign_scope` intentionally submits exactly the baseline IDs under another project. Both it and `unrelated` require zero reuse. `chat_short` is a separate 128- or 160-ID interactive control with one requested number. The 32,704-ID workload leaves space for 64 outputs in a 32K window. The separate 32,768-input milestone still applies.

### Evidence contract

Feed one JSON object per request to [verify.py](../../../scripts/project/verify.py). Use a unique `run` string for each repetition of the same size, case and route. Record `size`, `case`, actual `length`, `prompt_sha256`, `route`, `reason`, `cancelled` and `ids`. Completed trials require all 64 forced predictions, `reused`, `processed`, `cache_sha256`, `cache_bytes`, `ttft_s`, `visible_s` and `total_s`. Use a null visible time when no answer appeared. The active cache digest is taken after generation over `length + 63` rows of 46,080 bytes each. Omit capacity padding. Prompt-only audit digests have a different extent.

| Route | Expected behavior |
| --- | --- |
| `fresh` | Same arithmetic and input, zero reuse. Required for every completed case. |
| `independent` | Separate session with zero reuse. |
| `live` | A baseline seed reads all IDs. Other cases start from baseline unless `prior_case` specifies another same-project predecessor. Never pass an unrelated project through the same live instance. |
| `shared` | A baseline seed reads all IDs. Forks can access only the authorized public chunks. |
| `restored` | Match against the stored baseline, including its public cap when reopening baseline itself. |
| `fallback` | Reread all IDs and record a nonempty reason for the miss. |

~~~bash
python -I -B scripts/project/verify.py "$RESULTS_JSONL" --manifest "$NEW_DIR/manifest.json" \
  --tokenizer "$TOKENIZER" --require 8192/agent_a/shared --require 8192/agent_b/shared
~~~

The verifier checks every ID, including those after a stop. It compares active KV to the same case’s fresh record. A private ticket belonging to another session blocks the observed comparison even if it appears after a stop. A matching ticket is a warning requiring investigation. Its absence cannot establish general privacy. Cancelled output is scanned, excluded from speed and parity, and listed with the next same-case retry. A missing requested case fails verification. Unrequested or incomplete coverage stays visible.

Run fresh controls, then each seed and follow-up with identical checkpoint, settings and output allowance. Exercise both private sessions separately, together, after cancellation, and after a verified restart. Include chat alone and during overlapping work. Retain queue arrival, first visible text, completion, peak memory and power records separately. This replay alone cannot prove concurrency, storage ownership, protected deletion, or a tail-latency improvement. The release checks in [M1 acceptance](../../M1-acceptance.md) remain separate. For the existing regression suite set `OSCILLA_4B_MODEL_DIR` to the aligned Qwen3-4B-Instruct-2507 4-bit directory. Its tokenizer matches this 14B profile, so check the configuration and weights independently.
