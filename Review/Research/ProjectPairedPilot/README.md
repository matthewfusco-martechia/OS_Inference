# One tentative prediction from two independent writers

This comparison asks whether the native reader can prepare the next token for two independent agents in one command. It uses two already scored 8,192-token G64 prompts. The first 21 predictions agree. Prediction 22 differs, giving distinct inputs, 23 and 17, for the step that must deliver 18 to A and 22 to B. These are token IDs. An earlier step with identical inputs could hide an exchanged buffer.

## What counts

Each process produces two ordinary 22-token histories and prepares two new copies. The committed objects stay live. A serial control issues one command per writer. The paired path uses two ordered encoders in one command. A second order checks that the slots retain their own predictions and active cache. The process never installs the tentative result into a live branch.

| Indices | Condition in each order | Expected delivery at prediction 23 | Submitted and drained per process |
| --- | --- | --- | ---: |
| 00–01 | Serial control | Both | 2 |
| 02–03 | Paired | Both | 1 |
| 04–05 | A vetoes the encoded pair before submission | Neither | 0 |
| 06–07 | A cancels after submission | B only | 1 |
| 08–09 | B loses permission after A accepts | A only | 1 |

The first serial process fixes the active cache digests. Every delivered result must match its own serial digest, and every withheld result must retain the earlier digest. The [ownership checks](../ProjectPairedCustody/README.md) pin private tensor owners, the common read-only mapping, opposite unused-row markers and the same 20 Release objects. All 720 wrappers must return and 480 private mappings must be released per process. A native cleanup abort exits with code 78. A missing result after an attempt cannot be retried.

The earlier [host](../ProjectPairedHost/README.md) compiled with a different set of libraries. Nineteen of its twenty linked object digests differed from the [memory reference](../../docs/prefill/project-cycle2/evidence/fit-8192-01/data/plan.json). It received no model trial. The replacement uses the matching Release directory and rejects any single object substitution. No experimental code changes the standard engine.

A complete series would account for 440 control IDs and 452 tentative IDs. Only 12 of the latter would be new. The 1,057.5 MiB KV allowance includes both old tails, two preparations, two writable copies, the immutable prefix and a future chat. Explicit scratch adds 22.03125 MiB. Each observed MLX, resident and footprint high-water counter must stay below 12 GiB. The held final sample occurs after private mappings are released. A short step can fall between process samples. An unsampled step earns no memory bound. The local fault injections cannot establish real revocation latency, completed answer quality or sustained chat responsiveness.

## Reproduce the checks

Run from the review root. Use Python 3.11 or newer and set PY to the local interpreter with the frozen tokenizer package for the final command. All of these checks are offline.

~~~sh
P=Research/ProjectPairedPilot
python3 -I -B -S "$P/test_verify.py"
python3 -I -B -S "$P/test_panel.py"
python3 -I -B -S "$P/test_study.py"
"$PY" -I -B "$P/test_study.py" --tokenizer "$TOKENIZER"
~~~

## Supervised experiment

Start with a separately staged and verified [ownership build](../ProjectPairedCustody/README.md). The six prerequisites are the private slot, matching Xcode artifacts, original synthetic fixtures, checkpoint, tokenizer and exclusive queue. Use a fresh output directory. The coordinator supplies the AC and M5 queue flags. The original model identity is checked at registration and before and after each process. Capture the printed PIN independently before running index zero. The run command consumes one index. Review each receipt before advancing and stop on the first failure. A clean incomplete sequence cannot seal.

~~~bash
R=Research/ProjectPairedPilot/study.py
OPTS=(--slot "$OUT" --xcode "$XCODE" --model "$MODEL" --fixtures "$F" --tokenizer "$TOKENIZER")
bash "$LOCK" "$PY" -I -B "$R" init "$DATA" "${OPTS[@]}"
bash "$LOCK" "$PY" -I -B "$R" run "$DATA" --pin "$PIN" --index "$I" "${OPTS[@]}"
"$PY" -I -B "$R" inspect "$DATA" --pin "$PIN" --tokenizer "$TOKENIZER"
"$PY" -I -B "$R" seal "$DATA" --pin "$PIN" --tokenizer "$TOKENIZER" --out "$SEALED"
"$PY" -I -B "$R" replay "$SEALED" --pin "$PIN" --stamp "$STAMP" --tokenizer "$TOKENIZER"
~~~

Record the seal's stamp separately. A replay of a correctly recorded failure exits 1 and preserves the failure. The [report reader](panel.py) reconstructs the registration, attempts, individual events, timing boundaries, output masks and total callback count from the redacted files. The full replay also rebuilds the original fixture inventory with the supplied tokenizer.
