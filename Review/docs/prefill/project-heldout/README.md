# Short Qwen3 quality checks

The [registration](manifest.json) fixes six synthetic preparations, each with 48 to 102 input IDs. Its SHA-256 is `761dac1e9fc1fa74aa86268346baeed6a56fdbdaa7cf313ebc99e2457857d21a`. This study is separate from the long-context and project-session experiments.

The tasks cover a Python return statement, a correction to a scripted prior turn, typed JSON tool arguments, integer reasoning and a required missing-field sentinel. The last preparation repeats the reasoning question with an explicit open `<think>` span. The paired prompts share a fact. The correction uses an identical supplied history for both binaries. The code case measures exact text and the tool case measures argument structure. Neither generated code nor tools are executed.

Each fresh native probe produces exactly 96 greedy predictions with a 4-bit KV cache. The scorer reconstructs the prompt and decodes the saved IDs with the registered tokenizer. Only the answer before the first stop counts. In thinking mode it must also follow the closing marker. A missing stop fails, with separate counts for truncation without visible text. A stop before any answer also fails. The manifest defines the full rubric. Keep token streams private even though the inputs are synthetic.

## Reproduction

Set `OSCILLA_MODEL_DIR` to the registered Qwen3-14B-4bit-128K checkpoint, `PYTHON` to an interpreter with tokenizers 0.22.2 and `stock` to the native Release executable. The shell launcher has a different digest. Run under the same exclusive hardware queue as the other trials. Use a new output path. Keep each printed result pin outside the result file.

```bash
set -eu
umask 077
ulimit -c 0
export OS_CORE_QUEUE=1
lock=/private/tmp/oscilla-heavy-inference.lock
tok="$OSCILLA_MODEL_DIR/tokenizer.json"
"$PYTHON" -I -B scripts/project/heldout_test.py --tokenizer "$tok"
stock_pin=$(lockf -k "$lock" python3 -I -B -S scripts/project/heldout_run.py stock.jsonl --binary "$stock")
echo "$stock_pin"
"$PYTHON" -I -B scripts/project/heldout.py stock.jsonl --pin "$stock_pin" --tokenizer "$tok"
```

When a separate candidate is ready, record its SHA-256 as `candidate_sha` before running. Supply the executable as `candidate`.

```bash
trial_pin=$(lockf -k "$lock" python3 -I -B -S scripts/project/heldout_run.py candidate.jsonl \
    --binary "$candidate" --candidate-sha256 "$candidate_sha")
echo "$trial_pin"
"$PYTHON" -I -B scripts/project/heldout.py stock.jsonl --pin "$stock_pin" --tokenizer "$tok" \
    --candidate candidate.jsonl --candidate-pin "$trial_pin" --candidate-sha256 "$candidate_sha"
```

The runner checks all ten checkpoint files before execution. Replay needs only the tokenizer, registered manifest, result files and pins. It rejects incomplete schedules and reports all 576 prediction comparisons, including IDs generated after a stop. Review visible accuracy separately from token identity. This is a small quality screen. It establishes neither general accuracy nor timing.
