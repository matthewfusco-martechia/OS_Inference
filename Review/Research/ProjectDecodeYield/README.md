# Can an agent yield during one prediction?

The [32K timing screen](../../docs/prefill/project-cycle2/evidence/y-screen-32704-01/verified.json) passed all four pairs with 18.49 ms saved on average. It recomputed 100 layers across the four partial interruptions. The [8K screen](../../docs/prefill/project-cycle2/evidence/y-screen-8192-01/verified.json) met the paired win test only at ordinal eight and recomputed 40 layers. Keep full predictions as the fallback. Both screens preserve every expected answer including A’s 32K error.

The [32K warm screen](../../docs/prefill/project-cycle2/evidence/w-screen-32704-01/verified.json) showed a remaining delay even with just one outstanding step. The four decode arrivals at depth one waited 49–73 ms from submission until the private request began. That includes host scheduling. It cannot identify GPU time.

## One change on the native path

Both arms use one pending prediction while the inbox is open, the [precommit check](../ProjectPathCheck/VETO.md) and the same delayed sender, checkpoint, private prompt, stop rule and warmup. The ordinary engine, kernel math and stored history format are unchanged. This probe uses the earlier G64 cache. Do not transfer its result to the K32 reader.

* **Full** submits the entire prediction as a single Metal command buffer.
* **Quarters** submits and drains layers 1–10, 11–20 and 21–30 separately. The remaining ten layers, logits and greedy selection stay together. At a boundary with an occupied command ring the probe must fail. On a pending request the decoder stops before new work, finishes the current native segment and returns to the host's existing permission and admission checks. No chat runs inside a GPU callback.
* Each partial write affects only the next, unpublished private KV position. Shared buffers remain read-only. No partial command updates the token ring. A successful continuation starts at layer one using the last delivered ID and overwrites the unfinished row. An error fails the request. Logical isolation and erasing unused memory are separate properties.

The receipt records host times just before the hint, after submission and after successful device completion. A recorded partial block represents ten layers. Count the redone layers separately from the number of commands that delivered a prediction. The gate does not abort an executing command.

## Decisions fixed before the device runs

At each input length, run four blocks with signals at agent A's callback 8, 16, 16 and 8. The independent producer waits until 8 ms after signal 8 or 22 ms after signal 16. These offsets test two points inside a typical prediction. They vary with the ordinal, so the test cannot isolate a delay effect. Keep late sends. Pair both arms under load and alone, reversing execution order. Start at 8,192 then assess 32,704 separately.

The visible wait starts at the registered deadline. The raw report also retains time from the earlier signal, actual submission, private admission and last output. A paired win requires both inbox receipts to land between observed host timestamps. For the candidate, the receipt must be at or after the final partial command's return from submission and before its completion check causes an interruption. For the control, the receipt must be at or after submission and before the reader observes the next token. These intervals do not measure GPU activity. Require interruption on the intended ordinal while the full command goes further, and strictly shorter queue, submission and scheduled waits. Require at least three wins covering both offsets, at least 10 ms mean scheduled saving across all four pairs and service during the requested stage. Average time to the final output may grow at most 5%. No peak may rise over 2% for the same load, comparing sampled resident, lifetime resident, lifetime physical footprint and MLX separately.

All runs must match the original natural predictions and active caches, preserve private ownership and produce a correct visible chat. Require zero swaps, zero missed polls and sampled residency below 12 GiB. Full agreement expects 560 delivered IDs at 8K, 504 at 32K, 32 verified states and 112 additional warmup IDs at each size. Agent A's known 32K error still counts against its task. A timing pass would only justify a larger trial. Four pairs cannot establish a 95th percentile, isolate a general speedup or qualify a release.

## Reproduce

Use the research checkout for the driver and a separate native source tree at revision `a61274113d180e1e5567b6edd9ad4be4ddcefcc8` for BASE. Keep OUT private. The stage digest must equal `7bc7fb3e5014fdb384096451e52fdc799346087967248e0ccd38d5c97f1a837d`. No model or GPU is needed for the tests below. The C++ mock injects interruptions before and after every partial submission, poisons unpublished data and checks recomputation, aborted continuation and simulated device errors.

~~~sh
R=Research/ProjectDecodeYield
"$PYTHON" -I -B -S "$R/test_study.py"
"$PYTHON" -I -B -S "$R/test_stage.py" --base "$BASE" --native
"$PYTHON" -I -B -S "$R/stage.py" --base "$BASE" --out "$OUT"
~~~

Use the same approved exclusive AC queue, Release dependencies and pinned fixtures as the [paired arrival screen](../ProjectPathCheck/SCHEDULING.md). Build and register once per private stage and workload. Use a fresh D for each length. Run each process only once, in order, with the lock and guard checks. If stopped after the attempt marker, keep the record and do not retry that index. Never commit the checkpoint, device logs or build products.

~~~bash
bash "$LOCK" bash "$OUT/scripts/project/build.sh" "$XCODE" split veto
"$PYTHON" -I -B -S "$R/stage.py" --base "$BASE" --out "$OUT" --check
opts=(--native "$OUT" --model "$OSCILLA_MODEL_DIR" --fixtures "$F" --binary "$OUT/.build/project/split/project-probe")
probe=("$PYTHON" -I -B "$R/study.py")
bash "$LOCK" "${probe[@]}" init "$D" --tokenizer "$TOKENIZER" "${opts[@]}" --n "$N" --profile screen > "$D.begin"
pin=$(tail -1 "$D.begin")
for ((i=0;i<16;i++)); do
    bash "$LOCK" "${probe[@]}" run "$D" --tokenizer "$TOKENIZER" "${opts[@]}" --pin "$pin" --index "$i" || exit 1
done
"${probe[@]}" seal "$D" "$D.sealed" --tokenizer "$TOKENIZER" --pin "$pin" > "$D.stamp"
"${probe[@]}" replay "$D.sealed" --tokenizer "$TOKENIZER" --stamp "$(cat "$D.stamp")"
~~~
