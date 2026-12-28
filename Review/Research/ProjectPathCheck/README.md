# Seven projections inside an interruptible reader

Can the packed M5 projections reduce the first wait in an interruptible two-agent session? In a fresh process, one binary runs either stock MLX or the seven packed gate, up, down, query, output, key and value projections during multi-token prompt processing. Split histories, the last layer, the last token, attention and decode stay unchanged. The packed profile cannot use saved state from another profile.

A starts fresh. B can reuse only the authorized 6,144 or 30,660 public IDs. The 128 or 160 token chat stays private. Controls and candidates must reproduce every independently recorded ID, stop and active KV digest. Reproducing the existing 32K error on A still counts as an incorrect answer.

## Registered comparisons

At each length the first pair runs chat alone. Six more pairs measure A with no history and no interruption before the first delivered token. The chat sender gets a signal at ID one on four pairs and ID eight on two pairs. Another two pairs send chat during the prompt, 250 ms after admission. Both arms go first equally often within each loaded condition.

Measure A from service start to first token. Include the actual and scheduled wait for chat, B's service after a hit and elapsed time until the last output. Show results by order and after removing any one pair. These are repeated launches on one project. They cannot establish generalization or a p95. Idle chat can include first-use overhead.

Advance to new projects only when every rule passes.

* Match the controls, correct routing, active bytes, projection count, first delivery, admission and resumption order. Require every loaded chat to arrive during the intended stage and be answered correctly.
* Stay below 12 GiB sampled process peak, with no missing samples or new swap-outs. Sample again after the final audit with the model retained. This extra check takes place outside the user clocks. Sampling can still miss brief peaks.
* Win at least five of six clean pairs, save at least 3% on the ratio of mean first-token waits, win in both orders and after removing any single pair.
* Reduce the first visible wait and time to last output. Limit any increase in B's mean hit to 3% and the mean intended chat wait to 10%.

## Reproduce

Use the [host setup](../ProjectLiveCheck/ASYNC.md) and OS_Inference revision 1b29abeada306064f76f1a5cdb5791b7eb854812 at S. The stage uses the two pinned M5 sources under PB. Compare the staged manifest with 20b299e75e3501523068c122144d9283ee3cbd6e87e6defce0558001cb4952d4. Keep generated kernels, models and executables outside the evidence folder.

~~~bash
(cd "$S" && python3 -I -B -S Research/ProjectPacked/stage.py --name packed-01 --pbench "$PB")
(cd "$S" && bash "$LOCK" bash .build/project/packed-01/build.sh "$XCODE")
P="$S/.build/project/packed-01/project-probe"
R=Research/ProjectPathCheck/packed.py
# Use fresh folders D and OUT for each N, either 8192 or 32704.
bash "$LOCK" "$PY" -I -B "$R" init "$D" --n "$N" --native "$S" \
    --tokenizer "$T" --binary "$P" --model "$M" --fixtures "$F"
# Record the registration digest as PIN before running.
for i in {0..17}; do
    bash "$LOCK" "$PY" -I -B "$R" run "$D" --index "$i" --pin "$PIN" --native "$S" \
        --tokenizer "$T" --binary "$P" --model "$M" --fixtures "$F" || break
done
"$PY" -I -B "$R" seal "$D" "$OUT" --pin "$PIN" --tokenizer "$T"
# Record the returned digest as STAMP.
"$PY" -I -B "$R" replay "$OUT" --stamp "$STAMP" --tokenizer "$T"
~~~

The first 8K experiment released the shared device lane between processes. That allows a lengthy queue interval between two arms. Retain every pair and inspect the two execution orders separately. At 32K, use [the paired launcher](SCHEDULING.md#reproduction) with STUDY=packed and count=18 to hold the device across adjacent arms. The plan, measurement scope, guards and order are unchanged. Timing a different prompt length cannot rescue an ineligible 8K result.

Each launch writes a single-use start marker. Preserve failed and incomplete attempts separately. Offline replay checks the ordinary host channel and the distinct projection receipt without a device. The device collector also invokes the independent checker on the native branch.
