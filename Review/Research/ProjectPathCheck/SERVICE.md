# Private prompt evaluation during an interrupt

The experiment changes one scheduling decision in a single research binary at OS_Inference revision f14223154e73c4d9586515cda609b7d44890f64d. The pinned Qwen preparation path returns the entire short input. In both arms the private slot starts empty and processes all 128 IDs at 8192 or all 160 IDs at 32704 together. Each request gets 512 rows of private capacity. All 40 layers must advance to the expected prompt length.

* **conventional** evaluates the prediction, reads the scalar and evaluates all 240 cache planes.
* **coalesced** evaluates the prediction and those planes together, then reads the scalar.

Those counts describe the arrays passed to MLX. A single evaluation can still submit multiple device commands. Both arms convert the same tensors to native buffers, repeat the authorization and cancellation checks, keep the original two-step decode window and charge the same 2.5 GiB KV budget. The preload, agents and ordinary builds keep their original arithmetic. No additional interrupt opportunities are introduced.

## Decision before measurement

Run 8192 first, then assess 32704 separately. Each screen uses four blocks with deadlines 250, 1250, 1250 and 250 ms after A opens. Each block pairs both policies in a direct request and a request during A's prefill with B waiting. Direct goes first in blocks 1 and 3. Conventional goes first in blocks 1 and 2. This makes 16 new processes per size, including eight loaded processes. Each process performs an identical conventional private preload, verifies the seven natural IDs and active state, resets, then verifies zero held history before measuring the new turn.

For each block subtract the direct private time from the loaded private time within each arm. Subtract the coalesced result from the conventional result. Private time runs from the inbox claim to the first visible output. Require a mean saving of at least 20 ms at 8192 and a separately positive mean saving at 32704. Require all of the following as well.

* The direct means for private time and submission-to-visible time must not rise. Loaded means from scheduled arrival and from actual submission must not rise.
* Compare maximum sampled resident bytes, measured MLX peak, lifetime resident peak and lifetime physical footprint separately for direct and loaded processes. None may rise.
* Apply the full [warm](warm.py) checks for active digests, owner rejection, grants, reserve, clock order, natural stop, delivery, reset and native work. Replay all 03–05 references from the corresponding stop evidence. The known incorrect 32704 agent A result remains a task failure even on exact reproduction.
* All eight loaded requests must reach A in prefill and resume before A delivers. Retain late or deferred observations. Require complete visible results, correct chats, sampled residency below 12 GiB, no missed samples and no swap-outs.

The single PROJECT_SERVICE stderr receipt retains the warm fields and adds the arm and private stage record. The collector converts absolute uptime clocks to process-relative nanoseconds. Admission, allocation, preparation, graph construction, explicit evaluation waits, remaining scalar and view work, native entry checks, first ID and visibility must sum to the private interval. The last callback precedes the native return and publication gate. The two MLX snapshots give active, cached and peak bytes immediately after admission and after buffer creation. They overlap the process figures and must stay separate. Host intervals include synchronization and sampling overhead. A short direct turn may fit between memory polls. This screen cannot establish the 100-pair p95 criterion or release readiness.

## Reproduce

From the coordinator checkout, run the offline checks without loading a model.

~~~bash
S="$(cd ../project-private-service && pwd)"
python3 -I -B -S Research/ProjectPathCheck/test_service.py
(
    cd "$S" && mkdir -p .build/service-tests/modules
    cat Research/ProjectSession/PrivateService.swift tests/project/PrivateServiceTests.swift |
        swift -swift-version 5 -module-cache-path "$PWD/.build/service-tests/modules" -DOS_PROJECT_SERVICE -
)
~~~

Use the [combined setup](../ProjectCombinedCheck/README.md) for the approved exclusive launcher LOCK, absolute dependency directory XCODE, prepared fixtures F, checkpoint M, tokenizer T and Python PY. Use a fresh directory D and a separate new destination OUT per size. Build once for both arms and sizes.

~~~bash
export OS_CORE_QUEUE=1 OS_LOCAL_M5_QUEUE=1 OS_REQUIRE_POWER=1
(cd "$S" && bash "$LOCK" bash scripts/project/build.sh "$XCODE" service service)
R=Research/ProjectPathCheck/service.py
P="$S/.build/project/service/project-probe"
N=8192
bash "$LOCK" "$PY" -I -B "$R" init "$D" --n "$N" --profile screen --native "$S" \
    --tokenizer "$T" --model "$M" --binary "$P" --fixtures "$F"
~~~

Retain the printed PIN outside D. Use the single-command launcher for each process. Budget less than 20 minutes per size. The loop stops starting new processes after 17 minutes, leaving three minutes for the last command. This is an operational cutoff. A slow launch can overrun it. Keep any incomplete attempt and report the completed prefix with partial. Never replace failed rows or advance on incomplete results.

~~~bash
start=$SECONDS
for ((i=0;i<16;i++)); do
    (( SECONDS-start < 1020 )) || break
    bash "$LOCK" "$PY" -I -B "$R" run "$D" --index "$i" --pin "$PIN" --native "$S" \
        --tokenizer "$T" --model "$M" --binary "$P" --fixtures "$F" || break
done
"$PY" -I -B "$R" partial "$D" --pin "$PIN" --tokenizer "$T"
~~~

The coordinator can use one exclusive slot for the eight pairs if other studies would otherwise separate each comparison. The [matched launcher](../../scripts/project/matched_pair.sh) rechecks the parent lock, GPU, storage, AC, charge and memory at each index. Start its 17-minute budget after obtaining the lane. Do not combine the two launch methods within one screen. An incomplete study remains incomplete.

~~~bash
export PYTHON="$PY" OSCILLA_MODEL_DIR="$M" TOKENIZER="$T"
bash "$LOCK" bash scripts/project/matched_pair.sh service "$D" "$PIN" 0 \
    --native "$S" --tokenizer "$T" --model "$M" --binary "$P" --fixtures "$F"
~~~

Only seal a complete attempt. Retain the printed STAMP separately. Repeat registration and collection with N=32704 and fresh locations.

~~~bash
"$PY" -I -B "$R" seal "$D" "$OUT" --pin "$PIN" --tokenizer "$T"
"$PY" -I -B "$R" replay "$OUT" --stamp "$STAMP" --tokenizer "$T"
~~~
