# AC-02 natural completion and active state

This isolated follow-up compares the frozen G64 reference with the corresponding M5 Pro native prefill route. It measures natural answers on the **same four previously seen AC-02 documents**. None of their prepared-ID digests overlaps the eight [backend comparison inputs](../ProjectBackendQuality/README.md). The registration checks that disjointness. **No competitive ranking is possible.** The clocks are instrumented. They do not replace the clean forced TTFT study, establish deployment eligibility or authorize dispatch.

## Registered workload

Each index is one fresh process with the same aligned Qwen3-14B affine4 checkpoint, 4× YaRN, G64 KV, zero reuse, one greedy natural generation and a 64-ID maximum. The first ordinary stop counts in the delivered stream. Both arms keep the original chunking, capacity, route settings and positive native counters. The [AC-02 order](../../docs/prefill/project-cycle2/evidence/ac-02/data/records/plan.json) is repeated without the diagnostic jobs. Within a document the second pair reverses the first.

| Indices | Length | Document | Order | Expected natural IDs | Frozen answer |
| --- | ---: | --- | --- | ---: | --- |
| 0–1, 4–5 | 8,192 | Dictionary | ref / m5extended, reverse | 56 | 8/8, correct stop |
| 2–3, 6–7 | 8,192 | Logbook | m5extended / ref, reverse | 56 | 7/8, wrong stop |
| 8–9, 12–13 | 32,704 | Dictionary | ref / m5attnl, reverse | 57 | 0/8, wrong stop |
| 10–11, 14–15 | 32,704 | Logbook | m5attnl / ref, reverse | 64 | 4/8, cap |

These are expectations from already archived forced streams. There are **no measured natural timings** in this folder. All 932 delivered IDs, including stops, must match the corresponding archived prefixes. Wrong and capped answers remain failures of strict completion even when they match exactly. Only the 8K dictionary can yield correct-completion waits under these anchors. All four documents remain in the time and quality denominators. No capped answer receives stop credit.

The [TimedState parent](../ProjectTimedState/README.md) must replay cleanly for all eight jobs with all four state pairs and 512 IDs. Supply its independently retained registration and evidence hashes throughout. Both new arms must match its prompt digest after drain. For each document the active digest over all logical rows must match across both arms and both orders. Only the capped 32K logbook has the same active extent as its forced parent and must also match that parent's full digest. A shorter digest cannot be derived by truncating the parent's SHA-256.

The native decoder consumes the previously generated token when producing the next one. The logical active extent is `n + delivered − 1`. A speculative queued write after an early stop is drained and lies outside this extent. The observer checks the reusable prefix against all delivered IDs, with the ordinary API's final-token limit. This establishes the matching prefix and does not prove the physical absence of later writes. Hashes cover 240 checked planes in the parent order, eight heads at the true pitch, skipping padding. Native generation, Metal kernels and weight objects are unchanged.

## Timing and custody

[clocks.py](clocks.py) gives the existing [socket observer](../ProjectBackendClocks/wire.py) a separate natural AC contract and a 360-second deadline. The armed Swift sink sends each ID before stop suppression, with in-child text rendering disabled for both arms. A single parent implementation decodes each prefix with the pinned tokenizer. Delivery includes IPC, buffering and observer cost. A new process can still see warm files.

* Engine times start after GO. Parent clocks begin before process creation or immediately before GO. They are never mixed to compute a latency. First visible text is the first completed nonblank prefix decode before a replacement character. It is host availability, with no UI claim.
* A stop ends at host receipt. A cap ends at decoding the last prefix. Only a visible strict answer and a stop can earn completion credit. The original numeric field extraction remains separate.
* Native drain, generation return, host wire drain, hashing, process exit and supervision are separate. `elapsed_ns` charges launch through observer completion including the child audit and reap. `collect_ns` also includes collector setup and join. `supervision_ns` adds checks from before the attempt marker through postflight, excluding command setup, replay, final record serialization and wrapper overhead. Do not sum overlapping intervals.
* Authorization requires a passed inner observation **and** an explicitly recorded successful outer return. The return is bound to the registration, sequence, immutable attempt marker, receipt and prior outer digest. An operator-supplied code is an attestation and is not independently witnessed by the Python reader. The first unresolved or failed attempt stops the panel. Unknown durations remain unknown. Before any action, preserve a torn or anomalous record for review. Never retry or delete a marker.
* Guard conditions include the parent host and ten-input registration, AC power, no additional swap-outs, idle CPU readings ≥65%, GPU ≤15%, 16 KiB pages and more than 10 GiB free storage. Peak samples, reported process footprint and RSS, and wait4 peak RSS must each stay below 12 GiB. Monitor every 750 ms with at least two live samples and a 1.5-second maximum gap. The existing single late or exit poll rule and 100 ms wall skew limit apply. Sampled maxima cannot establish physical upper bounds. The 16 process deadlines total 96 minutes, excluding setup, preflight, postflight and cleanup. On error the collector terminates and reaps its own process group with a three-second reap limit.

## CPU checks and sources

From the research checkout use Python 3.10 or newer. The second test additionally requires the approved read-only pbench Swift snapshots and recipes. Both use only synthetic process conditions, a fake child and an in-memory socket stand-in. The optional private dry run checks the immutable Release dependencies.

~~~sh
R=Research/ProjectNaturalState
python3 -I -B -S "$R/test_natural.py" -v
python3 -I -B -S "$R/test_natural.py" --sources "$PB" -v
python3 -I -B -S "$R/stage.py" "$PB" --dry
~~~

Portable dependencies are the pinned TimedState source, template and public inputs, the reviewed BackendObserver, BackendClocks wire and BackendQuality reader with its frozen public inputs, and their checked dependencies. Tests also use the original TimedState fixtures. Physical registration and replay use tokenizers 0.22.2 and the authorized tokenizer file. Offline replay does not read weights or access hardware.

| Stage | SHA-256 |
| --- | --- |
| TimedState manifest | 4baab5ab0ec1eb368896f4e5f8e9a595b4b38161a43073310669e5f8a20a3464 |
| Natural Swift set | b9abeecfd154c9edb9be1432a26cd11cdfb0ecfe46018fe0bbc027cb85d22726 |
| Natural manifest | 056ad729363047517f10c9eca2ac9b74049f11677d0ea6d14c1ef0a93d18f87d |

## Private single-queue procedure

The coordinator alone handles compilation and execution. Use Bash with the authorized lock wrapper, the original private pbench as PB and the aligned model in OSCILLA_MODEL_DIR. Supply absolute paths to new private S and D below .build, outside PB, with existing parents. Use the approved Python interpreter PY, tokenizer T, completed TimedState evidence directory TS and its external TPIN and TSHA. Store pins and logs outside both record directories.

~~~sh
set -eu
umask 077
export OS_CORE_QUEUE=1 OS_LOCAL_M5_QUEUE=1 OS_REQUIRE_POWER=1
R=Research/ProjectNaturalState
P=(--timed "$TS" "$TPIN" "$TSHA")
B=(--pbench "$PB" --slot "$S")
test "$(python3 -I -B -S "$R/stage.py" "$PB" "$S")" = 056ad729363047517f10c9eca2ac9b74049f11677d0ea6d14c1ef0a93d18f87d
for n in nsref ns8 ns32; do bash "$LOCK" bash "$S/build$n.sh"; done
python3 -I -B -S "$R/stage.py" "$PB" "$S" --check
PIN=$(bash "$LOCK" "$PY" -I -B "$R/study.py" init "$D" "${P[@]}" "${B[@]}")
printf '%s\n' "$PIN" >"$D.pin"
natural_attempt() {
    local i=$1 rc
    if bash "$LOCK" "$PY" -I -B "$R/study.py" run "$D" "${P[@]}" "${B[@]}" --pin "$PIN" --index "$i"; then
        rc=0
    else
        rc=$?
    fi
    python3 -I -B -S "$R/study.py" outer "$D" --pin "$PIN" --index "$i" --code "$rc" || return 1
    return "$rc"
}
for i in {0..7}; do natural_attempt "$i" || break; done
"$PY" -I -B "$R/study.py" status "$D" "${P[@]}" --pin "$PIN" --tokenizer "$T"
~~~

`run` reports a provisional row with missing outer status until the separate `outer` call. The stage blocks index 8 until all eight short observations and outer returns pass. Inspect the status for eight verified and no failure. Stop on any failed or uncertain check. The second phase uses the same shell and registrations.

~~~sh
for i in {8..15}; do natural_attempt "$i" || break; done
~~~

Seal the final panel or an adverse partial using a new absolute export directory SEALED. Keep the evidence field from the summary independently as STAMP. A partial or adverse panel returns 1 with its report, including all deferred slots. If a guard return is unavailable, leave it absent. The export preserves that uncertainty. A schema or integrity exception requires retaining the original evidence.

~~~sh
"$PY" -I -B "$R/study.py" seal "$D" "${P[@]}" --pin "$PIN" --tokenizer "$T" --out "$SEALED" >"$D.summary"
"$PY" -I -B "$R/study.py" replay "$SEALED" "${P[@]}" --pin "$PIN" --tokenizer "$T" --evidence "$STAMP" >"$D.replayed"
cmp "$D.summary" "$D.replayed"
~~~

For authenticated offline integration, `study.py::replay(root, pin, evidence, (TS, TPIN, TSHA), tokenizer)` returns the same report for an absolute Path root. It never launches a child. Preserve the record seal and external wrapper logs separately.
