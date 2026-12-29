# Extra interrupt opportunities during the first prompt chunk

## What existing clocks can and cannot predict

[opportunities.py](opportunities.py) pins the published [8K](../../docs/prefill/project-cycle2/evidence/w-screen-8192-02/index.json) and [32K](../../docs/prefill/project-cycle2/evidence/w-screen-32704-01/index.json) warm screens and checks the report and eight generation records per length. Each of those jobs read A's full first chunk *before* the real chat signal. This lets us examine complete prompt-poll clocks without substituting interrupted traces or accessing unfinished trials.

For each trace take 100 illustrative deadlines at 14 ms intervals from 50 through 1,436 ms after the inbox opened. Keep every observed poll fixed, subdivide each gap equally, and allow one bonus cut in the very first gap for initial KV when subdividing. Use the next opportunity at or after submission. Take the 95th smallest **deadline to poll** interval for that trace, then the median of those eight quantiles. All entries are milliseconds.

| Length | Assumed wake delay | Observed cuts | Two intervals | Three | Four |
|---|---:|---:|---:|---:|---:|
| 8K | 0 | 54.89 | 27.30 | 18.03 | 13.64 |
| 8K | 3 | 58.02 | 30.64 | 21.26 | 16.53 |
| 8K | 5 | 59.60 | 32.30 | 23.37 | 18.54 |
| 32K | 0 | 53.47 | 26.60 | 17.75 | 13.26 |
| 32K | 3 | 56.81 | 29.83 | 20.67 | 16.30 |
| 32K | 5 | 58.45 | 31.63 | 22.93 | 18.19 |

Only the original host clocks were measured. Evenly spaced, zero-cost cuts are a timing illustration. Real operations are unequal, synchronization costs time, and the service time after pickup can vary substantially. The hypothetical deadlines were never delivered. No p95 wait, scheduler improvement, service bound or eligibility follows from this table.

## The separate 8K test

[stage.py](stage.py) requires the 43-file source inventory of OS_Inference 55a4da56814f2b356a10a2c25515bc1273cd73fe from the [finer schedule](../ProjectPathCheck/SCHEDULING.md). It writes only a fresh, disposable source copy. The experiment uses the same binary, graph, affine4 projections, widths and observers on both arms. It requires an explicit polling arm and registration label. The registered panel accepts only 8,192 IDs, the original agents and their private 128-ID ticket.

The pinned Qwen3 block uses `down(swiGLU(gate(x), up(x)))` with x equal to the normalized post-attention residual. [Projections.swift.in](Projections.swift.in) calls each original linear exactly once, borrows its existing lazy output and requires the identical x object. It checks all 39 complete prefill MLPs with BF16 shapes [1,m,5120] and [1,m,17408]. The 40th layer needs only KV for this graph. A has m=2048. B reuses only the authorized 6144 rows and has m=2047 in the remaining prefill before its logits token.

| Arm | First poll | Subsequent cuts per layer i from 0 through 38 | Maximum first-chunk polls |
|---|---|---|---:|
| fine | KV0, code 41 | gate 42+i, next KV 1+i | 79 |
| four | KV0, code 41 | x 81+i, gate 42+i, up 120+i, next KV 1+i | 157 |

Both retain the original cancellation checkpoints, synchronized serial GPU lane, mutex, single receipt, native drain, uninterrupted later chunk schedule and natural stops. A successful pickup releases diagnostic references before serving the private turn, closes that job's polling window and continues the original graph. No private input is processed before admission. The host checks the scope, lease, negative grants, preload and empty reset, then the two workers, private grant, all committed digests, ACK and revocation. No change is made to the original host, inbox, ledger, model or native decoder.

Each synchronized projection records start and completion clocks, logical tensor bytes while held, and MLX active and peak bytes before and after, plus cached bytes after. A's x is 20 MiB and each gate or up is 68 MiB. These logical sizes do not prove a new backing allocation. The net allocator change includes other allocations and releases. The peak increase measures a change in a running maximum. Neither identifies scratch with certainty. KV is verified separately. A, its paused private chat, and B normally require 495, 405 and 630 MiB respectively against 2,560 MiB. The chat spends 22.5 MiB of the 112.5 MiB protected allowance. Final retained state occupies 517.5 MiB. Never sum MLX, process or KV peaks. All new waits, shape checks, counter reads and authorized work remain charged on their actual paths.

## Registration and decision

[study.py](study.py) binds the source and driver hashes, model, approved fixtures and existing natural controls at registration. It repeats the same eight loaded deadline pairs at 50, 848, 442, 1240, 246, 1030, 638 and 1436 ms, alternating the first arm. The reader must serve the original sender on A's first eligible poll before the first prediction. The checker reuses the frozen boundary validator, extending only the first-chunk sequence for four. All later polls, callback clocks, active states, score checks and warm depth-two decoder counts remain checked. Missing, reordered, ambiguous or duplicate pickup evidence cannot qualify. Samples must correspond one-for-one to the projection codes, before each poll. Capture uses one stdout trace and the standard ready/ACK, then one PROJECT_PROMPT_POLLING marker on stderr. The marker retains arm=fine and identifies the actual extension in polling=fine or four. Captured counts refer to complete layer triples. Evaluated counts refer to synchronized individual projections.

* Require 1,008 delivered IDs, 48 correct turns and active states, and 112 separate preload IDs. No late route, failed turn, missed sample or swap-out can qualify. The sampled process estimate must stay below 12 GiB and all actual KV checks must pass.
* Require at least five of eight faster deadline-to-visible times, at least 5 ms mean saving, shorter mean submission-to-visible time and shorter mean time to pickup from both clocks. At least two wins must use x or up and improve all four intervals individually. Faster private service or producer wakeup alone earns no new-cut credit. Report the full per-pair wake, queue and service decomposition including misses.
* Require no more than 3% increase separately in mean A and B begin-to-first-ID intervals and in mean common-start-to-last-delivery time. Keep the four separate maxima for sampled process bytes, MLX peak, lifetime resident and physical footprint bytes. Report exact signed differences and hold on any rise.
* Even a pass would justify only review for a new matched-idle study. No operational recommendation or p95 qualification. Both scheduled and actual submission waits would still require 100 matched idle/loaded pairs, separate profiles and the original 1.10 times nearest-rank criteria. The existing registered studies stay independent.

## Reproduce

Run the CPU-only checks from the research root. Without the reviewed native sibling the optional in-memory render test skips. The other tests use published seals and invented timing receipts.

~~~bash
R=Research/ProjectPromptPolling
python3 -I -B -S "$R/opportunities.py"
python3 -I -B -S "$R/test_polling.py" -v
~~~

The following is for a separately approved owner-run experiment. Use the [existing device setup](../ProjectPathCheck/SCHEDULING.md) with the approved Release products XCODE, locked AC queue LOCK, approved interpreter PY, model M, tokenizer T and frozen control fixtures F. Supply new private directories OUT and D. The source inventory must match 2891babe6bcc1a7a5b7de8753cfabdd8b9fc7a9f09731c8207b5e3c18d4fe123. The generated build script also checks the dependency source pins. Bind the actual binary separately through registration.

~~~bash
set -eu
export OS_CORE_QUEUE=1 OS_LOCAL_M5_QUEUE=1 OS_REQUIRE_POWER=1
BASE="$PWD/../project-prompt-boundaries"
python3 -I -B -S "$R/stage.py" --base "$BASE" --out "$OUT"
bash "$LOCK" bash "$OUT/scripts/project/build.sh" "$XCODE" polling boundaries
python3 -I -B -S "$R/stage.py" --base "$BASE" --out "$OUT" --check
polling_probe() {
    bash "$LOCK" "$PY" -I -B "$R/study.py" "$@" --native "$OUT" --tokenizer "$T" \
        --model "$M" --fixtures "$F" --binary "$OUT/.build/project/polling/project-probe"
}
polling_probe init "$D" --n 8192 --profile screen > "$D.begin"
pin=$(tail -1 "$D.begin")
for ((i=0;i<16;i++)); do
    polling_probe run "$D" --pin "$pin" --index "$i" || exit 1
done
"$PY" -I -B "$R/study.py" seal "$D" "$D.sealed" --tokenizer "$T" --pin "$pin" > "$D.stamp"
"$PY" -I -B "$R/study.py" replay "$D.sealed" --tokenizer "$T" --stamp "$(tail -1 "$D.stamp")"
~~~

Stop on a process, resource, identity or replay error. Preserve started markers, failed observations and every unqualified pair. Never repeat an attempted index. Keep registration and seal hashes independently. Use the original partial command only for completed records. Do not select timings or advance from a partial study.
