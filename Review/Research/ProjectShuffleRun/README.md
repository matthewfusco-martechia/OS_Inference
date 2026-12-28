# Standard BF16 merge diagnostic

This is an isolated, same-binary comparison after the [synthetic operator screen](../../docs/prefill/project-cycle2/evidence/shuffle-01/verified.json).
The [earlier aligned comparison](../../docs/prefill/project-cycle2/aligned/verified.json)
missed its 16K speed and follow-up latency gates. Both failures stand. This
series measures one candidate, with no new MLX control or follow-up turn.

## Registered sequence

The [collector](probe.py) runs one fresh process per row in a single exclusive
slot. All rows use the same [private executable](../ProjectShuffleEngine/stage.py)
and OS_SHUFFLE_AUDIT=1. Each row explicitly sets OS_SHUFFLE_MERGE to 0 or 1.
The stock command is probe FILE --max-tokens LIMIT, with default BF16 KV,
zero reuse, no early stop and no other inference options.

| Indices | Input | IDs per process | Merge settings | Expected changed dispatches per process |
|---|---|---:|---|---|
| 0 | context_16k | 64 | 1 | 2,520 |
| 1 | coding_prompt | 450 | 1 | 0 |
| 2 | context_32k | 64 | 1 | 0 |
| 3–14 | context_16k | 64 | 0, 1, 1, 0 repeated three times | 0 or 2,520 |

All 16K runs must cover exactly 63 eligible positions from 16,385 through
16,447. Both other shapes must take the original route, with zero eligible
positions. The marker must show the compiled candidate available for every
run and no unexpected fallback. The first three diagnostics do not contribute
to the six timed pairs. All 1,346 IDs count toward parity, including IDs
after the first EOS. Verify the entire generated stream and its text hash
against all five archived stock results for that case.

## Operator commands

Run at the project-cycle2 root after the separate guarded engine build.
Use a new private output directory under an existing parent. STANDARD_MODEL
must point to the original aligned 14B directory. LOCK is the established
shell lock wrapper. Preserve both printed hashes externally before proceeding.

~~~bash
set -eu
R="$PWD/Research/ProjectShuffleRun/probe.py"
Q="$PWD/Research/ProjectShuffleReview/review.py"
S="$PWD/docs/prefill/project-cycle2/evidence/shuffle-01/data"
E="$PWD/.build/shuffle-engine-01"
D="$PWD/.build/second/shuffle-run-01"
export OS_CORE_QUEUE=1 OS_LOCAL_M5_QUEUE=1 OS_REQUIRE_POWER=1
PIN=$(python3 -I -B -S "$R" init "$D" --engine "$E" --screen "$S")
printf '%s\n' "$PIN"
STAMP=$(bash "$LOCK" python3 -I -B -S "$R" run "$D" --pin "$PIN" --engine "$E" --model "$STANDARD_MODEL")
printf '%s\n' "$STAMP"
python3 -I -B -S "$R" replay "$D" --pin "$PIN" --stamp "$STAMP"
python3 -I -B -S "$Q" "$D" --pin "$PIN" --stamp "$STAMP"
~~~

The plan binds the current review script by hash. Confirm that hash against
the independently frozen version before timing. The collector checks AC,
parent ownership of the lock, unchanged swap-out counts, process order,
storage and an overall 20-minute limit. It checks all six checkpoint hashes
before and after the series, and file identity between children. This may
warm the OS file cache. CPU and GPU utilization samples are prelaunch only.
They cannot certify uninterrupted idle conditions. Periodic AC and swap
checks run during longer processes. Keep interrupted directories intact.
There is no resume from partial rows.

## Replay and clocks

Transfer only plan.json, rows.jsonl and seal.json. The two replay commands
above work offline with those three files, the retained hashes and the
matching research scripts and archived controls. No native checkout,
executable, model, tokenizer or device is needed. The callable
replay(folder, pin, stamp) returns plan, rows, pin and stamp. The
[independent review](../ProjectShuffleReview/review.py) owns the decision
about further study. Collector success only confirms the registered
evidence contract. The retained hashes cannot attest physical execution.

The original CLI provides ttft_s, first_text_s and decode_tps. The first_ns
and visible_ns fields recover their integer offsets from the turn start.
The last_ns offset is first_ns plus the nearest integer to
1,000,000,000 × (ID count − 1) / decode_tps. Each row must round-trip to the
original floating-point values. These are reconstructed endpoints. No
intermediate token times were captured. spawn_ns and elapsed_ns cover the
monotonic interval from immediately before launch through wait4 observation.
wall_s spans the surrounding boundary snapshots. phys_footprint_peak_bytes
and resident_bytes come from the native process. peak_rss_bytes is the
Darwin wait4 high-water mark. The counters overlap and must not be summed.

The [offline tests](test_probe.py) use published synthetic output controls
and invented route, timing and memory records. No binaries are staged.

~~~bash
python3 -I -B -S Research/ProjectShuffleRun/test_probe.py -v
~~~
