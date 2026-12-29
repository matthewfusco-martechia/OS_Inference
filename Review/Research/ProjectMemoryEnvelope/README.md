# Joint KV and device admission

This C++17 research helper answers whether one proposed request fits **both** its existing KV quota and a host-supplied whole-device working memory allowance. It has no allocator, implicit eviction, mode selection or persistent state.

## Use

Include [MemoryEnvelope.h](MemoryEnvelope.h). Link [MemoryEnvelope.cpp](MemoryEnvelope.cpp) and the unchanged [ProjectBudget.cpp](../../Sources/OscillaEngine/ProjectBudget.cpp) once. Add `Sources/OscillaEngine/include` and this directory to the header search path. All sizes are bytes.

~~~cpp
using namespace osc::research;
Memory memory{deviceCeiling, residentNonKV, otherReserved};
Estimate e = estimate(request, memory, addedScratch);
if (e.admission == Admission::Run) {
    // While still serialized, reserve the incremental live allocations.
}
~~~

* `e.kv` preserves the planner's staging, alignment and foreground rules. `e.required` equals `e.kv.required_bytes + residentNonKV + otherReserved + addedScratch`. Equality fits. A representable excess on either quota returns `Defer` with both requirements. Invalid work, a zero device ceiling, a zero resident estimate or arithmetic overflow returns `Invalid` and zero sizes.
* Charge the loaded model once in `residentNonKV`. Count all simultaneously resident models during reload. Avoid adding a process RSS or peak that already includes KV and scratch. Include coexisting non-KV workspace and headroom in `otherReserved` and only additional workspace in `addedScratch`. Check sums for overflow before passing preaggregated inputs. Reject unknown costs upstream.
* Preserve all committed KV, including the old target and stale mappings, until commit or verified release. For each paused job, add just its unpublished `kv.extra_bytes` to `in_flight_bytes` and its outstanding scratch to `otherReserved`. The planner adds one KV reserve on background admissions. `OSC_KV_CHAT` spends that reserve. If the host separately protected foreground scratch, move that specific allowance into the active job charge when claimed.
* The host must serialize estimate, reservation and release across all users of a device, validate grants and exact token boundaries, and retain live charges through cancellation and drain. Compare modes using the same snapshot. A refusal changes nothing. The fixed KV planner models affine4 group 64 at 46,080 bytes per row. It cannot certify different cache layouts.

## Reproduce

Run from the review root with Python 3 and a C++17 compiler. The script checks both planner source hashes, compiles only the three small CPU sources in a disposable directory here and compares the test vectors against sealed synthetic records. In a split checkout supply `--engine PATH/TO/Sources/OscillaEngine`.

~~~sh
python3 -I -B -S Research/ProjectMemoryEnvelope/check.py
~~~

The [eight registered queues](../ProjectCorrectThroughput/README.md) use 16 KiB pages, a 2,560 MiB KV ceiling and 112.5 MiB of foreground KV reserve. Columns below use MiB. The switch bits request sharing and chat priority. The first three numeric columns show recorded KV charges. The last column is **hypothetical**, adding an 8 GiB model and 1 GiB combined non-KV reservations and workspace to the largest accepted requirement.

| Input | Bits | Max admitted KV with reserve | Refused B with A retained | Final KV | Example total |
|---:|:---:|---:|---:|---:|---:|
| 8192 | 00 | 877.5 | — | 787.5 | 10093.5 |
| 8192 | 10 | 607.5 | — | 517.5 | 9823.5 |
| 8192 | 01 | 900 | — | 787.5 | 10116 |
| 8192 | 11 | 630 | — | 517.5 | 9846 |
| 32704 | 00 | 1552.5 | 2992.5 | 1462.5 | 10768.5 |
| 32704 | 10 | 1687.5 | — | 1597.5 | 10903.5 |
| 32704 | 01 | 1575 | 3015 | 1462.5 | 10791 |
| 32704 | 11 | 1710 | — | 1597.5 | 10926 |

Under the example 12 GiB total ceiling both refused B requests would fit the total alone. The KV cap still defers each until the owner releases A. Their lower final allocations hold one fewer agent. The separate replacement test retains both 32K histories and an old short chat. Replacing one matched tail requires 1,822.5 MiB of KV with reserve. A maximum foreground interruption can use exactly that allowance.

The remaining tests exercise overlapping reloads, partial restore and mapping only, a larger creation chunk than tail, multiple pending reservations, one-byte cap edges, overflow and malformed typed requests. These are accounting tests. They establish no measured process peak, device safety margin, parallel execution support or latency result.
