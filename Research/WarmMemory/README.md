# Where the 8 MiB startup difference appears

**Keep the interruption veto.** The [32K interruption study](../../Review/docs/prefill/project-cycle2/evidence/interrupt-32704-01/verified.json) saved an average of 45.36 ms over four pairs. Two absolute process peaks increased. This independent audit uses earlier controls to locate the first visible memory difference. The allocation responsible is still unknown.

From this directory run the following offline checks. They use only public source and already published synthetic records.

```sh
python3 -I -B -S audit.py
python3 -I -B -S stage.py
python3 -I -B -S test_heap.py -v
```

## Published observations

The audit checks each study against a fixed public index digest and the linked report or record digests. The split thresholds of 65 MiB at the standalone tokenizer endpoint and 146 MiB for post-preload peak RSS describe the visible gaps in these historical data. These groupings were chosen after the fact. All rows remain included. Groups are unrelated to arm assignment and provide no adjustment to the prescribed maxima.

In the separate footprint-02 host, LaunchFootprint/stage.py inserts the tokenizer point in Oscilla.swift immediately **before** PromptReader construction. The following are differences in median bytes between the upper and lower tokenizer footprint bands, divided by 1,048,576. Both strata are tiny.

| Length | Low / high | Setup footprint | After tokenizer footprint | After tokenizer internal | After tokenizer RSS | Footprint peak so far | Ready footprint |
|---|---:|---:|---:|---:|---:|---:|---:|
| 8192 | 3 / 1 | 0.188 | 8.063 | 8.063 | 8.047 | 0.016 | 8.266 |
| 32704 | 1 / 3 | 0.031 | 8.047 | 8.016 | 7.984 | 0.000 | 8.719 |

The live footprint and internal-byte difference already exists as the tokenizer returns. Native attention scratch, chat KV and unqueued predictions have yet to run in this host. A near-identical earlier maximum can hide an 8 MiB live difference. This sample spans Swift runtime work and tokenizer loading, including the async return. It cannot assign a specific table, zone or framework. The project reader opens its native handle first and then loads the tokenizer at Apps/BaselineBench/Sources/OscillaSessionKit/ProjectReader.swift:274–279, so that path needs its **own** witness.

In the two public warm tails, reported MLX counters at the reset boundary were identical across 400 processes. Active was 8,307,927,048 B, reusable cache 0 B and high 8,705,002,520 B. All reported zero retained preload rows. The old precommit screen had the same readings in all 16 processes. Warming, reset, physical allocator reclamation and process peaks answer different questions. WarmControl.swift:35–69 already uses an autorelease pool, synchronizes, clears MLX cache, performs an empty audit and samples before resetting the MLX peak. The request then starts in InteractiveContract.swift:355–373. A process lifetime maximum cannot be reset that way.

| Public study and mode | Low / high | Reset peak RSS gap MiB | Final live RSS gap MiB | Final lifetime footprint gap MiB |
|---|---:|---:|---:|---:|
| w-generation-32704-01 idle | 62 / 38 | 8.063 | 8.070 | 8.039 |
| w-generation-32704-01 loaded | 59 / 41 | 8.031 | 8.078 | 8.047 |
| w-prompt-32704-01 idle | 55 / 45 | 8.016 | 8.031 | 8.031 |
| w-prompt-32704-01 loaded | 55 / 45 | 8.047 | 8.141 | 8.047 |
| v-screen-32704-01 idle | 7 / 1 | 8.109 | 8.094 | 8.078 |
| v-screen-32704-01 loaded | 5 / 3 | 7.953 | 7.953 | 7.969 |

All original failures remain, including all five memory vetoes on the old precommit screen and 208 wrong A answers across the three studies. No later score can convert these into correct answers. The final live RSS separation makes a historical spike alone a poor explanation for those cohorts. Zero cached MLX bytes also makes an additional MLX clear at reset a poor first intervention. Veto builds do not select the parallel hash mode. CheckpointLease.swift uses one 4 MiB hash buffer with scoped deallocation in that profile.

## Small prospective discriminator

The disabled source composition uses the public 44-file native inventory `348c97fe2972419aa1ad33ed8cd2d78eee13301ddcaaf281cbf0ea26148d9dea` and the pinned GenerationInterrupt transformation. Its separately pinned composition is `8a41abc2c0709b8aa931f492c7a9bec7b30b637682cbfb708c31ea94433a1c0b`. The historical stage checked a different native snapshot. No binary equivalence is assumed. The isolated output hash is `7232e62fcd233cbd45be19627827a0820b9817f99e33f7b1b52ed4b34f0d6892`. The script returns a byte dictionary in memory only. No original file or controller is changed.

The single intervention is one advisory request for 8 MiB of free space from the process's default malloc zone after the tokenizer returns. The matched watcher skips it. No alternate tokenizer, prediction hint, extra device synchronization, key, prompt, precomputation or cache eviction is introduced. The actual tokenizer stays strongly owned and functional. The advisory return can be zero or larger than the goal. It does not prove that pages were returned or that a later peak has fallen.

If independently approved, first verify the Darwin bridging header and allocator APIs in a separate compiler check. A new isolated target would use the original build inputs with variant heap-observer and profile veto. A new supervisor would require its own signed-off inputs, registration, process coverage and the original held lock. Keep all existing power, swap, output, visible text, active state, preload, ownership, timing, ACK, source and termination checks. Use exactly the eight fixed 32K direct trials below from one executable. Both arms always select the original generation-interrupt `old` branch, ring one. No interruption is attempted. The sole purpose is to test a startup cause without a scheduling confound.

* Commands are `interactive heap-32704-00 alone 0` through `interactive heap-32704-07 alone 0` after the regular fixture directory and 32704 arguments. Use the original warm, ACK, queue and power flags plus `OS_PROJECT_GENERATION_INTERRUPT=old` and `OS_WARM_HEAP` values watch, relief, relief, watch, relief, watch, watch, relief, in order. Never select runs based on memory, skip a row or retry a missing arm.
* The existing single stderr marker gains one heap field. The six rows are before native open, before tokenizer, after tokenizer, immediately after the intervention window, after prompt-model setup and after the empty reset audit. The original clocks remain. Charge the entire process, including startup and the request for allocator relief. The original recursive clock normalizer handles points_ns, start_ns and end_ns. Each pair brackets the sampling work. Heap and task reads are sequential. The columns are in contract.FIELDS. No addresses or token values enter the added record.
* Pass the cleaned copy through the unchanged Interrupt.verify via contract.verify after the normal trace checks. Only pass complete verified rows to contract.compare. Any safety, fidelity, coverage or resource failure stops the diagnostic. Record any positive increase in any original maximum as a veto. An allocator response with a peak rise remains a failure. There is no credit, timing claim or automatic permission from this diagnostic.
* Require one gap of at least 6 MiB in the internal-byte increase during tokenizer setup, both arms in each band, and at most 2 MiB spread within either band. Otherwise the result is inconclusive. A separation of at least 6 MiB in malloc bytes in use points toward live allocation instead. For a pressure response require stable high-band watchers, reported release and an immediate decrease of at least 6 MiB in internal, resident and footprint readings for **every** high-band treatment, with at most 1 MiB change in bytes in use. Require at least 6 MiB separation through reset as well. No persistence or no observable release rejects this intervention for this purpose.
* The default zone counters describe live allocation and allocator capacity in that zone only. Other zones, VM mappings, GPU buffers and dirty but reusable pages can differ. No combination of these counters proves object identity or grants memory credit. A response supports a reclaimable-storage hypothesis. Only a separate newly approved, complete old-versus-cut comparison applying any verified startup change symmetrically could evaluate interruption. All previous absolute gates must remain unchanged.
