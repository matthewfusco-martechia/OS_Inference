# Isolated BF16 decode merge

This disposable CLI changes only the second attention pass in the eligible
16K decode steps. The [operator screen](../ProjectShuffledMerge/README.md)
passed on synthetic inputs. Its timing does not establish a gain for the
engine. This study leaves the stock executable, prompt reader, command
source, app, MLX, caches and timing callbacks unchanged.

## Owner procedure

From project-cycle2, use the adjacent project-interactive-check at
`a21dc7fac2ce96e5e376af82a3367e11bbeb2167` with its original Release
products. The dry checks need no compiler, device or model access.

~~~sh
R="$PWD/Research/ProjectShuffleEngine"
SLOT="$PWD/.build/shuffle-engine-01"
python3 -I -B -S "$R/test_stage.py" --native
python3 -I -B -S "$R/stage.py" dry
~~~

The owner builds once in a new direct child of .build. The exclusive
launcher supplies OS_CORE_QUEUE=1 and OS_LOCAL_M5_QUEUE=1. Both commands
below must print the same compact receipt. Use the guarded
[collector](../ProjectShuffleRun/probe.py) for every device comparison.

~~~sh
bash "$LOCK" python3 -I -B -S "$R/stage.py" build "$SLOT"
python3 -I -B -S "$R/stage.py" check "$SLOT"
~~~

The stock native link input is one aggregate OscillaEngine.o. Linking it
beside a new backend would leave an ambiguous provider. The overlay replaces
that object with five translation units, four byte-identical sources and
the modified MetalBackend.mm. It recompiles the unmodified Command.swift,
links the pinned Release session and other dependencies, and reuses the
resource bundles. The stock arm in this comparison is the original dispatch
in the *same* relinked binary. Compare its outputs with the archived stock
answers too.

## Route and proof

The collector starts one ordinary `oscilla probe` per process. The explicit
arms OS_SHUFFLE_MERGE=0 and OS_SHUFFLE_MERGE=1 both prepare the optional
pipeline at initialization. Only 1 selects it. Missing or other values
retain the original pipeline. The active shape requires the original
48 GiB Apple M5 Pro, 40 layers, 40 query and 8 KV heads, 128 channels, the
non-YaRN 14B configuration, BF16 cache of capacity 17,664, and exactly
256 blocks. Eligible steps have positions 16,384 through 16,446 inclusive
and 16,385 through 16,447 active rows. Incompatible geometry or unavailable
pipelines leave dispatch on stock.

OS_SHUFFLE_AUDIT=1 emits one private stderr line after the first drained
generation. The example below ends in a single LF. With auditing off the
overlay emits nothing. Stdout retains the stock response schema.

~~~text
OS_SHUFFLE {"available":true,"eligible":63,"fallback":0,"first":16385,"last":16447,"requested":true,"schema":1,"shuffled":2520,"steps":63}
~~~

| Forced input + output | Steps | Eligible | First and last row counts | Selected layer dispatches, off / on |
|---|---:|---:|---|---:|
| 16,384 + 64 | 63 | 63 | 16,385 – 16,447 | 0 / 2,520 |
| 32,768 + 64 | 63 | 0 | 0, 0 | 0 / 0 |
| 42 + 450 | 449 | 0 | 0, 0 | 0 / 0 |

Prefill supplies ID one. The backend counts committed steps and selected
pipeline dispatches at the layer call site. A requested eligible step
without the optional pipeline increments fallback. The experiment requires
available=true, fallback=0, the exact requested boolean and the entire
expected line on every arm. A failed process cannot be accepted from its
marker alone. These are host routing counters after normal queue completion.
They do not measure GPU time or fingerprint active KV bytes. Fixture, model,
forced length, output parity and absence of prompt reuse are independent
collector gates.

## Custody

The SHA-256 of stage.py is
`b66e8ac59e087a494fa2640feddcd2b344bfc6b3ac9b0701a2b70f3a7b870584`.
The source generator replays the sealed shuffle-01 records and checks the
exact shader and native and Release input inventories. The generated
stage.json has SHA-256
`60a686e80ba84b8010938259486009861f106ed5b7fd8589db02c927d0add5f8`.
The shader is
`c6f90042469c32922f203550edface596241a8f9edce7b65dc123fdabde99f35`.

On the build host, `check(slot)` regenerates the expected inventory in
memory and validates the staged sources, bundle and header links, binary,
all five objects and build.json. Freeze the returned receipt in the
comparison plan before inference. Portable `check_receipt(obj)` validates
metadata and fixed pins only. It cannot rehash absent native artifacts.
The portable tests run with `python3 -I -B -S "$R/test_stage.py"`.
