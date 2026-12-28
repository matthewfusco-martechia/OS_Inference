# Four-session replay of a captured decode layer

This research host compares the [existing grouped GQA5 shader](../../docs/prefill/project-grouped-decode/README.md)
with the separate grid and a one-query contiguous-cache oracle. It takes
one layer of actual model tensors from the registered synthetic project
only. It has no checkpoint, prompt reader, generation or app dependency.

## Prepare the isolated host

Run the tests in the checkout with the registered engine sources. In the
isolated profiler checkout append `--engine ../project-session` to both
Python commands. Staging refuses existing destinations. Use a private,
fresh `DEST` and the existing single-device queue for builds and launches.

```sh
R=Research/ProjectAttentionReplay
python3 -I -B -S "$R/test_replay.py"
python3 -I -B -S "$R/stage.py" "$DEST"
bash "$DEST/build.sh"
```

The generated source manifest SHA-256 is
`d334914f9f625f28d06cee270c5edf1e8b0719d9e9d97f5f2486691f4bf511b6`.
The parent shader digest stays
`4539501e7818943afca43ce5df6c6f8480b70422524c8f9aa5448972f31922af`.
The generator first reconstructs the parent stage and checks its original
receipt. It keeps the shader, block selector, grants, two-pass submission,
timers, buffer strides and bitwise checks. It removes the random fixture
generator.

## Replay contract

The independent trial wrapper manages capture, registration, AC power,
clock continuity, swap checks, cleanup and evidence replay. Its child
runs from `DEST` with `OS_CORE_QUEUE=1` and `OS_LOCAL_M5_QUEUE=1` set by the
lock owner. Its invocation is `./bench N /absolute/private/capture`.
Use one new capture per length. Never put a vector directory under version
control. The host reads only active rows from this disposable directory
and emits one JSON object on success. The wrapper should remove all 14
private files even if replay fails. Keep only the sanitized metrics and
the evidence accepted by the independent checker.

| Input IDs | Position | Packed public rows | Active rows per private history | Group partitions |
| ---: | ---: | ---: | ---: | ---: |
| 8,192 | 8,192 | 6,144 | 2,049 | 256 |
| 32,704 | 32,704 | 30,660 | 2,045 | 256 |

Position is zero-based. At decode step zero, the first generated token
has just appended one KV entry. The host checks the manifest's source,
workload, case order, layer 20, shapes and all SHA-256 values using exact
compact sorted JSON. The directory must be private (0700) and contain
only `capture.json`, `public.bin` and four sets of `qI.bin`, `tailI.bin`
and `outI.bin`, with I from 0 through 3. They must be owner-only (0600)
regular files without links. The directory and files belong to the
effective user. These integrity checks rely on the wrapper to authorize
the original synthetic capture.

Each query and captured native output has 40 × 128 little-endian BF16
values. Each cache file stores the K codes, scale and bias planes followed
by the V planes. Each plane has eight heads in order with no row padding.
Every head-row has 64 bytes of packed codes, four of scale and four of
bias for each of K and V. Upload restores the original pitches and leaves
unused scale and bias entries poisoned.

## Checks and clocks

1. The host rejects seven invalid route or ownership configurations. Each
   stock invocation uses one private history and the public rows in a
   separate contiguous cache. Require every native BF16 output to agree.
2. Change only the last owner's private V biases in memory. Recompute its
   stock result and require it to change. Both grids must reproduce it
   and all unchanged siblings. Restore the original bytes and check the
   full oracle digest again.
3. After a restored warmup for each grid, time four AB BA cycles. A is
   the separate grid, B the grouped grid. Both process all four queries
   together using one command buffer and the same final reduction.
   Every command checks all BF16 partials, FP32 sums and maxima and BF16
   outputs against stock. Final outputs also match all 20,480 captured
   native words, and the two restored grids are compared directly.
4. The JSON binds hashes of all consumed leaves, counts and timings
   `[arm, gpu_ns, host_ns]`. The GPU clock uses completed command timestamps.
   The host clock includes preparation, submission and wait. Neither
   includes capture, unpacking files, the independent oracle, host
   validation, compilation or reallocation of the private state. A
   mismatch or invalid input stops the attempt before a success report.

The CPU test checks the frozen stage and independently enumerates
partition seams, head planes and private owner offsets. It cannot verify
Metal results. One layer at one decode position cannot establish a
whole-engine speedup or isolation against arbitrary sessions.
