# Isolated affine4 KV comparison

This research build runs one registered synthetic prompt in a fresh process.
The 64-channel control uses the original reader and native arithmetic from
`f00d709deaa8706401529fdce26e18aec89fdb4e`. Both builds derive their single
probe command from that revision. The 32-channel build changes the cache
group width and its two BF16 coefficient planes in Swift, then uses the
separately pinned Metal and C++ changes for the same layout. Both use the
original group-64 **weights**, 4-bit K and V, and current-chunk BF16
attention. The generated files never replace an installed profile or API.

## CPU checks and private staging

Run from the project-memory root. Set `metal` to the registered companion
file and `XCODE` to an existing pinned Xcode Release build directory.
The Python commands use only the standard library and local Git objects.

```sh
host=Research/ProjectG32Host
metal=../project-profile/Research/ProjectG32Metal/stage.py
python3 -I -B -S "$host/test_stage.py" --metal "$metal"
python3 -I -B -S "$host/stage.py" 64 --out .build/g64
python3 -I -B -S "$host/stage.py" 32 --metal "$metal" --out .build/g32
bash .build/g64/build.sh "$XCODE"
bash .build/g32/build.sh "$XCODE"
```

Omitting `--out` checks both the input paths and all content digests for
the selected arm in memory and prints the expected `stage.json` SHA-256.
Each output must be a new directory under a private `.build` folder.
Check these stage digests before invoking either generated builder.

| KV group | Expected stage SHA-256 |
| --- | --- |
| 64 | `bd5bb63c3c362e87aac5ee1cea3a86215655b795e4c550b6269a169bfe820e4b` |
| 32 | `8049fe44e282cd66c3397bf4b8007dbec3a8324e3c287dd1b847bcd2ba6e9332` |

The builder checks both MLX checkout revisions, validates the staged
files and records the Release object hashes in `build-inputs.json`.
Compare the `objects` dictionaries for equality. Register each executable
digest separately. The builder links to the existing Release bundles,
which must remain available and unchanged for the study.

## Execution contract

Use the registered offline runner under exclusive device ownership.
The only accepted form is `oscilla probe FILE --kv-bits 4 --max-tokens 64`.
The runner supplies the local `OSCILLA_MODEL_DIR` and sets
`OS_CORE_QUEUE`, `OS_LOCAL_M5_QUEUE`, `HF_HUB_OFFLINE` and
`TRANSFORMERS_OFFLINE` to `1`. These flags express the runner's contract.
It must hold the device lock and keep the machine offline.

The host checks all eight model metadata files. The runner must verify
the ten registered checkpoint files, including both weight shards, before
and after every process. Keep the checkpoint immutable while mapped. Only
the exact 8,192 baseline and eight 32,704 precision-study inputs are
accepted. The five project files have a final LF. The four station files
use compact JSON without an LF. Keep raw echoes and decoded text private.

The stock JSON fields are preserved with one extra integer
`kv_group_size`. Generation includes 64 predictions even across EOS.
The elapsed clocks retain the original turn boundary, after initialization.
The memory counters report the lifetime peak charged footprint and current
resident bytes. Use the external sampler for the study's process peak.

| Prompt rows | Capacity | G64 allocated KV bytes | G32 allocated KV bytes |
| --- | --- | --- | --- |
| 8,192 | 9,728 | 448,266,240 | 498,073,600 |
| 32,704 | 33,792 | 1,557,135,360 | 1,730,150,400 |

The native append kernel retains its prior convention of including zero
in the upper endpoint for fully negative groups, as does the pinned MLX
checkout. The CPU tests check source identity, layout,
request guards and output schema. They do not establish native arithmetic
parity, response quality, runtime safety, speed or measured memory use.
