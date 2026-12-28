# Group-32 affine cache diagnostic

The question is whether smaller affine groups change retrieval on the
frozen synthetic prompts. Changing the groups changes quantization and
can change predictions. This study has no integration or release path.

## Pure transformation

[stage.py](stage.py) exports `transform(files) -> dict[str, bytes]`, `PINS`
and `OUTPUTS`. Pass repo-relative names and raw file bytes. The function
requires the three pristine stock files listed below, returns a new mapping
and preserves all other entries. It performs no I/O. The prompt host must
separately allocate and populate group-32 cache planes. Never pass a saved
group-64 cache or a project-session variant to this build.

```python
import runpy
g32 = runpy.run_path("Research/ProjectG32Metal/stage.py")
candidate = g32["transform"](files)
```

The input base is `f00d709deaa8706401529fdce26e18aec89fdb4e`.
The SHA-256 of `stage.py` is
`8c249f43a33f157e0138fcfec505309873f591947d86e5f0355267a3d9f5fe64`.

| File under Sources/OscillaEngine | Required SHA-256 | Generated SHA-256 |
| --- | --- | --- |
| Engine.cpp | `380b5b2895d877c521c6c335ef6245de695629e5dcce06ab991a3d6680af118f` | `452ee73daf90fc8475948f22f2df1c7ae5d0f72b4012d56deb1c5097dd214dfc` |
| Metal/MetalBackend.mm | `f01760d05814618182d94db10cbb72b725dd13a86e97310e5eaca67f54838c6e` | `bb2380a910066b0cefb7d230edeb2362d251399753f1a70bdfdc7ac091bf9930` |
| Metal/LongContext.hpp | `7a001f5cb98c58af5a7bfb7d172794cf451b231507006e8a9cfe1a4ce196937c` | `2af1add6f8fc55897fd7e5bf2fdebbedcc480d514a6bb925e44320095f4fad16` |

Each K or V head-row stores sixteen little-endian UInt32 words in channel
order plus four BF16 scales and four BF16 biases. Each even lane writes
its lower nibble and the next lane's upper nibble. A SIMD group covers
32 channels. The four-channel unpack helper selects a new scale and bias
every eight lanes. Both first-pass attention functions, the partition
selection, YaRN, second pass, model weight groups and BF16 route remain
unchanged. With 40 layers, eight KV heads and 33,792 allocated rows, the
six-plane total grows from 1,485 MiB to 1,650 MiB. This is storage, not a
measured process peak.

## Isolated correctness probe

Choose a fresh private `DEST` and a `BASE` containing the three pristine
stock files. Point `G` here and `MLX` to the pinned mlx-swift checkout.
The test and staging commands need only Python. The queue owner supplies
`OS_CORE_QUEUE=1` and `OS_LOCAL_M5_QUEUE=1` to build and launch on the M5
Pro. Keep all generated artifacts outside the stock sources.

```sh
set -e
python3 -I -B -S "$G/test_g32.py" --root "$BASE" --mlx "$MLX"
python3 -I -B -S "$G/probe.py" stage "$DEST" --root "$BASE"
bash "$DEST/build.sh"
"$DEST/check" > "$DEST/result.json"
python3 -I -B -S "$G/probe.py" verify "$DEST/result.json" --root "$BASE"
```

The expected manifest SHA-256 is
`3c29db5f6d92484c5c8e9de8747b62a73f5e26aa60d4a8c8673e7629a45f388b`.
The generated C++ host compiles the transformed header with Metal 3.1
relaxed math and one inspection function for the exact unpack helper.
Python independently generates 32 template groups covering mixed signs,
all positive, all negative, positive and negative constants, zero and
nonrepresentable BF16 scales. Codes use the FP32 scale. The unpack oracle
uses the stored BF16 fields.

Require zero differences over 43 sparse positions through row 33,791,
44,032 code bytes, 11,008 scale and bias bytes, 88,064 unpacked FP32
words, all inactive cache bytes, input buffers and 8,704 surrounding
guard bytes. The probe forces both generic and five-query-head kernels
on 33 contiguous rows over 32 partitions. A zero query gives independent
unit-weight expectations. A second query exercises nonzero scores. Both
grids must agree on every finite BF16 partial and FP32 sum and maximum.
This intentionally invokes GQA5 below the engine's routing threshold.
It tests the kernels directly. It cannot certify full prompt processing,
runtime selection, end-to-end cache ownership, answer quality or latency.

## Release arithmetic cross-check

The reference for this build is mlx-swift
`7ede4fd6d05f63305c1c0ebf4f8c1909a637c574`,
`Source/Cmlx/mlx-generated/quantized.cpp` SHA-256
`18f40e4b6d2d16e36e7a422a663451c68afed4417ce22436f120ad079ba59595`.
Its `affine_quantize` starts the maximum at zero on line 2764. This matches
the native upper endpoint for entirely negative groups. Separate scalar
evaluation in [probe.py](probe.py) found no packed-word, scale or bias
differences on these templates. This is a source-level comparison only.
The check does not execute MLX quantization or claim bit equivalence for
arbitrary values, rounding boundaries or different math modes.
