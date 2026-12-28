# Native G64 versus native K32/V64 at 32,704 tokens

This timing screen compares two fresh M5 Pro readers on eight **previously seen** K32-02 prompts. The question is how changing only KV precision affects service time when both readers use the same optimized prompt route. A comparison against stock K32 measures a different effect. Run only after the separate [K32 active-byte study](../ProjectFastK32/README.md) passes its checks.

## What changes

Both stages start from the verified in-memory FastK32 sources. They preserve the same 4× YaRN, affine4 weights with group size 64, packed projections, fused gate/up/SwiGLU, resident history attention, BF16 live rows and single-token final prompt path. Both use the explicit six-plane MLX writer. Only key coefficient width, its decoder, the corresponding metadata and the receipt differ.

| Property | native-g64 | native-k32 |
| --- | ---: | ---: |
| Group sizes K / V | 64 / 64 | 32 / 64 |
| BF16 coefficient pairs per key row per head | 2 | 4 |
| Packed words per key coefficient pair | 8 | 4 |
| Bytes per token over all heads and layers | 46,080 | 48,640 |
| Allocation at 33,792 physical rows | 1,557,135,360 | 1,643,642,880 |

The G64 build takes all decoder sources from the stock 64-channel stage. K32 keeps the original asymmetric decoder. Each executable accepts only its compiled profile and the eight registered file hashes. The historical `held_out_*` labels belong to the **seen** 18-process K32-02 screen. No new confirmation inputs are used. Only one fresh turn is possible. No history is saved. Neither build links the active-cache snapshot helpers or accepts a reference arm.

Each process must emit one `M5_WIDTHS ` stderr line with sorted compact JSON, `arm=native`, its profile, `audit=false` and `active_kv=null`. The original JSON stdout schema keeps the original scalar group size for G64 and the key/value object for K32. The 16 chunks use fifteen widths of 2,044 and one of 2,043. The final prompt ID makes 17 appends per layer. The receipt requires 680 appends, 3,120 projections, 195 tails, 585 history calls, 39 history tails, 624 fusions, zero reused tokens and a final consumed cursor of 32,767. These are graph and cache checks. They do not measure GPU time or establish physical byte equality.

## Reproduce the source

Use the existing private pbench with `sourcem5attnl`, local Git blobs from `f00d709deaa8706401529fdce26e18aec89fdb4e`, and the matching Release Xcode directory. As in FastK32, the build verifies mlx-swift `7ede4fd6` and mlx-swift-lm `f7184693`. The runner verifies the entire original 20-object map. The stager reads only the registered sources, never the parent executables or the checkpoint. Run from the checkout root. Omitting `--out` keeps generation in memory.

```bash
R=Research/ProjectNativeWidths
G64=553e79b2b975579cdbbec596a5957292910d0733ffbff9a7fca17c4d6c954024
K32=9c55e2dd7129c628973b0236fa9281e5bcbb969107b5ca23b4cd989fdcd688c5
python3 -I -B -S "$R/test_stage.py" --pbench "$PBENCH"
test "$(python3 -I -B -S "$R/stage.py" g64 --pbench "$PBENCH")" = "$G64"
test "$(python3 -I -B -S "$R/stage.py" k32 --pbench "$PBENCH")" = "$K32"
```

The coordinator alone stages and builds into two fresh private directories under the exclusive queue. Use absolute paths.

```bash
set -eu
G="$PWD/.build/project/native-g64-01"
K="$PWD/.build/project/native-k32-01"
test "$(python3 -I -B -S "$R/stage.py" g64 --pbench "$PBENCH" --out "$G")" = "$G64"
test "$(python3 -I -B -S "$R/stage.py" k32 --pbench "$PBENCH" --out "$K")" = "$K32"
bash "$G/build.sh" "$XCODE"
bash "$K/build.sh" "$XCODE"
```

Expected `build-inputs.json` digests with the original Release objects are `a321b3f9edbeb28905671b4f7b2258f807cc1ef8641e6de90e9089f8b0c3eca7` and `aecf6a2e0568de3e1db34e797b1da4e2a75cdc2cc14ebb7101d46352f2089235` respectively. Record the two binary hashes before running. No app or deployed route is changed.

## Register and run through the independent checker

Point QUALITY at the coordinated checkout with ProjectNativeWidthCheck, OLD at the original K32-02 records, PY at the registered Python with the pinned tokenizer library, T at its tokenizer JSON and D at a fresh private result directory. The launcher supplies `OS_NATIVE_WIDTH=g64` or `k32` and calls the corresponding `oscilla probe FILE --kv-bits 4 --max-tokens 64` under the existing exclusive lock. The owner supplies the registered model directory, both queue flags and AC power. Never set `OS_FAST_K32`, `OS_FAST_K32_AUDIT`, `OS_NATIVE_WIDTH_AUDIT` or the unified routing flags.

```bash
F="$QUALITY/Research/ProjectNativeWidthCheck/width.py"
OLDPIN=da3677a94585ccdd188c5159dc19643c110428b5cbf3a977a5e3f9b270449d10
OLDSHA=ed4ac870c7ed7b1753d124b7f8c05eb6dbac3fe9561593b44a933926e150421b
"$PY" -I -B "$F" init "$D" --screen "$OLD" "$OLDPIN" "$OLDSHA" \
  --tokenizer "$T" --g64 "$G/oscilla" --k32 "$K/oscilla"
# Save the printed PIN externally. Set I to the next index from 0 to 15.
"$PY" -I -B "$F" run "$D" --screen "$OLD" "$OLDPIN" "$OLDSHA" \
  --pin "$PIN" --g64 "$G/oscilla" --k32 "$K/oscilla" --index "$I"
# Replay after all attempts. Add --partial for a stopped study.
"$PY" -I -B "$F" replay "$D" --screen "$OLD" "$OLDPIN" "$OLDSHA" \
  --pin "$PIN" --tokenizer "$T"
```

Use the checker's schedule once. Four pairs put G64 first and four put K32 first. It reverses the historical within-pair order. Keep every prior error visible. Require all 64 predicted IDs, including post-stop IDs, to match **each profile's own** K32-02 record. Comparing the two streams to one another would reject the intended precision change. Compare time to first prediction and forced completion separately, including both order strata. Retain only the checker's sealed receipts. A timing screen on these cases cannot prove cache identity, generalization, release readiness or natural-stop latency.
