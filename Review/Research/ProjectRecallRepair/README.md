# Halve the key group width for a fresh 32K answer

**A synthetic check supports testing this mechanism. No model quality gain has been measured.** This is a separate unassisted arithmetic profile. It accepts only the three reviewed [question orders](../ProjectListOrder/README.md) and K32-02’s already scored second dictionary. The latter has a historical file label containing “held_out”. No new input, hidden slot choice, supplied prediction, reranking or schema correction enters generation.

The three orders ask for the same eight records on one document. [K32/V64](../ProjectStrictAttribution/README.md) raised their combined positional count from 12/24 on G64 to 21/24 while leaving two strict failures. The [observed gaps](../ProjectChoiceMargin/README.md) were 3.375 raw logit units for premature stopping at 48 on the original and 4.50 for the wrong field at 42 on sham. A smaller group gives the post-RoPE keys a separate affine range every 16 coordinates throughout prompt processing and free generation. V stays at 64. This reaches decisions before either error. The prior V32 swap, selected BF16 rows, query scaling, fitted coefficients, and supplied histories test other numerical choices.

## CPU checks

Run from the project root with Python 3.10 or newer. The optional source test reads the eleven pinned f00d709 files without a build. The other tests require only the checked helpers and completed synthetic evidence.

~~~sh
R=Research/ProjectRecallRepair
python3 -I -B -S "$R/test_repair.py" -v
python3 -I -B -S "$R/test_repair.py" --source ../qwen-prefill -v
python3 -I -B -S "$R/arithmetic.py"
python3 -I -B -S "$R/decision.py"
python3 -I -B -S "$R/stage.py" --source ../qwen-prefill
~~~

The dry stage has SHA-256 `6bd89c3814132cede158e316c116beeb07aa60bf9e172867b392e44124045438`. This transform consumes a pinned [instrumented parent](../ProjectOrderRobustness/stage.py), removes the query scale change and retains the 63 command receipts. The original gain and scale, cache cursor and free greedy feedback remain checked. The staged CLI accepts only the explicit OS_RECALL_KEYS selector. Nothing in the source stage registers or launches a trial.

## Distinguishing an arithmetic effect from a layout defect

Use fresh processes in the following fixed order, with **stock, shadow, split** on each question and a single build. Stock reproduces all 64 K32 predictions including forced work after the ordinary stop. Shadow duplicates each K32 scale and bias in adjacent 16-channel slots. The reader checks each duplicated pair, collapses it, and compares all 240 prompt and final logical plane hashes to stock. Each process independently rechecks its actual prompt prefix after decode. Previously recorded control roots exist on the three orders. The dictionary has historical IDs only.

Split computes eight independent ranges per 128-channel head. The ordinary MLX group-32 primitive reads two copies of the same 16 coordinates. The cache retains just the first two code words per group. For a historical read the primitive sees those two words repeated temporarily. Attention still uses the uncompressed current prompt chunk. During native append each half of a SIMD group sees the same 16 coordinates, and only even lanes below 16 write code bytes. The metadata index advances every four unpack lanes. Both attention implementations retain their reduction order.

The host checks 5,120 first historical BF16 operands and 10,240 native FP32 operands against decoded live fields. It samples head zero at row zero across 40 layers, plus the first newly appended row for native reads. Shadow must match the stock layer-zero samples. Split must change all three sample digests while preserving prefill V planes at layer zero. These sparse checks cannot certify every operand.

| Jobs | Existing control | Split must do |
|---|---|---|
| 00–02 | Original, 7/8, stop 48 | Keep IDs 0–47, first change at 48, restore Elm |
| 03–05 | Exchange, 8/8, stop 55 | Preserve the full answer through stop |
| 06–08 | Sham, 6/8, stop 48 | Keep IDs 0–41, first change at 42, restore Birch and Elm |
| 09–11 | Second dictionary, 8/8, stop 55 | Preserve the full answer through stop |

Require exact original grading, every literal position and every previously present six-digit code, with the original stop ID at 55. No post-stop credit. Stop on the first quality miss, failed receipt or implementation error. Report the three orders separately from the final safety check. A lost dictionary field vetoes the whole candidate. Any broader review would first need all previously scored tasks including baseline, A, B and chat. This panel has no service, speed, confirmation or release authority.

## Limits and cost

On the 160 established synthetic groups the split lowered squared reconstruction error by 33.8% on the native FP32 path. It worsened 23 groups and 458 of 1,280 synthetic query dots. A two-coordinate query reverses the order of two competing keys on all three reconstruction paths. This falsifies universal numerical improvement. The fixed synthetic query tree makes no statement about hardware instruction ordering or answer quality.

With 33,792 pitched rows the K codes stay at 660 MiB. Metadata adds 165 MiB, bringing stored KV to 1,732.5 MiB. Pricing 2,560 reserve rows separately gives 1,863.75 MiB combined, within the 2,560 MiB KV policy. The fresh experiment allocates no shared ticket. Individual temporary history tensors can reach 31.94 MiB of expanded code words, 127.75 MiB of widened BF16 keys and 63.88 MiB of compact BF16 keys. The witness occupies 64 KiB. Each temporary compacted coefficient plane occupies 2.0625 MiB. Actual allocator lifetimes, high water and throughput are unknown. Keep all process and MLX checks below 12 GiB and require no swap-outs.

The independent decision.py review(rows) API takes only rows already authenticated and normalized by a supervisor. Its tests show the schema. The narrow decimal parser cross-checks the original scorer and withholds credit for uninterpretable output. The primary supervisor retains adverse outcomes and authorization evidence. The follow-up [trial supervisor](../ProjectRecallTrial/README.md) owns registration and replay.
