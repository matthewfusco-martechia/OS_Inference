# Synthetic K32 coefficient and operand probe

One supervised process on an Apple M5 Pro with 48 GiB runs **off, shadow, fit** in that order. No checkpoint, prompt, tokenizer, generated text, network or persisted cache is involved. This tests an arithmetic prerequisite of [the recovery proposal](../ProjectRecoveryCriteria/README.md). Even perfect agreement grants no model-quality or speed credit.

## Offline first

From the project-cycle2 root, using Python 3.10 or later, run

~~~sh
R=Research/ProjectFitOperand
python3 -I -B -S "$R/test_fit_operand.py" -v
python3 -I -B -S "$R/stage.py"
~~~

The second command composes sources in memory without running a compiler. Its expected stage SHA-256 is 0df9b4e8acfdce5732954097950fcc3e9904f5bb43045581136da3b87a25bcb8. Only staging needs the original pinned LongContext.hpp and PromptReader.swift, and ProjectSelective/stage.py. An optional --root supplies a separate source checkout for staging, building and running. No Git lookup is needed.

## One physical probe, coordinator only

Choose a new, empty slot name under the private .build directory. XCODE must refer to the exact Xcode build tree for K32-02. The build checks its 20 Release object hashes against the [published plan](../../docs/prefill/project-cycle2/evidence/k32-02/data/plan.json), plus the pinned MLX quantized.cpp source. Runtime bundles are linked from that tree. No dependency resolution occurs.

~~~sh
R=Research/ProjectFitOperand
S="$PWD/.build/second/fit-operand-01"
python3 -I -B -S "$R/stage.py" --out "$S"
~~~

Use the existing exclusive AC supervisor for the next commands. They require its OS_CORE_QUEUE, OS_LOCAL_M5_QUEUE and OS_REQUIRE_POWER variables all set to 1. Those flags do not acquire a lock. Record the plan digest printed by build externally as PIN **before** running.

~~~sh
python3 -I -B -S "$R/study.py" build "$S" --xcode "$XCODE"
python3 -I -B -S "$R/study.py" run "$S" --xcode "$XCODE" --pin "$PIN"
~~~

The run command writes an exclusive attempt marker before invoking the single executable. It prints the external EVIDENCE digest before verification, then the replay result on success. An unsuccessful process, stderr, malformed result, mismatch or interruption spends the attempt. Keep the first failure. Never restart in the same directory. An incomplete attempt cannot replay as successful. Do not distribute the build folder.

## Portable replay

Copy only the three files in "$S/data" as DATA. Replay also needs the files here, ProjectRecoveryCriteria/fit.py, ProjectG32Metal/{probe,stage}.py and the published k32-02/data/plan.json. The optional source-composition unit test skips when the original source checkout is absent.

~~~sh
python3 -I -B -S "$R/study.py" replay "$DATA" --pin "$PIN" --evidence "$EVIDENCE"
~~~

The Python API is runpy.run_path("Research/ProjectFitOperand/study.py")["replay"](data, pin, evidence). A positive result requires a trusted external plan and evidence record. Content hashes cannot by themselves prove hardware execution.

## What is measured

* The generator verifies both stock files, applies the pinned K32/V64 transforms and checks the two resulting source digests. It imports the exact Swift quantized call and attentionInput body. Actual MLX dequantization reads two historical rows and replaces two current rows with their uncompressed BF16 input in each of eight heads. Shape and dtype are checked at the boundary.
* The fixture covers 64 groups of 32 channels. It uses the first 32 original scalar templates and 32 deterministic added groups. Two added half-integer code boundary cases, 35 and 55, are excluded in advance to isolate coefficient arithmetic. The original tests still cover rounding ties, nonfinites, saturated and constant vectors. Each device mode freshly packs the same inputs. No precomputed proposal is passed to Metal.
* The separate safe-math kernel computes FP32 reductions and BF16 coefficient words. Off bypasses it. Shadow must reproduce the fit proposals while forwarding the original coefficients. Fit must commit the proposals. CPU replay requires exactly 31 accepted groups and checks every proposal, decision, selected pair and unchanged packed word via independent little-endian digests.
* Both K32 native attention kernels use the actual 33,792-row pitch, two active rows, two interleaved partitions, unit values and one-coordinate queries across 40 heads. Each receives one extra output at buffer 13 after osc_unpack_narrow. Generic records one copy per KV channel, grouped records its shared key. Both must agree with the scalar oracle for all 12,288 tapped FP32 words across the three modes, as well as attention partials, sums and maxima. The probe checks read-only inputs including inactive pitch and 256-byte guards at both ends of each Metal buffer.
* The synthetic group 7 witness discriminates the MLX BF16 orders. Its original channel 1 should be 0.412109375 with a single output rounding or 0.40625 with an intermediate BF16 product. All 6,144 historical words must follow the same inferred rule. The script rejects a split result between modes, a missing witness, a changed shadow, a no-op candidate or a mismatched native read.

This is a narrow sensor build. It copies synthetic fields between MLX and Metal, adds observation stores and uses short history and a controlled query. It cannot establish rounding for every input, real allocation lifetimes, production dispatch, long-context parity, speed, safety of sharing fitted state or any recovery of a missed field.
