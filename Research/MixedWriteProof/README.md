# BF16 write proof for the four selected V layers

**Disabled, source only.** [MixedTailOwnership](../MixedTailOwnership/README.md) checks sampled reads against stored V. A write of a different value can agree with every later read. This overlay checks each selected V input against its own destination. The CPU mutation test reproduces the problem with one altered bit. All 6,048 prior read samples still agree. The new check rejects the write.

## Reproduce from Intelligence

~~~sh
D=Research/MixedWriteProof
python3 -I -B -S "$D/test_writes.py" -v
python3 -I -B -S "$D/verify.py"
python3 -I -B -S "$D/stage.py" | shasum -a 256
~~~

The final command hashes the deterministic manifest, including LF. Expect `e23a325d850e170661f3b0c513520042d809bbf7ef1b4bbea801977f5cc2e652` on top of parent `b5dac743ef21c4af2d8d9cdf7bc3cf937e25730d3c8b8cb466c0f26cc8bac097`. These commands use the standard library, public source, previously scored controls and small synthetic fixtures. No compiler, device, weights, tokenizer or prompts are needed.

## What the observation checks

The additional checks run only in this derived reader with `OS_RESEARCH_VALUE=k32-vbf4` and `OS_TAIL_OBSERVE=1`. The selected layers remain 5, 15, 25 and 35, counted from zero.

* **Prefill** copies the original BF16 V argument into a compact, independently owned buffer before the ordinary slice assignment. It then compares the written tensor with that copy, bit for bit, by head. The 17 chunks per layer contain 15 groups of 2,044 rows followed by 2,043 rows and the final singleton. Before entering native decode, a second check compares the input stream digest with the final live plane in chunk then head order. This catches a later update overwriting an earlier slice. Require 68 completed slices, four matching seals, 133,955,584 words and zero differences. The existing finite-value scan remains mandatory.
* **Decode** compares the projected value buffer with the local 512-row destination immediately after the ordinary append and before attention. An independent Metal dispatch uses absolute position minus 32,704, one SIMD group per head, and four strided UInt16 comparisons per lane. Each head records a finite-word count and mismatch count. Require 128 and zero at every location, across 2,016 heads and 258,048 words. The existing cursor, state, sampled operands and singleton tests remain mandatory.

Each 65,536-byte witness section retains the first 60,480 bytes for the original read samples. The 504 decode counter pairs use 4,032 bytes and the 17 prefill pairs use 136 bytes, leaving 888 bytes of checked poison. Unobserved modes keep the original padding checks. Missing work, nonzero mismatches or unexplained changes hold the trial. Only aggregate counts leave the checks. A failed native or Swift check may produce no envelope. Keep that process failure in the primary ledger.

## Build and replay handoff

1. A separate trial builder can call `stage.sources()` in memory, then `verify.audit_sources(files)` on the exact returned map. It includes seven generated files and five pinned support files from Review. Use the isolated reader, session and a dedicated fixed command. The root app has a different prompt API. Pin the command, remaining package and Cmlx interfaces, matching modules, bundles, original 20 Release objects, compiler options and executable separately. Use the reviewed benchmark dependency versions and verify the actual files before each job. No device entry point or launch authorization is provided here.
2. Use the same binary in fresh processes for K32 off, K32 on, mixed off, mixed on. Capture `ids`, `state` from `session.mixedState`, `counts` from `session.tailCounts`, and `writes` from `session.writeCounts`. Validate the authenticated primary replay and unchanged official score first. Then call `verify.validate(name, records)` on the ordered prefix of those envelopes. K32 and mixed off require zero **write-observer** counts. K32 on still requires all original read samples. Count keys are listed by `verify.required(profile,observe)`.
3. Require the pinned input hash, all 64 K32 IDs and both active snapshots, the first 33 comparable mixed prompt planes, and exact observer parity within each profile. Retain both historical misses. Run only the parent's five previously measured questions in order, stopping immediately on incomplete work, first hold or failed recovery. Unfinished prefixes have `write_verified=False`. The supplemental veto grants no eligibility. No forced suffix can repair a bad visible answer.

## Cost and limits

The mixed observed arm adds a 4,186,112-byte maximum source copy, rounded to 4 MiB, plus one 16 KiB allowance for the compact 544-byte host markers and bookkeeping. This adds **4,210,688 bytes** above the parent budget. Including the original reserve, the nominal total is **2,473,172,992 bytes** with 201.3984375 MiB remaining under the 2,560 MiB cap. Across prefill, 255.5 MiB of source payload is copied in successive chunks. Decode adds 252 check dispatches. It needs no extra witness buffer.

The nominal ledger cannot bound real allocator retention, MLX graph effects, compiler behavior or physical peak. Require independent real allocation accounting, a process peak below 12 GiB, the original power, sampling, no-swap and queue controls, and isolated validation before interpreting a measurement. Repeated evaluation and observations preclude a timing claim. Matching stores establish agreement with the live inputs at these boundaries. The checks cannot certify the upstream projection, every internal MLX load, generalization, or deployment readiness.
