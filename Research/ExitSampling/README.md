# Capturing the last memory observation

**Hold the uncapped control.** The Qwen child completed its internal audit and exited with status zero. The collector refused a memory observation before it accepted the response. The supervisor and its wrapper both returned 1. We have no accepted answer or active-state comparison, so the fallback position and the 192 MiB allocator experiment remain unrun.

## Question and decision rule

Can we trace the allocator through an 8,192-token request and an empty-archive fallback without changing the recycling limit or losing the original observations? The diagnostic reads the current limit, selects the same value and restores it before result emission. This is an instrumented control. It has no authority to qualify the standard engine.

Require the original [fresh and fallback checks](../ProjectFallbackAudit/README.md), all predictions and active rows, independent replay, uninterrupted device ownership, external power, unchanged swap counters and both process and MLX peaks under 12 GiB. Hold on any unverified sample. The original collector can tolerate a final miss only under its existing exit and coverage conditions. An eventual zero exit cannot replace a failed live check.

## M5 Pro observation

One exclusive AC session used an Apple M5 Pro with 48 GiB and macOS 27.2, the fixed Qwen3-14B 4-bit checkpoint and the serial research reader on the synthetic baseline. The first request specified zero reuse. This control was for memory instrumentation only. Admission had 97–99% CPU idle and 0% GPU utilization across the four pairs. The last prelaunch check observed 98% and 97% CPU idle and 0% GPU. There were no changes to either system swap counter during this attempt. Background activity outside the test was uncontrolled.

| Observation | Result |
| --- | ---: |
| Completed process observations | 12 of 13 |
| First valid sample after launch | 1.044313 s |
| Last valid sample | 11.326236 s |
| Miss recorded | 12.239728 s |
| Return from child cleanup and wait | 12.240534 s |
| Highest sampled process estimate | 10,202,399,872 bytes |
| Accepted MLX peak | Unavailable |
| Verified answers | 0 |

The increment from the recorded miss to the rounded cleanup timestamp was 806 microseconds. This interval does not locate the exact instant of process exit. The phase trace includes preparation, selection, fixture check, pre-generation, audit and restoration. The collector stopped on its sampling rule before accepting an answer. The observed maximum of 9.50 GiB is a lower bound on the peak of this estimator. It cannot establish the memory target. The elapsed values include instrumentation and exclude parts of the complete request. They provide no first-token or throughput estimate.

The next diagnostic should keep the child alive after writing its complete result until the parent has observed that result and taken a final guarded sample. Preserve the same timeout, exposure of missed observations and release checks. Require a separate registration, independent controls, explicit exit and successful fallback before considering any treatment. Keep the standard reader and MLX fallback unchanged.

## Compiler evidence

The first isolated build ran all 13 commands and failed its artifact check. The compiler had produced 70 Clang precompiled modules in arm64 Mach-O object containers. Their executable text sections all had length zero. An initial check rejected the file signature alone.

The separately registered build used an empty output directory and a narrow check of the pinned compiler layout. It required a relocatable object, empty text, a Clang AST, bounded sections, the expected symbols and no relocations or trailing payload. Both builds produced identical program bytes. The second build also reproduced all six native objects independently. Only the second build qualified for the diagnostic. Both retained a duplicate Swift runtime search path warning. The checker in [modules.py](modules.py) operates on bytes and cannot authorize loading a module. The owner must independently verify toolchain, origin, immutable files, paths, ownership and permissions.

## Replay

Run these from this directory with Python 3.10 or later.

```sh
python3 -I -B -S replay.py
python3 -I -B -S -m unittest discover -s . -p 'test_*.py'
```

[observed.json](observed.json) contains the sanitized numerical projection. Each row lists elapsed microseconds, total resident bytes, total wired bytes, mapped resident bytes, mapped wired bytes and the recorded estimate. At each observation the estimate is the larger of total wired and total resident plus the positive difference between mapped wired and mapped resident. This avoids counting resident mapped pages twice. The replay checks chronology, estimator arithmetic, guard status and the hold. It cannot reconstruct the omitted private captures, establish live authority or recover a missing response. The module tests use synthetic bytes only.
