# Can a CPU worker preserve the Metal accumulator?

The [whole-request analysis](../ProjectHeterogeneous/README.md) leaves most of the first-read wait inside device commands. A CPU worker could own disjoint output columns while the GPU works on other columns. For a path intended to be numerically equivalent, its partial sums must survive a direct comparison with the registered Metal helper. This study can disqualify an implementation. Passing it would leave real packed projections, throughput, context state, answer quality and overlap untested.

## Experiment

[trial.py](trial.py) builds a fixed, model-free input sequence. Each step provides BF16 A[16,16] and B[32,16] with contiguous K. Each side starts with positive zero, accumulates A times B transposed in consecutive blocks of 16, and emits all 512 FP32 words after **each** block. The Metal side calls the original projection helper. Its only SIMD group writes every prefix. The [SME worker](../ProjectSMEParity/sme.cpp) uses a pair of 16 × 16 ZA tiles, packing the two adjacent terms required by each outer product. No runtime fallback, changed control register, quantizer, learned weights or inference session enters this comparison.

Use the one M5 Pro device queue. Require the 48 GiB model and AC power at the start and end, with zero additional swap-outs. The host checks Metal's device name and execution width. The CPU executable verifies SME2 and BF16 feature bits, a streaming vector length of 64 bytes and zero FPCR before and during the arithmetic. Refusal stops the test. Each process has a 20 second limit. A failed process comparison cannot settle arithmetic equivalence.

The three-panel [mapping](../ProjectSMEParity/README.md) case comes first, then the nine [registered cases](../ProjectK16Cases/README.md). Mapping, layout and carry have independent exact controls. The remaining seven require identical FP32 bits between implementations, including the sign of zero. A full sweep covers 1,433 steps and 733,696 words per arm. Each completed case stores one digest per block per arm. A failing case also stores both 2,048-byte blocks at the earliest failing step. Replaying verifies the digest, first row and column and mismatch count. Equality on unretained blocks depends on the original capture. The first failing case ends the series, even when more inputs are available.

## Verification

With Python 3.11 or newer, run the offline tests from the review root.

~~~sh
python3 -I -B -S Research/ProjectMatrixParity/test_trial.py -v
~~~

The optional `--vendor` flag takes the matching generated MLX Metal source directory. It checks assembly against the recorded shader digest without running the GPU. A standalone receipt replay needs the original plan and evidence digests and a directory containing only the published `records` folder.

~~~sh
python3 -I -B -S Research/ProjectMatrixParity/trial.py replay "$DATA" --pin "$PLAN" --evidence "$EVIDENCE"
~~~

A replay of a stopped experiment returns 1 after printing the reconstructed result. A verification exception invalidates the receipt. [test_trial.py](test_trial.py) checks incomplete observations, modified bytes, ordering, signed zero, register requirements and the first failure. Preserve the standard reader and MLX fallback regardless of outcome.
