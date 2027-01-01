# Cooperative 64-column down projection

**The M5 Pro matched the reference at the three checked accumulation steps and on every final output.** Timing remains open. The experiment is disabled. The standard reader and MLX fallback are unchanged.

The [previous mixed experiment](../ConfirmedCost/README.md) took 74% longer in both orders. Waiting for down contributed the largest additional delay. The new kernel computes a 64 × 64 tile with one 32-lane SIMD group. It shares packed weights and affine parameters between lanes. The question here was whether it could preserve the registered arithmetic order while doing so.

## One synthetic correctness run

An M5 Pro with 48 GiB on AC ran a single 2,048 × 17,408 input against 5,120 output channels. One build compiled the ordinary shader, a diagnostic version and a verifier. A separate exclusive run loaded these and the unchanged [frozen reference](../ReferenceControl/README.md). Fast math was disabled. Two reference dispatches and the two candidate dispatches were untimed.

| Check | Observed |
| --- | ---: |
| FP32 comparisons after 16 and 32 products | 20,971,520 exact |
| FP32 comparisons after 17,408 products | 10,485,760 exact |
| Ordinary final BF16 positions | 10,485,760 exact |
| Instrumented final BF16 positions | 10,485,760 exact |
| Signed rounding ties in each full plane | 65,536 exact |
| Guarded Metal buffer bytes | 677,650,688 |
| Peak process estimate across six samples | 770,589,752 bytes |

The host compared words directly, including sign bits. It checked poisoned outputs, guards, CPU casts, unchanged inputs and the registered cancellation tiles. The offline reviewer reconstructed all seven input digests independently. It verified the terminal stream, child and supervisor exits, process reaping, sample spacing, and the absence of swap changes. The peak describes this isolated synthetic check. Sampling can miss transient allocations.

The instrumented shader captured three of 1,088 updates per output. **1,085 other updates remain unobserved.** The ordinary kernel exposes only its final BF16 words. Adding trace stores can affect register allocation. No conclusion follows about spills, model quality, other row counts, attention or first-token latency.

## Hypothesis for the next comparison

| Logical reads per 64 × 64 × 64 tile | Staged control | Cooperative |
| --- | ---: | ---: |
| 32-bit packed code words | 512 | 512 |
| Scale and bias pairs | 128 | 64 |
| BF16 input words | 4,096 | 4,096 |

The [traffic calculation](traffic.py) counts addresses in the proposed algorithm. Each lane carries 128 FP32 partial sums. Actual memory traffic and compiler spills still need measurement. Controller preparation and synchronization can outweigh a faster dispatch.

The next decision is a paired comparison against the staged implementation with the [corrected activation](../CorrectedDown/README.md) fixed. Check the reference, charge setup and drain, and require an elapsed gain in both orders. A single word mismatch retires this arithmetic path. No tail, request or production eligibility follows from this study.

## Offline review

Run from this directory.

```sh
python3 -I -B -S -m unittest discover -s .
python3 -I -B -S audit.py
```

[observed.json](observed.json) contains a sanitized projection of the evidence. The checks regenerate the three source artifacts, validate the lane mapping and traffic counts, independently regenerate operand digests, check sampling and exit consistency and reject altered records. The private 5,120-byte capture held two 2,048-byte cancellation tiles followed by sixteen SHA-256 strings. The source tests use a deliberately synthetic second tile for a positive parser test and confirm the real reviewer rejects it. The public report cannot reconstruct the original full planes, authenticate the private launch independently or substitute for a new device test.
