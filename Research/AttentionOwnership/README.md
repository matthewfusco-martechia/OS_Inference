# Where strict attention puts its values on M5 Pro

**Pass for diagnosis. Hold for timing.** A change to the precision flag also changed which GPU lane and slot own each element. The earlier code assigned values using the original layout. For each of the three strict tensors, the first discrepancy was at lane 0, slot 2. The GPU reported column 8 where the code expected column 2. This explains why the [strict attention experiment](../AttentionFragments/README.md) produced large errors even with one-hot probabilities.

## What the GPU reported

We compiled one metadata kernel for Metal 4.0 with fast math disabled, deployed for macOS 26.2, and ran it on one 48 GiB M5 Pro running macOS 27.2 on AC. Each of three 32-thread groups requested the left, right and destination cooperative tensors for one 16 × 32 × 16 product. The kernel returned capacities, valid slots and coordinates. It performed no multiplication. A fixed input and barriers confined collection to one 299,520-byte result. Two independent decoders had to agree on every plane. Every logical cell needed exactly one owner, and the direction of each axis had to agree with the stored operand before transposition.

| Product | Left slots changed / 256 | Right slots changed / 512 | Destination slots changed / 512 |
| --- | ---: | ---: | ---: |
| Q × Kᵀ, original BF16 operands | 0 | 0 | 0 |
| P × V, original relaxed FP32 × BF16 | 0 | 0 | 0 |
| P × V, strict FP32 × BF16 | 192 | 448 | 448 |

All nine planes had full coverage, with zero duplicate or out-of-range coordinates. The strict layout diverged in 1,088 of 1,280 slots. [The measured formula](replay.py) reconstructs the entire coordinate stream and checks its recorded digest. The layout is specific to this device, descriptor and compiler. A production path would need to verify support independently.

The build passed three steps and 17 guards. A separate readiness window recorded eight system swap-ins before the stable period restarted. The launch proceeded after 180.019 seconds without another change. The four final load checks recorded 96–99% CPU idle and 0% GPU use. Startup, polling and final process samples gave a peak of 67,142,208 bytes for this probe. The supervisor, wrapper, child and reap all returned zero. Neither swap counter moved during the capture. No model was loaded.

## Why the output changed

The [forward calculation](predict.py) uses the reported ownership to identify the probability and value paired in each scalar product. For the previous strict capture, the element stored at row 0, column 16 used probability row 8 and produced −0.16474151611328125 instead of 0.90625. The new mapping predicts the earlier strict capture without reducing probability precision. The original mapping with the previously observed 11-bit truncation predicts the relaxed capture. Each predicted stream agreed byte for byte with its 1,179,648-byte private observation, including both carries and the final casts.

Those products alone cannot identify a common relabeling of the reduction axis. Two distinct synthetic assignments can pair the same terms. The device coordinates distinguish them. Keep the original summation order for general input because rounding can make it observable.

The [offline inverse](inverse.py) restored 65,536 cumulative FP32 values and 32,768 active BF16 results against the independent arithmetic oracle. It models movement for a straightforward scalar conversion into and out of the original layout. The shuffle counts in [the summary](expected.json) apply only to that conversion schedule. They describe the number of scalar routing operations under the assumptions in the code.

## Reproduce the checks

From this directory with Python 3.11 or later, run

```sh
python3 -I -B -S -m unittest discover -s .
python3 -I -B -S replay.py
```

The offline checks recreate the diagnostic source, synthetic inputs and measured coordinate formula. They verify recorded digests without distributing private captures, building a binary or requesting a GPU. The original helper, standard reader and MLX fallback are untouched.

**Next decision.** Read V into its reported slots and keep the output in its native layout across both panels. First verify the physical carries and casts against the unchanged oracle. Then test the real softmax path, causal masking, active state and tail shapes. A latency claim requires matched whole requests with correct answers.
