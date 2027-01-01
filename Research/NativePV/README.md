# Reading strict probability and value tiles on M5 Pro

**Pass for this synthetic fragment.** The same observer that rejected both earlier implementations returned exactly the 1,179,648 expected bytes after changing operand loads, carry ownership and stores. This experiment receives no latency, application, model quality or memory savings credit.

## Why the strict calculation failed

The original helper narrows some supplied probabilities. Switching to a full-precision descriptor changes how a SIMD group divides the input and destination tiles. The previous source kept the old element indices. The [nine observed coordinate planes](../AttentionOwnership/README.md) explain both earlier byte streams. The proposed correction keeps each logical key in order, loads two 16-key probability panels directly, reads value columns with the strict right-hand coordinates, and carries the destination in its native order between the two operations. A failed group coordinate check withholds the relevant stores. The host poisons output memory before execution, so a missing store cannot be treated as success.

## Frozen decision

Use the [unchanged host, input and two independent scorers](../AttentionFragments/README.md). Require all saved 32-bit QK and PV values, BF16 outputs and untouched words to match exactly, with verified process exits and health records. Retain either previous rejection even if this correction passes. The four heads are 0, 4, 5 and 39, with 64 query rows, 32 keys and 128 channels. The supplied dyadic probabilities test strict multiplication. These probabilities do not come from the QK result.

| Mismatched words | Relaxed | Strict flag alone | Corrected slots |
|---|---:|---:|---:|
| QK out of 65,536 | 0 | 0 | 0 |
| PV out of 65,536 | 63,429 | 64,500 | 0 |
| BF16 out of 32,768 | 3,402 | 32,204 | 0 |
| Untouched out of 294,912 | 0 | 0 | 0 |

[Aggregate evidence](observed.json) includes the build and binary identities, admission readings, process samples and barrier order. The isolated observer reached a sampled process peak of 69,812,824 bytes. Its four load checks recorded 97–100% CPU idle and at most 0% GPU utilization. The build and observer each had zero swap-counter change from their respective admission baselines. Four system swap-ins between those activities restarted the quiet interval. A continuous clean interval exceeded 180 seconds before the observer registration. Process samples have no bearing on the memory cost of the full reader.

## Reproduce the arithmetic

Run these commands from this directory with Python 3.11 or later.

~~~sh
python3 -I -B -S verify.py
python3 -I -B -S -m unittest discover -s .
~~~

[align.py](align.py) regenerates the exact host and shader, reconstructs the pinned layout from its formula and scores the dyadic PV example with integers. [route.py](route.py) independently checks addresses, alternate row scaling, a proposed two-shuffle transfer, tail examples and a key permutation that can change a floating-point result. These offline checks cannot establish timing. The physical observer uses direct loads. Its host digest, compiled library and stream were checked separately against the private receipts. Published replay reconstructs the expected bytes and checks their digest and recorded totals. It cannot recreate the physical run.

## Next decision

Hold the reader, projection schedule and MLX fallback unchanged. Online attention must first move the actual softmax probabilities to the measured slots. Its per-row scaling and reciprocal use destination slot bit 3. Keeping the previous bit 2 selects the wrong row for 256 of 512 slots. Check both complete contexts and the internal calculations on a nonuniform case with a causal boundary. Require actual historical and live inputs before any integrated claim. A passing diagnostic alone cannot qualify a service timing or a fresh 8K or 32K read.
