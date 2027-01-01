# Checking SiLU when a product can hide an error

The serial Metal service matched the frozen activation kernel on **142,606,336 SiLU values and 142,606,336 products** across two layers with two 2,048-row chunks each. The complete 261,101,056-byte [serial service output](../SerialAttention/README.md) stayed byte-identical. This validates the synthetic fixture. A speed claim still needs timed comparisons and real requests.

## Why check twice

The [earlier activation](../ActivationControl/README.md) kept more arithmetic in FP32. The [corrected version](../ActivationCast/README.md) rounds intermediate steps to BF16. Both versions produce a zero product for a gate encoded as `0x3e4e` and a zero up value, even though their SiLU values differ. The final product alone can miss that error.

We retained the serial Metal dispatches and all four original libraries. After drain, the [observer](peer.inc) loaded the original frozen vector kernel used in [CorrectedDown](../CorrectedDown/README.md). Each of the four nodes supplied its actual gate plane twice.

| Frozen kernel's other input | Compared with | Positions | Differences |
| --- | --- | ---: | ---: |
| BF16 positive one | Stored SiLU | 142,606,336 | 0 |
| Original up projection | Stored product | 142,606,336 | 0 |

Each dispatch used 34,816 groups, 128 threads per group and eight values per thread. The comparisons require exact bytes, including signs of zero. A nonzero subnormal in the stored SiLU causes a hold. Multiplication by one reveals the observable output of that expression. It cannot expose an internal register, and the two paths could share a flush to zero.

The sentinels, unit plane and full service audit had to remain unchanged after eight dispatches. Two separate guarded scratch planes added 142,607,360 bytes, bringing total guarded buffers to 2,746,682,624 bytes. The executable had to match the new source and the service output had to match the prior run. Completion of the eight checks follows from verified code and clean exit. The service payload has no per-dispatch event log.

## The first attempt stopped before emitting output

On an earlier registration, 38 accepted process readings peaked at 2,824,636,912 bytes. The next reading arrived at 20.096086 seconds, outside the existing 20-second sample limit. The supervisor contained the child and exited with status 1. The child exited with signal 15. No output, final guard or arithmetic decision exists for that run. The failure replay confirmed the stop. The held run remains separate in the [evidence](observed.json).

We registered a different host. It obtains stable buffer lengths and data pointers once per loop. It keeps the original weight initialization order, all dispatches, tensor checks, canaries, synchronization and two full audits. Each audit still visits 998,768,640 BF16 words. The host accounts for 14 weight matrices and four nodes. Each of the two audits previously evaluated a length and pointer per word plus 80 terminal length checks. Each matrix now needs three property expressions at initialization, and each audit needs two per plane across 80 planes. This removes 4,098,293,558 repeated property expressions in the source. Compiler optimizations and hardware caches affect real cost. These counts give no inference speed estimate. We changed neither the sample cutoff nor the maximum gap of 1.5 seconds.

## Conditions and limits

The M5 Pro had 48 GiB and AC power. Admission recorded 96–99% CPU idle and 0% GPU use. Swap counters stayed unchanged. The last valid sample arrived at 4.678368 seconds. The largest of nine process readings was 2,847,214,064 bytes. This includes the diagnostic and can miss transient allocations.

[Observed aggregates](observed.json) include admission checks, process sampling and lifecycle records. The three build commands and the separate worker, supervisor and review all completed successfully. Run the following from this directory with Python 3.10 or later.

~~~sh
python3 -I -B -S audit.py
python3 -I -B -S -m unittest discover -s .
~~~

The tests recover coverage from the grid, check prior public evidence, exercise the masked error and reject altered records. Raw tensors, binaries and private receipts are omitted. Shared normalization and rotation remain separate assumptions. The next timing test must preserve every linked tensor, pay for additional activation reads and beat the serial schedule in both orders. The standard implementation, MLX fallback and release remain unchanged.
