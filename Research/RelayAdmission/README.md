# RelayWitness admission

The first supervisor exited 1 while collecting the first locked load sample. Both CPU idle readings fell below the 65% minimum. GPU use was 0% within the 15% limit. Neither swap counter changed. The exception preceded creation of both the exclusive launch record and child error stream. Preserve the refusal. No arithmetic slot was claimed. No device result, memory peak or timing exists for this submission.

Use a single observer for any new submission. Before starting, verify that the previous supervisor exited, no child remains and no launch record or child stream exists. A passive resource check cannot authorize the device. Retain the exclusive supervisor, four locked samples, unchanged swap counters, power and memory requirements. Persist the outer exit separately from kernel output. Any claimed launch is spent, including one with missing output. Do not proceed to the separate order-sensitive witness on a refusal or failed comparison.

Run `python3 -I -B -S test_admission.py` to check the published summary and the synthetic success and failure cases. The summary does not contain private traces or independently prove the operator's observations. A synthetic pass cannot establish arithmetic equivalence.

## Second supervisor

A separate passive observation found CPU idle 85% and 83% with GPU use at 14%. After the lock was acquired, both CPU idle values were 87% and the GPU reading reached 97%. The locked check refused the request with exit 1, unchanged swap counters and no launch or error stream. The queue subsequently tested idle. Keep this second refusal distinct from the first. No kernel or automatic follow-up ran. Require a sustained quiet period before another submission.

## First physical arithmetic result

After both earlier refusals the M5 Pro completed the three-pass [RelayWitness](../RelayWitness/README.md) check. The [aggregate](witness.json) records 8,192 coefficients, 62,976 intermediate FP32 words, 15,744 final FP32 words and 23,616 final BF16 words checked exactly. The child and supervisor exited zero. Three observations gave a sampled process peak of 71,959,104 bytes. This is the small standalone fixture. It cannot estimate model memory, throughput or numerical equivalence for other reduction orders.

The following order-sensitive request stopped during admission when the swap-in counter increased by eight pages. No order-sensitive child launched on that submission. Preserve this refusal separately from the successful initial arithmetic screen.
