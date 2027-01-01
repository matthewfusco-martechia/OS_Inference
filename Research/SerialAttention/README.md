# Serial attention across two synthetic layers

**Both layers matched the MLX attention reference across all 48 blocks.** The [previous strict calculation](../ServiceBoundary/README.md) matched 22 of 24 in layer zero. Its two failed contexts remain recorded. This study evaluates arithmetic and cache contents for two consecutive 2,048-row chunks. It gives no estimate of response time or answer quality.

## What changed

The integrated serial host now uses the plain attention entry from the [separately checked library](../OriginalAttention/README.md). This entry was also checked against a [separate build of MLX source](../TraceAgreement/README.md). Four sampled intermediate panel updates still lack a satisfactory scalar explanation.

The service processed chunk 0 through both layers, then chunk 1 through both layers. The node order was 0, 2, 1, 3. Each chunk entered the second layer with its own first-layer hidden state. The [binding checks](bindings.inc) cover 17 stages at each of four nodes. After drain the [arithmetic checks](arithmetic.inc) verified the BF16 residual and hidden additions at 41,943,040 positions each and the product of SiLU and the up projection at 142,606,336 positions. Those checks involve 1,358,954,496 logical read bytes. They establish internal consistency. An error shared by the producers could survive, including an incorrect SiLU multiplied by zero. The fragments are excerpts from the observer and require its host types.

## Independent comparison

We saved the new service output and verified the original failure. Once the first-layer inputs matched, we compared the first layer with the saved MLX result. We then ran the same verified MLX executable in two new processes, one per layer. The first comparison had to pass before the second process could start. Each process received six operands, totaling 58,720,256 bytes. Its 148,242,432-byte output included Q, K, V, dense keys and values, context and six planes of packed state per chunk. The comparison includes earlier tokens and unused cache capacity.

The fresh first-layer MLX result reproduced the earlier MLX result byte for byte. The old Metal result still differs at both historical context blocks. The new Metal service matched both fresh outputs including 41,943,040 BF16 context values. The independent [boundary comparison](../ServiceBoundary/boundary.py) was reused with only its expected host digest updated. A separate check replayed both layers against the same serial service, verified distinct stream identities and confirmed the first-layer bridge. [Header checks](links.py) provide additional evidence about the links between nodes. They consume only the headers and cannot independently validate the tensors.

## Conditions

One 48 GiB M5 Pro on AC. Each window had four pairs of CPU readings. Swap counts stayed constant within each admitted run. Each row has its own process lifetime. Sampled highs can miss transient allocations and cannot be added to obtain a model memory estimate.

| Window | CPU idle | Highest GPU at admission | Samples | Sampled high in bytes |
| --- | --- | ---: | ---: | ---: |
| Historical MLX, layer 0 | 86–100% | 1% | 3 | 475,710,424 |
| Serial Metal, both layers | 99% | 0% | 27 | 2,704,935,312 |
| Fresh MLX, layer 0 | 98–99% | 1% | 3 | 475,694,064 |
| Fresh MLX, layer 1 | 98–99% | 0% | 3 | 475,726,808 |

The [redacted evidence](observed.json) retains the historical mismatch, lifecycle intervals in nanoseconds relative to each observer start, the process estimates and the ordered output digests. These clocks verify coverage and teardown. They include diagnostic work. No weights, private prompts, binaries, raw tensors or private receipts are included.

Run the public checks from this directory using Python 3.10 or later.

~~~sh
python3 -I -B -S audit.py
python3 -I -B -S -m unittest discover -s .
~~~

The audit checks aggregate consistency, source identities, block order, arithmetic counts, memory and terminal status. Reproducing the raw comparison requires the privately retained observations. Keep the standard engine and MLX fallback unchanged. Next compare the activation at all four nodes with the frozen reference kernel. Any following compact projection comparison must preserve the full serial output, count both logical input reads, include preparation and drain, show GPU overlap and win in both orders. Fresh model latency at 8K and 32K, natural completion and retrieval accuracy remain separate gates.
