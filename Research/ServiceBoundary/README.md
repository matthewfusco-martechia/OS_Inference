# Metal service control and the first MLX divergence

Can the serial service export a complete, independently readable reference for a cache and attention check without changing GPU arithmetic or weakening the launch and exit checks? **The control passed, then the first MLX comparison failed.** Both attention outputs differed while every input and cache block matched. Stop before layer 1 or timing. Two previous control attempts remain excluded. No model, user prompt or response-time measurement is involved.

## Scope and decision rule

One M5 Pro with 48 GiB on AC. [Staged projections](../StagedProjections/README.md) feed a synthetic [two-layer service](../RelayService/README.md) with two 2,048-row chunks. The four nodes run in the serial order 0, 2, 1, 3. All are required. A reader retains one 261,101,056-byte reference with nine fields per node. Signal completion, require EOF, exit and reap within the existing one-second bound, verify unchanged files and all guard readings, then require clean child, supervisor, wrapper and independent review. Failure excludes the entire attempt even when all bytes arrived.

| Attempt | First failed check | CPU idle | GPU at admission | Process high, bytes | Samples | Decision |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 104 | No EOF before deadline | 96–100% | 0% | 2,705,017,232 | 24 | Hold |
| 113 | 12 additional system swap-ins in final validation | 98–99% | 0% | 2,705,000,824 | 28 | Hold |
| 117 | None | 98–100% | 0% | 2,705,017,208 | 28 | Control only |

These highs are the largest sampled process readings. In particular, 104 lacks a verified tail. Only the available observations through its last exchange support the zero counter change reported in [observed.json](observed.json). The owner stopped that child and confirmed containment. An independent check returning zero means it reproduced the recorded decision, including a refusal.

The second host drains the autorelease pool before signaling done and closes the socket explicitly after acknowledgement. In 113 the child exited and was reaped cleanly. The subsequent counter change ruled out the attempt. The counters are system-wide and do not identify a responsible process.

117 used the same executable and libraries as 113. Its observer kept one immutable reference, then checked every byte using 1 MiB positional reads and a second, independently opened descriptor with a reusable buffer. EOF, exit and reap evidence arrived 393,792, 2,043,584 and 728,563,292 ns after acknowledgement. System paging counters did not change.

On a separate 2,295,255-byte fixture, the extra Python allocations observed by tracemalloc peaked at 2,295,321 bytes for a full reread, 1,049,977 for positional reads and 1,051,998 for the separate descriptor. The fixture concerns temporary observer allocations only. It cannot establish a reduction in model memory, a cause for the paging event, or a speedup.

## Independent MLX comparison

The [earlier attention fixture](../StockAttention/README.md) exactly matched with specially constructed probabilities. This test instead takes the service's own Q, K and V after projection, normalization and rotation where applicable. The MLX observer received six blocks totaling 58,720,256 bytes and returned 24 blocks totaling 148,242,432 bytes. It independently packed the cache and expanded prior history. It did not independently generate the projections or validate hidden states.

The observer build completed all 13 commands. Its repeated object files matched and the linker ignored a duplicate Swift runtime search path. Before registration, draft checks caught two interchanged build references and a comparator file permission mismatch. Both were resolved before execution. A byte-identical private comparator was verified against the original. The M5 ran layer 0 once with 86–100% CPU idle and 0–1% GPU utilization at admission. Three process readings reached 475,710,424 bytes. No swap counters moved. Worker, reap, supervisor, wrapper and independent checks all exited cleanly. A successful audit can establish a numerical failure.

**22 of 24 blocks matched exactly.** Both chunks matched on Q, K, V, dense K and V, plus six packed planes for keys and values. This includes current and historical data and unused capacity. The two BF16 context arrays failed. A second streaming pass independently reproduced both counts, first positions, peak absolute differences and sign counts.

| Chunk | Different BF16 words | Total | First local row, head, channel | Largest absolute difference |
| --- | ---: | ---: | --- | ---: |
| 0 | 1,335,476 | 10,485,760 | 1, 0, 20 | 0.0078125 |
| 1 | 1,326,079 | 10,485,760 | 0, 0, 2 | 0.0009765625 |

In total, 12.69% of context words differed. Of the 2,661,555 differences, 2,289,467 were one adjacent BF16 step with the same sign. Another 1,438 had different sign bits. The difference rate says nothing about the fraction of user answers that would change.

### A falsifiable arithmetic hypothesis

For the first four causal rows, reconstruct the QK score, scale by 1/√128 in base 2, and compute exponentials relative to the maximum. Compare three ways of multiplying the probabilities into values while retaining the same FP32 denominator. The test uses FP32 accumulation and casts the final quotient to BF16. [The counts](counts.json) cover all 40 heads × 128 channels in each row. They are exploratory observations from the failing fixture.

| Numerator input | Matches to Metal out of 20,480 | Matches to MLX out of 20,480 |
| --- | ---: | ---: |
| Full FP32 | 20,480 | 19,271 |
| Clear 13 low fraction bits of FP32 | 19,271 | 20,480 |
| Nearest binary16 | 19,770 | 19,207 |

The first row sees one key and cannot distinguish the alternatives. The next three rows contain 304, 422 and 483 differences. All 1,209 follow the full versus truncated prediction. Of these, 960 distinguish truncation from nearest binary16 as well. This does not identify the actual backend selected, prove how MLX computes every later row, or authorize a correction.

**Decision.** Hold this arithmetic path for timing. Preserve the strict implementation and MLX fallback. A separate, reversible numerator-only probe should first distinguish the alternatives at the first changed coordinate, then test both complete chunks with the same operands, traced and plain output. A remaining difference stops advancement. Any later service still needs independent layer checks, hidden outputs, the original signed projection and cache checks, both run orders and all costs. No latency, energy, model quality, migration or release credit.

## Reproduction

Run with Python 3.10 or later on a POSIX system. The public checks replay aggregate decisions and exercise synthetic corruption and file lifecycle cases. They cannot reproduce the private hardware run.

~~~sh
python3 -I -B -S audit.py
python3 -I -B -S results.py
python3 -I -B -S -m unittest discover -s .
~~~

[boundary.py](boundary.py) is the exact independent byte comparator used on the device outputs. [differences.py](differences.py) implements the bounded recount. [comparison.json](comparison.json) retains hashes and the first changed byte per failed block. The comparator stops at the first difference. A separate complete block comparison provided the list and had to agree on the first location. No raw captures, binaries, or model data are included.
