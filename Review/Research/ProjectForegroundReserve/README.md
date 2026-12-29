# What does the maximum private ticket need beyond KV?

**Reject an allowance below 1,147,150,376 bytes for additional foreground MLX use on each of the eight measured loaded routes.** Equality permits further review only. The earlier controller checks for a [positive foreground amount](../ProjectAdmissionMetrics/AdmissionMetrics.cpp) and [transfers the same ID and byte count](../ProjectLiveAdmission/LiveAdmission.cpp#L61). These conditions alone cannot catch an insufficient allowance at its creation. The proposed check is an offline veto. It issues no permit, fallback, allocation credit or scratch upper bound.

## Reproduce

From the review root use Python 3.11+ and its standard library on macOS or Linux.

~~~sh
D=Research/ProjectForegroundReserve
python3 -I -B -S "$D/reserve.py" | cmp - "$D/report.json"
python3 -I -B -S "$D/test_reserve.py" -v
~~~

[reserve.py](reserve.py) authenticates the [8K](../../docs/prefill/project-cycle2/evidence/rc-8192-01/index.json) and [32K](../../docs/prefill/project-cycle2/evidence/rc-32704-01/index.json) publication indices and complete inventories. It reuses [RestorePeak](../ProjectRestorePeak/check.py), [RestoreOverlap](../ProjectRestoreOverlap/review.py) and the original phase and ledger checks. The existing tokenized quality reviews remain prerequisites. The program reads no checkpoint, tokenizer or private archive. It reuses no external checkout. The fixed [report](report.json) contains byte counts and digests, without prompt or prediction arrays. The importable `review()` returns a fresh copy.

## Reading the counters

In each length's direct control 04 and all loaded jobs 06–09, [phase 5](../ProjectRestoreCap/stage.py#L59) precedes service and phase 6 follows completion. The 2,048-ID isolated ticket is forced to 256 predictions. Its active cache has 2,303 logical rows (106,122,240 bytes). Its physical pitch is 2,560 rows (117,964,800 bytes, 112.5 MiB), including the unused capacity. In all ten windows the MLX active endpoints differ by precisely this full pitch.

* MLX peak is cumulative. In these ten windows the exit high exceeded the entry high. Assuming one uninterrupted counter epoch, the new high occurred between those reads. Each exit high minus entry **active** was 1,265,115,176 bytes. Subtract the entire private allocation once to obtain the observed residual. The standalone jobs ran without the cap and supply consistency checks only.
* If the high stays flat, the possible rise above entry active lies between `max(0, exit_active − entry_active)` and `prior_high − entry_active`. The checker withholds the threshold on a plateau, a decreasing counter, a changed endpoint delta or an incomplete panel. It never fills a missing interval from another command.
* This is a screen for the **net MLX excursion in a specific window**. Outstanding work, replacement, aliases and sequential counter reads can affect it. It does not isolate one allocation or prove that all KV pages coexisted with a temporary. No process or physical RAM total can be computed by adding this residual to a peak, cache, mapping or RSS. The requested 192 MiB allocator cache limit was exceeded at chat exit by 25,690,144 bytes at 8K and 9,405,664–9,438,432 bytes at 32K. Cache retention and active memory have distinct counters.

| G64 command | A reserve and nested KV, MiB, 8K / 32K | B including a new reserve, MiB, 8K / 32K |
|---|---:|---:|
| 06 or 07 unchanged | 495 / 1,575 | 720 / 1,800 |
| 08 stock edited | 585 / 2,205 | 900 / 3,060 |
| 09 fitted edited | 495 / 1,575 | 810 / 2,430 |

A's private flight stays charged during chat. Chat spends the reserved 112.5 MiB. B subsequently retains both A and the previous ticket and needs its own new reserve. The 2,560 MiB KV gate denied 32K B in job 08. A B admission cannot reuse the A transfer check. The prior uncapped 32K stop 57,100,736 bytes over 12 GiB and three incorrect 32K agent controls remain failures. Ticket quality is unscored.

## Host interface and negative controls

For a serial CPU replay, construct `Gate(size, index, lease)` with a trusted immutable synthetic `Lease`. Call `reserve(snapshot)` for slot 0, then `pickup(snapshot)` for slot 2, or `cancel()`. See [trial](test_reserve.py) for a complete example. A malformed, stale, unapproved or reused attempt raises `ValueError` and closes the attempt. Each clean result is `unresolved`. No operation starts a reader.

Each snapshot binds the current lease, owner, time, new request ID, exact registered case and prepared prompt digest, and native KV record. The expected profile digest includes the sealed plan and route, platform, executable, boundary and both admissions. The five mutually distinct reservation IDs must retain their amounts across the transfer. Prefix persists, parent becomes flight, reserved KV becomes ticket KV, background route becomes paused, and foreground becomes the child route. The first three reconcile one KV charge. The last two represent separate synthetic allowances. The two-stage check rejects moving even one byte of foreground allowance at equality into the background while keeping the sum unchanged. Changing an ID, increasing an allowance at transfer, replaying an old ledger or substituting a held chat also fails.

These owner grants and allowance records are **synthetic**. A real serialized issuer would need to authenticate identity, unique physical backing, current authority and cancellation, prevent replay across gate instances, and retain charges through actual drain. It must independently bound scratch, model and other usage, and enforce device and process limits. The capped v9 host does not supply that contract. Do not transfer these thresholds to the combined reader, a different prompt or build, K32, a fresh CLI or a fallback route. Each requires its own evidence and authorization.
