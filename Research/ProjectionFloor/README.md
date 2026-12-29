# How fast would a separate projection engine need to be?

**Keep the existing readers.** Even granting free attention, the charged cases need 58.307 and 43.242 useful projection TOP/s. The fastest published synthetic projection mix gives 32.222 TOP/s. It omits the real affine loader. The calculation uses observed rates. The actual hardware limit is unknown. No independently available second engine has demonstrated the correct arithmetic at the required rates.

Could a new engine taking **all seven projections**, alongside the existing causal attention path, cut first-token latency by 60%? Earlier [cross-chunk scheduling](../../Research/ArchitectureBudget/README.md) mixes selected post-attention roles at current durations. [Independent strips](../../Review/Research/ProjectSpeedFrontier/README.md) divide ownership within a product. Here the complete projection moves. A faster projection changes attention release times and leaves less opportunity to hide attention. We recompute those dependencies for every rate, including window startup and flush.

### Reproduce

Run these checks from the repository root with Python 3.11 or later.

~~~sh
python3 -I -B -S Research/ProjectionFloor/test_floor.py -v
python3 -I -B -S Research/ProjectionFloor/floor.py | shasum -a 256
~~~

Expected report SHA-256 is f7ce41de6dc534c58fa71a2afa408daad5759dd5e2c37227ff059db40a264834. The code pins 11 public inputs in Review. No runtime, model or launch dependency. The tests compare the two-owner optimum with all 720 projection orders in each of 64 small examples. They separately enumerate all partitions of seven chunks and check the adverse timing, overlap, unit and coverage cases.

### Measured work and transfer

| Quantity | 8,192 | 32,704 |
|---|---:|---:|
| AC-02 original → current first ID, s | 10.3205 → 8.2546 | 54.2555 → 45.0913 |
| 40% of original, s | 4.1282 | 21.7022 |
| Q + K + V, trillion useful ops | 16.748 + 3.350 + 3.350 | 66.869 + 13.374 + 13.374 |
| Attention output projection O, trillion ops | 16.748 | 66.869 |
| Gate, up and down, trillion ops **each** | 56.944 | 227.353 |
| All seven / causal QK + PV, trillion ops | 211.029 / 26.797 | 842.544 / 427.123 |
| Transferred projection / attention / remainder, s | 6.675 / 1.071 / 0.509 | 27.112 / 15.762 / 2.218 |
| Single shared service, full serial mix, required TOP/s | 65.711 | 65.163 |
| Projections alone, unchanged serial attention, required TOP/s | 82.816 | 226.339 |

* [AC-02](../../Review/docs/prefill/project-cycle2/evidence/ac-02/verified.json) supplies seconds from prepared IDs to the first prediction on the M5 Pro, already loaded with zero reuse. Use all four observations per arm per length, including incorrect replies. The 1,024 matching IDs and four separate cache audits do not make the answers correct. Current controls still score 15/16 and 4/16 distinct fields. No completion, K32 or startup credit.
* [The source](../../Review/scripts/first_read/m5_extended.py#L75) gives the seven shapes. The [long forward](../../Review/scripts/first_read/M5Unified.swift#L103) shows dependencies. Price 39 bulk layers × (n−1) rows, two operations per valid multiply-add. Include only the causal triangle, diagonal once. Layer 39's cache work, singleton, logit selection and everything outside selected bulk intervals stay charged. The 32K gate/up command also pays for activation. The 8K standalone activation remains in the remainder.
* Sweep integer **GPU nanoseconds** at columns 7 and 8 of the two public tail command tables using the [stage keys](../../Review/scripts/first_read/project_gpu.swift#L10). Check the command order, row counts, stage sums and interval union against the respective summaries. Credit projections only where every overlapping command is a projection. Use only unshared attention intervals for each layer and chunk. Thus all overlaps with auxiliaries and between attention and a projection stay fixed. This differs from joint-union accounting by 567 µs in the short profile. Divide by each profiled full first-ID wait and scale once to current AC-02. The instrumented dictionary differed from its own clean pair by +3.00% / −4.28%. Transferring its shares to AC-02 is a sensitivity assumption. Commands include stalls. No dispatch or independent physical overlap was measured.

### A nonuniform window matters

Keep the original live boundaries 2048/2047 or 2044/2043. Join a window after every layer. On one serial owner enqueue full QKV for each chunk, then O, gate/up and down in order as contexts return. The independent attention owner does query/key normalization, RoPE, the one append, dense conversion and causal attention in order. Never append to a layer until its preceding attention has finished. Retain the original BF16 live K/V and G64 history at their absolute offsets. No split K, reassociation, prior prompt reuse or second writer. Nonmatrix waits are charged once in the fixed remainder and their lost overlap is unknown.

For chunk j, let q and p be QKV and all post-attention projection service at a common rate. Attention duration a is the transferred exclusive time at that exact layer and chunk. The earliest attention finish is t[j] = max(t[j−1], cumulative q through j) + a[j]. Every legal schedule needs all preceding QKV by that release. The completion floor is the greater of total projection work time and every t[j] plus all p from j onward. QKV first then FIFO post work attains it under unlimited temporary storage, independent owners and free handoff. Serial and ideal times give endpoints. Half overlap credits half the difference, with no empirical probability attached.

| Window widths, in original chunks | Ideal required TOP/s | Half overlap | Ideal plus transfer stress | Stressed margin at 64.443 TOP/s |
|---|---:|---:|---:|---:|
| 8K [4] | 58.308 | 68.434 | 59.864 | +251 ms |
| 32K [4,4,4,4] | 79.762 | 144.376 | 86.658 | −1,498 ms |
| 32K [8,8] | 62.947 | 128.192 | 66.186 | −197 ms |
| 32K [2,8,6] | 59.183 | 138.142 | 61.563 | +190 ms |
| 32K [16] | 43.242 | 121.285 | 44.093 | +2,313 ms |

Rate thresholds round **up** to 0.001 TOP/s. The hypothetical 64.443 doubles the weighted rate from the fastest [synthetic GPU medians](../../Review/Research/ProjectArithmeticRates/report.json) for K=5120 and K=17408. No existing route has attained it. A prefix dynamic program tries every contiguous partition at that rate with one partition for all layers. At 32K even the best width-six cap misses by 325 ms before transfer. A cap of seven allows [2,7,7]. The cap-eight optimum places long histories in a shorter final window. It changes the sign of the stress decision at the same nominal memory limit. These are hindsight fits to one profile. Under stress [2,8,6] still needs 98.087% of the available ideal overlap. The 8K [4] needs 76.612%. The small margins cannot justify a reader implementation.

The QKV payload and context return total 7.851 / 31.345 decimal GB. Stress charges one exposed read and write at an assumed 200 GB/s plus 50 µs per handoff, 94 / 376 ms total. No timing is charged twice. The nominal additional BF16 hidden, QKV and context arrays for [4] / [2,8,6] occupy 204 / 475 MiB with distinct buffers and one baseline slot. Allocator, transfers, hidden lifetimes, scratch, driver and chat reserve need independent bounds. Duplicating the bulk weights alone adds 7,245,987,840 bytes including G64 metadata. Direct shared access to original immutable weights is essential. The 9.527 / 10.950 GiB AC samples prove no capacity margin.

### First experiment worth running

Require an independently usable projection resource first. [SME parity](../../Review/docs/prefill/project-cycle2/evidence/parity-01/verified.json) already failed on 448/512 words in the first cancellation panel. Do not rerun that route. A new candidate must reproduce the original BF16 coefficient decode and every signed FP32 K16 carry on that witness before any rate test. The smallest useful throughput question is whether it can finish a full 2048/2044-row seven-role mix in about **22.60 / 21.93 ms**, including unpack, required casts, activation treatment and completion, while attention runs independently. Those are uniform-rate screens for the stressed [4] / [2,8,6] model. Use measured per-role service if rates differ. Failure even without competing attention stops that model. A pass needs charged simultaneous windows, ragged tails and both orders before any reader study.

Require all original intermediate words, active prompt and final cache planes, 64 predictions, scores including failures, cancellation and pressure guards, no swap and process peak strictly below 12 GiB. Keep the existing verified route before any mutation, defer unsafe capacity and discard a touched transaction on failure. No admission or performance claim follows.
