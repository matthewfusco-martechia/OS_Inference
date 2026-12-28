# Can the next chunk attend while the preceding FFN runs?

This is a single dependency test, before any change to a reader. The [previous layer-major schedule](../../docs/prefill/stream/README.md) nearly tied the control and combining the projection launches slowed it down. The [full-K](../ProjectDeviceMatrix/evidence/mtx-02/README.md) and [register lookup](../ProjectPalette/evidence/pal-01/README.md) matrix alternatives each lost all 192 measured pairs. This screen retains the existing packed NAX projections and attention. It changes the stream eligible to run the later attention.

## What can run concurrently

Visit two consecutive chunks at a time, in layer order within the pair. Both chunks have their hidden rows from the preceding layer. At a layer, append the even chunk's keys and values, run its attention and output projection, and hold its residual and normalized FFN input. Append the odd chunk's keys and values at exactly the next offset. The earlier attention must no longer read mutable cache storage. Earlier FFN and later attention now have disjoint outputs and no data dependency. Later attention reads the earlier packed rows and uses its own current BF16 keys and values. Join before consuming the two results and before further writes. Keep layer 39 and the final token on the original path.

The probe starts **after** these prerequisites. It uses full-sized synthetic BF16 FFN inputs, real affine4 gate, up and down weights at layers 0, 19 and 38, and the pinned synthetic history fixture. It covers the two later chunks of the four-chunk 8K read and the eight later chunks of the 16-chunk 32K read. The even FFN always has full width. The odd attention includes the single shorter last chunk per length. The 8K reader uses MLX history dequantization, live-row replacement and causal attention. The 32K reader uses the installed resident kernel. Both run the same conversions and complete the same two outputs in both arms.

Both arms submit the FFN with asyncEval, then build, evaluate and synchronize attention. The candidate scopes attention to a different MLX GPU stream. The primary stream is drained before stopping the timer. The host interval includes stream acquisition, construction, submission and completion. The probe verifies the requested default stream inside the scope and its restoration. Distinct streams do not guarantee simultaneous GPU execution. There is no command-level overlap measurement in this test. The paired wall time decides whether contention permits a useful gain.

## Budget before running

The [CPU calculation](budget.py) uses the original AC command intervals with the 8K and 32K dictionary controls. It selects even chunks' FFN and odd chunks' conversion plus attention. All other work stays charged. A pair cannot finish earlier than either original branch under the fixed-duration assumption. At an assumed shared arithmetic rate it must also cover both branches' useful matrix work. Each pair is priced at the maximum of those three times. Scale the resulting fractional change by selected command coverage, excluding time shared with unrelated commands. The report also includes the full-union sensitivity.

| Planning quantity | 8,192 | 32,704 |
| --- | ---: | ---: |
| Pair opportunities across 39 layers | 78 | 312 |
| Selected command union / exclusive, seconds | 3.619 / 3.584 | 19.841 / 19.386 |
| Selected conversion time included, seconds | 0.043 | 0.146 |
| Useful arithmetic, trillion operations | 102.17 | 567.94 |
| Required paired time reduction for 3% whole wait | 7.238% | 6.959% |
| Implied aggregate rate, serial → required TOP/s | 28.05 → 30.24 | 28.62 → 30.77 |
| Exclusive wait saved at perfect overlap | 8.59% | 16.86% |
| At 30 TOP/s | 2.70% | 1.98% |
| At 32.22 TOP/s | 5.37% | 4.81% |
| At 32.22 TOP/s plus 500 µs per pair | 4.92% | 4.47% |

Rates count one multiply and one addition per valid element in all three FFN products and both causal attention products. Conversion, packing, padding, softmax and activation consume time. They add no useful arithmetic to this metric. The 32.22 figure comes from the [repeated-input arithmetic test](../../docs/prefill/project-cycle/evidence/square-01/verified.json). The two [later packed controls](../ProjectPalette/evidence/pal-01/README.md) measured about 30.2 TOP/s across FFN operations alone. No hardware peak, DRAM rate or independent attention accelerator is assumed. The 500 µs cost is a sensitivity case. Neither the historical 30% nor 60% goal can be reached by this change alone in the fixed remainder model.

The prior clean sampled peaks were 9.529 and 10.942 GiB. Reserve half the apparent headroom to 12 GiB for measurement uncertainty, allocator behavior and unmodeled work. Then reserve four BF16 hidden-width arrays plus Q/K/V for the layer reorder, 108.00 / 107.79 MiB. The remaining allowance for the entire measured MLX increment is 1156.92 / 433.96 MiB. The maximum transient dense K/V pair occupies 32.00 / 127.75 MiB and counts inside the increment. This is a conservative planning filter. The scope excludes total process residency, cache append and any effect from multiple outstanding pairs.

## Run and replay

From a checkout, with the standard library, run

```sh
D="$PWD/Research/ProjectDualStream"
python3 -I -B -S "$D/test_probe.py"
python3 -I -B -S "$D/budget.py" | cmp - "$D/budget.json"
```

The optional `--parent` argument to the tests checks both installed sets of Swift sources in memory. For a real run, only the exclusive M5 queue owner may build and run. Change to pbench, keep D absolute, select a fresh OUT and export both `OS_CORE_QUEUE=1` and `OS_LOCAL_M5_QUEUE=1` under the lock. Run on AC power. Expect stage hash `01e797f3de4c955e03043090e678dcbd680b099e54ce09c8626b3da21bb997bf`.

```sh
python3 -I -B -S "$D/probe.py" stage .
bash dualstreamprobe/build.sh
PIN=$(python3 -I -B -S "$D/probe.py" register . "$OUT")
echo "$PIN"
OSCILLA_MODEL_DIR=../qwen/profile python3 -I -B -S "$D/probe.py" run . "$OUT" --pin "$PIN"
python3 -I -B -S "$D/probe.py" replay "$OUT" --pin "$PIN"
```

Replay accepts `--evidence SHA256` to bind the three saved files. It requires the [original driver and dependencies](../ProjectDeviceMatrix/README.md), `mtx-02/records/samples.jsonl`, `scripts/first_read/M5AttentionNextBench.swift` and the seven public evidence files listed in [budget.py](budget.py). Source generation uses the pinned history fixture and the original checkpoint reader. Registration and replay reuse the frozen host controls with a new build directory, layout and analysis.

Check every dense K/V element before timing. Compare every timed output including warmups as BF16 words against the finite MLX reference. Reject a changed checkpoint, seeded FFN input, FFN reference output or inconsistent attention reference between layers. Each case uses one warm pair then eight balanced pairs in AB BA BA AB BA AB AB BA order. Retain all four results until both arms have completed. Aggregate one median per case. Require the 3% exclusive proxy in both lengths, wins in at least two thirds of cases and two of three layer sums per length, lower combined medians in **both** timing orders, and no growth above the allowance. Reject any swap-out delta or failed clock check.

A passing screen would justify only a two-chunk layer-order test with identical controls, active KV and output IDs, verified fallback, measured memory and fresh documents in both orders. Otherwise stop this schedule and keep the original reader.
