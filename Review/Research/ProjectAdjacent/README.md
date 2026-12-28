# Adjacent query blocks on an M5 Pro

This is the isolated synthetic screen proposed in [HistoryBudget](../ProjectHistoryBudget/README.md). The 32K control is the frozen `m5attnl` resident adapter and Metal source. Both arms start with the same group-64 affine4 history, live BF16 K/V and original resident converter. No model, prompts, cache appends, installation or engine changes are involved.

The candidate pairs two consecutive 64-query blocks of one head in a group of 256 threads. Each of eight SIMD groups owns 16 queries. For each complete 32-key slab strictly before the live chunk, each thread copies 16 BF16 K and 16 BF16 V values to 16 KiB of shared storage. Two barriers protect consumption and overwrite. Both halves then read the mixed seam and live rows directly, using the original length and causal masks. Their loop ends at the larger limit. The earlier half skips loads and arithmetic beyond its limit while all threads reach the original midpoint barrier. Each output retains the ordered QK products, online maximum, sum, rescaling and PV products.

Over 39 layers this trades an estimated 21.92 TB of logical device references for 3.13 TB of scratch writes, 25.05 TB of scratch reads and 382,287,360 additional barrier visits. Physical traffic, caching, spills and occupancy remain unknown. The device limits are checked before requesting the eight-group dispatch. A compile or dispatch failure stops the probe. Unsupported inputs return nil to allow the caller's existing fallback.

## Fixed checks

* Use the M5 Pro with 48 GiB on AC under the serial hardware lock. Check both queue flags, AC at both endpoints, no new swap-outs, wall and monotonic elapsed times within 500 ms and completion within 360 seconds.
* Run the original seeded [benchmark](../../scripts/first_read/M5AttentionNextBench.swift) geometries. At 8,192 the three starts are multiples of 2,048. At 32,704 the fifteen starts are multiples of 2,044. The final chunk in each set holds one token out. The raw candidate covers every shape. The long selector must decline all short cases and a shifted history. Exercise a separate MLX fallback for each short case.
* Compare all 602,869,760 dense BF16 K/V words with MLX expansion and current-row replacement. Both methods must match every finite BF16 output word against causal MLX SDPA on one warmup and eight timed passes per shape. Thirteen invalid-input checks apply to each shape.
* A is resident and B is adjacent. Time AB BA BA AB BA AB AB BA for each shape. Each completed host interval includes conversion, attention, evaluation and stream synchronization. Input preparation, warmup and output verification are outside. MLX active-memory counters measure allocator use. A process peak and kernel timestamps require separate measurements.
* **Stop unless all checks pass and the sum of the 15 long medians falls by at least 10%.** Use twice each median for exact integer comparison. Short timings have zero decision weight. Even a pass requires a separate clean first-read trial with reversed dictionary and logbook order, original and installed controls, at least 3% lower latency on each document, exact 64 predictions and active KV, fallback parity, zero swap-outs and sampled peak below 12 GiB.

## Run under the device owner's lock

Use the private `pbench` working directory, existing Xcode Swift compiler, `sourcem5attnl`, pinned `lib/*.o`, Swift modules, Cmlx/shims/c headers and adjacent BaselineBench Release bundles from the Lookahead study. Set `ADJ` to this directory's absolute path and `OUT` to a new private result directory. The owner supplies `OS_CORE_QUEUE=1` and `OS_LOCAL_M5_QUEUE=1`. The script acquires no additional lock. Allow about 20–45 seconds after compilation, an estimate based on the earlier 14-second Lookahead run.

```sh
set -e
python3 -I -B -S "$ADJ/test_adjacent.py" --parent sourcem5attnl
python3 -I -B -S "$ADJ/adjacent.py" stage .
bash adjacentprobe/build.sh
PIN=$(python3 -I -B -S "$ADJ/adjacent.py" register . "$OUT")
printf '%s\n' "$PIN"
python3 -I -B -S "$ADJ/adjacent.py" run . "$OUT" --pin "$PIN"
```

Stage writes only the new `adjacentprobe/` directory. Build uses local temporary and module directories there. The [static source journal](journal.json) must match the generated manifest byte for byte. Its SHA-256 is `92a38c742dc3acc9f6f96e49044de9d0ee83110b7829be8d83ab8f8ca117d689`. The [generator](sources.py) pins the two original Swift files, three repository dependencies and all 22 linked objects from `lookahead-01`. Registration records those identities plus the binary, driver, shapes, methods and gate before launch. The checks assume the existing toolchain, modules, bundles and local build are trusted. Keep the printed registration and final evidence hashes separately.

## Offline verification

Keep this directory, the three files under `scripts/first_read` named in the journal and the run's `records/{plan.json,samples.jsonl,clock.json}`. The CPU tests work without a private source folder. Supplying `--parent` adds in-memory source regeneration checks.

```sh
python3 -I -B -S "$ADJ/test_adjacent.py"
python3 -I -B -S "$ADJ/adjacent.py" replay "$OUT" --pin "$PIN" --evidence "$EVIDENCE"
```

Python callers can use `runpy.run_path(str(ADJ / "adjacent.py"))["replay"](out, pin, evidence)`. The returned `evidence_sha256` binds all three files. Omit the evidence argument only for the initial digest. Read `lengths["32704"]["vs_resident"]["adjacent"]["saved_pct"]` and `advance_to_first_reads`. Timing losses remain valid negative findings. Numerical failures disqualify the trial. An incomplete or changed record cannot establish a pass.
