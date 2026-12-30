# Can two live chunks cross layer boundaries?

**Reject scheduling alone for 60% at the existing arithmetic proxies.** Keep the standard reader and MLX fallback. This offline model gives no physical timing, memory, correctness or launch approval.

The [prior projection model](../ProjectionFloor/README.md) waits for both chunks at each layer. Instead, issue both QKV projections, then alternate chunks. After each attention, the projection owner runs O, gate, up and down, then immediately runs the same chunk's next QKV when another bulk layer remains. The independent attention owner serves (layer, chunk) in lexical order. Its second chunk can run during the first chunk's post work and next QKV. Drain each pair before opening the next. This is a specific FIFO schedule, without a claim of optimality.

Retain original residual and norm edges, absolute RoPE offsets, BF16 live rows, chronological G64 history and one append per layer and chunk. A later layer can start on the earlier chunk because that chunk cannot attend to future rows. Require independent layer offsets and disjoint live scratch before attempting this. A global mutable cache offset or one reused context plane could corrupt a pending reader. Keep layer 39 and the final singleton in original causal order outside this schedule.

## Conditional first ID in seconds

Use all four original AC-02 observations per length on M5 Pro AC, Qwen3-14B 4-bit, prepared fresh IDs and zero reuse. Decisions use exact rational nanoseconds. The last column charges an additional exposed read and write at 200 GB/s and 50 µs per direction per layer-chunk, as in ProjectionFloor.

| Inputs | Original | 30% gate | 60% gate | Projection rate | Pair barrier | Relay | Relay plus transfers |
|---|---:|---:|---:|---|---:|---:|---:|
| 8192 | 10.32047352075 | 7.224331464525 | 4.1281894083 | hot | 7.1920 | 7.0634 | 7.1575 |
| 32704 | 54.255506469 | 37.9788545283 | 21.7022025876 | hot | 35.1385 | 29.0702 | 29.4460 |
| 8192 | same | same | same | twice hot | 4.0074 | 3.7910 | 3.8851 |
| 32704 | same | same | same | twice hot | 25.5099 | 20.9942 | 21.3700 |

Charge valid rows at fastest published synthetic medians separately for K5120 and down K17408. Scale each exclusive attention interval and all untouched time by current AC mean divided by the instrumented wait. Keep untouched time fixed once. Assume perfect independent owners and free extra synchronization before the transfer sensitivity. Actual projection service includes unpack, tails and any fused activation. Synthetic rates omit these costs. Even without transfers, the larger of total projection and attention service plus untouched time takes 7.0582 / 28.3662 s at hot rates. Doubling those projection rates is hypothetical. Neither resource independence nor the arithmetic rates under contention have been demonstrated.

The first decision is an exact paired 2048-row two-layer mixed service check with the original ordered signed FP32 K16 witnesses and all casts, only if independent service becomes available. Just 66.85 ms of additional exposed cost across the entire short request loses the stressed hot 30% case. Charge contention, scratch, transfers and drain in both orders before extending to 2044 rows and ragged tails. A pass still needs matched whole requests, all 64 predictions, prompt and final active planes, every original task score including errors, separate natural completion checks, cancellation, existing load and reserve checks, no swap and peak strictly below 12 GiB. Preserve held-out inputs. Defer unsafe capacity, fall back before mutation and discard touched state on failure.

Run from this directory with Python 3.10+. The helper authenticates the published aggregates and command tables. Tests independently check dependency and owner order, the barrier recurrence, incomplete pairs and both gates.

~~~sh
python3 -I -B -S test_relay.py -v
python3 -I -B -S relay.py | shasum -a 256
~~~

Expected SHA-256 is 9ab409e3ca74d45e2b7eafb0449865de5d6f279712204b82b244d3164a2b297a.
