# Bind a pending decode interruption to one foreground request

Run from this directory with the matching [prior fixture](../DecodeSwiftCheck/README.md) and the integrated review snapshot.

```sh
python3 -I -B -S stage.py
python3 -I -B -S test_latch.py -v
python3 -I -B -S probe.py
```

The first two commands only render and check source bytes. The last command builds a disposable Swift 5 and C++17 CPU fixture in this directory, using the previous command-line probe's synthetic doubles and staged control code. Compiler discovery emitted developer-cache warnings on the test Mac. The expected SHA-256 of standard output from the probe on this ABI is `a9f4fe3f1b1aab822410ba0bbbf6b5584ddc35e8ab02e6ceb79e8bca44657342`. No app, engine target, model, device workload, queue or external input is needed.

## Integration

`stage.render()` returns the previous 44-file source dictionary unchanged. An explicit `stage.render(enabled=True)` changes only Research/ProjectSession/LiveInbox.swift in memory. No engine build or runtime setting changes. This package supplies no production setting, launcher or permission.

| Pin | SHA-256 |
| --- | --- |
| Frozen parent | `ae638c4cbc8a5bd5b0e660e792750f4191dd539aa2d8c57effd85b71cc0a29db` |
| Activated source map | `cedf57f3bb146104221102f6a8a5ebd74ce835f3bcfa76f85523b39442af0fd3` |
| Activated inbox | `60513afa3ec10033d217204495c73cee90db744a8b74505d6bdb3bee97fb0ce0` |
| Temporary CPU harness | `3a079df3bc549e25515aa57f27a8eae2213a77012262244fdec85b26eada9d39` |

The previous inbox could see one ticket at the first successful native hint and another at the final poll. Cancellation removed the first ticket while leaving its window open. The previous CPU test detected the substitution after claim. This overlay rejects the second submission before pickup.

All transitions use the existing inbox mutex. The active outer object and original queued job provide identity even for identical prompt bytes, grant, slot and ordinal. No reusable integer serial or pointer address crosses the boundary.

| State | Signal or withdrawal | Valid later submission | Terminal poll |
| --- | --- | --- | --- |
| Vacant | The first positive hint binds the queued job. An empty hint has no effect. | Existing first-in rule | Ordinary late arrival can be claimed |
| Bound | Repeated hints must match. Withdrawal drops the reference. | Deferred | Only the same queued object can run |
| Withdrawn | No further positive hint | Deferred | Empty pickup, ordinary continuation |

The terminal poll closes acceptance before returning to vacant. A failed or cancelled outer operation also retires the binding. Invalid grants are still denied. A before-hint withdrawal can be replaced normally. Opening a later authorized turn remains possible. The existing sender capability is deliberately reusable across turns until revoked. A valid send **first submitted in a later window** is a new request. This does not bind unsubmitted intent to an earlier epoch.

The added enum has an 8-byte stride on the tested Swift ABI. It holds one extra strong reference to the existing job while bound. The test observed the job become unreachable after withdrawal and dropping client references, before the terminal poll. That is a reference-lifetime check only. There is no new copy of the prompt or KV, queue entry, lock, poll, command or callback. The hint records a transition and checks the queued grant. Full instance allocation size, reference-count overhead, contention, latency and memory high water remain unmeasured.

## Results

The same two trigger ordinals, three layer cuts and 18 scenarios ran. All 108 cases passed. The previous supplemental after-claim refusal was removed. An unexpected pickup now fails the test immediately.

| Outcomes in the injected cases | Previous CPU probe | With binding |
| --- | ---: | ---: |
| Both committed | 24 | 24 |
| Only foreground committed | 18 | 18 |
| Only background committed | 36 | 48 |
| Neither committed | 30 | 18 |
| Replacement attempts deferred before claim | 0 | 12 |

In all 12 cancellation or revoke/reissue substitutions the later valid request had zero callbacks and no pickup timestamp. Its original background operation resumed with the unchanged synthetic prediction and active-row oracle. This accounts for the 12 additional background commits. Foreground completions stayed at 42. These totals describe injected cases, never a throughput or quality result.

Five source and aggregate checks passed. Forty additional inbox windows or window sequences covered five early or late normal cases, three withdrawal floods with 96 concurrent retries, six reopenings with stale actions, two lifetime or close cases and 24 cancellation, revocation or consumer-failure races against pickup. A race may report either no pickup or the original ticket only. The checks assert the invariant without assuming both orderings happened by chance. Synthetic waits force a reproducible producer interleaving in the 108-case fixture. They provide no timing evidence.

The real Swift inbox and bridge run against fake command transport, synthetic arithmetic, inert branches and a fixed reservation. The actor's lease, verified checkpoint, budget, publication and real MLX/Metal lifetimes still require a separately authorized untimed check. Require independent natural outputs and full active-state parity, cancellation before and after both publications, a fresh grant after withdrawal, and checks for every actual cut. Rebind source and binary pins and preserve failed attempts. No prior device result transfers to this changed build.
