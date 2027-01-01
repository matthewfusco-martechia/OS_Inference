# Additional checks for sealed weight receipts

Keep dispatch disabled. This module adds vetoes to [PeerFrames](../PeerFrames/README.md) for the registered two-reader 8K synthetic comparison. It has no launcher or authority to grant access. The existing scoring, state, clock, sample coverage, memory ceilings, history, donor and closure checks remain required.

## Evidence and decision

[The frozen shard lengths](../SeparateReaders/Guest.swift.in) are 5,354,381,380 and 2,953,517,136 bytes. [FrozenWeightRoots](../SharedWeightRoots/Roots.swift.in) rounds each to a 16 KiB boundary and holds both. The [inspected allocator](../SharedWeightRoots/README.md) charges each successful wrap at full length. The [worker](../PrefixWorker/PrefixWorker.swift) extends the parent reader's lifetime through the result acknowledgment. Require at least **8,307,916,800 active MLX bytes** before and after peer setup (P and W), in both echoed readings and at the final result (A). G precedes setup. A lower value contradicts the assumed accounting and requires investigation of the linked allocator, reader lifetime and capture. This floor measures consistency only. It cannot establish physical residency, absence of duplicate wraps or native isolation.

The public synthetic PeerFrames example has a 7 GiB final active reading. Tests adjust only an in-memory copy and add synthetic supervisor flags. With synchronized wire and result copies, the original replay still returns comparisons at one byte below the floor at each of P, W and A. The extra checks reject all three. These are synthetic counterexamples. No hardware measurements or speed claims follow.

## Assembly

Ten new tests passed alongside 24 existing tests. Run these suites from the repository root.

```sh
python3 -I -B -S Research/SharedWeightRoots/test_roots.py
python3 -I -B -S Research/PeerReview/test_review.py
python3 -I -B -S Research/PeerFrames/test_frames.py
python3 -I -B -S Research/PeerVeto/test_veto.py
```

1. Authenticate the checkout, verifier, wrapper, toolchain, linked dependencies, native peer, binary, tokenizer and registration independently. Load `veto.py` with `runpy.run_path` and require `verify_sources()` before any timed work. It reproduces the pinned Swift pair in memory. Treat every exception as a veto and retain failures.
2. Keep the original exchange and independent live gates. For each strictly decoded message require `frame(ack, msg, slot)`. After sampling and before durable preservation and release, also require `pending(record)`. Supply the completed frame prefix, current `partial_hex`, `pending_frame` with wire_hex, sample_index, received_ns and sample_begin_ns, phase ready/before/after/result, accepted false, and raw at A. Provide a physical entry and supply percentage per sample. Each entry requires the exact true flags listed in `REQUIRED` and unchanged swaps. Persist the evidence and recheck the live gates before acknowledging. The pending check alone does not validate a complete exchange.
3. Require `terminal(record, build_pin, binary_pin, tok, donor_digest)` at exit with accepted false and again on the checked accepted receipt. Supply None for slot 0 and the verified first donor digest thereafter. Require independent process closure and history verification. The worker schema is exact. The enclosing supervisor record may contain additional evidence and needs its own authenticated schema.
4. Replay `summary(terminals, build_pin, binary_pin, tok)` with four independently authenticated (bytes, SHA-256, supervisor status) tuples in fresh, automatic, automatic, fresh order. This reruns source composition and successful terminal checks and delegates to the original summary. Preserve stopped positions and absent suffixes. Any failure precludes comparisons. Keep donor setup and audit separate. Slot 7's four-ID retry trace is a separate check outside the pairs.

## Remaining blocker

A separate supervisor must establish wrapper ownership and permissions, exclusive admission, real lease authorization and revocation before access and release, raw load, power, swap and memory signals, and independent process-group closure including stderr, EOF, exit and postflight. It must verify common clock domains, actual release bytes, observer overhead, elapsed deadlines, cancellation and bounded retirement. Receipt flags and matching token IDs cannot prove these events. The synthetic scopes do not establish cross-user protection. This comparison cannot establish sustained background progress, p95 latency, no-donor performance or fresh-read gains. Keep prior failed controls and all original restrictions.
