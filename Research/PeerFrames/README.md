# Replay of the sealed weight observations

**Decision.** This offline adapter grants no dispatch or service qualification. Eight tests use public prediction controls and synthetic records. No live worker, model or physical guard was exercised. Run `python3 -I -B -S Research/PeerFrames/test_frames.py` from the repository root. The corresponding source is in [SharedWeightRoots](../SharedWeightRoots/README.md).

The verifier pins the existing PeerReview implementation and the exact two generated Swift inputs. It preserves the previous scoring, active-state comparison, access, donor and service checks. The caller must independently authenticate the build receipt and binary, native overlay, complete source inventory, dependency versions, tokenizer, guard log, controller and supervisor. A source hash copied into a terminal does not authenticate its producer. Changed generated files require separate review and registration.

## Collector contract

Use the unchanged absolute monotonic worker time base for the new clocks. Preserve PeerReview terminal fields including origin, origin-relative ready_ns, elapsed seconds, wall_ns, physical samples and power observations. Add binary with the independently checked executable digest, swift_sources matching the SOURCES dictionary and frames as a list in arrival order. No fallback to the earlier two-line protocol.

| Wire line | ACK | Placement |
|---|---|---|
| Original ready | G | First physical sample, before worker setup |
| weights_phase before | P | After donor verification, before peer setup |
| weights_phase after | W | After peer initialization, before B arrival |
| Original result including weight_setup | A | After worker completion, last sample before exit |

Each frame stores exactly these fields.

* wire_hex contains the unmodified UTF-8 JSON line including a single terminating LF, in lowercase hexadecimal. Maximum 32,768 bytes before hex encoding. Reject trailing bytes, duplicate keys, duplicate frames, missing frames and early EOF.
* received_ns is absolute time at full-line receipt. sample_begin_ns is the start of a fresh physical sweep after receipt. sample_index points to its zero-based entry in the ordinary samples list. Preserve intervening periodic samples too. The verifier allows 500 ns for rounding the original microsecond sample timestamps only.
* ack records the actual single ASCII byte sent as a string. ack_begin_ns and ack_end_ns immediately bracket its write and flush. Record these in the collector. Never reconstruct them from the worker. The worker may resume before the host records write completion.

Validate the matching phase, slot, memory schema and ceilings before release. Preserve the frame and sample before acknowledging. Require all original guards throughout, including external power, supply reserve, no compressed or swapped process bytes, unchanged system swap counters, memory, load, cancellation, startup and exit coverage, deadline, independent child exit, containment and the exclusive queue. On refusal withhold the byte and retain all partial evidence under the registered shutdown procedure. Never complete a missing frame from the result. Require both observed memory objects to match the final copies, nondecreasing lifetime highs and strictly sub-12 GiB counters. The offline replay cannot stop unsafe work retroactively.

## Interfaces and costs

* `review_result(record, binary_pin, tok, donor_digest)` checks a worker result after exit, before acceptance. Supply None for the first donor and the independently verified slot 0 digest for every later position. Slot 7 is a separate cancellation and retry trace. This function does not establish closure, cancellation retirement, history or build provenance.
* `summary(terminals, build_pin, binary_pin, tok)` accepts exactly four ordered triples of terminal bytes, independent digest and outer exit, following PeerReview. Use None for unavailable data and pins. Only fresh, automatic, automatic, fresh can compare. A failed series keeps its prior rows and failure records without a comparison. Contradictions in accepted rows raise. An intentional setup-only stop cannot be counted as a completed service trial.

The P and W receipt-to-write intervals sum to peer_observer_ns. They measure host observation time including checks and scheduling. The report separates write time, marker-to-receipt and write-to-resume intervals. The latter starts at write initiation and can overlap the write itself. At G and A the outer markers are process origin and observed exit. These intervals cannot isolate the exact cost of in-worker counter reads. Preserve the original peer setup, initial setup, donor creation and audit, service and whole-process times. Do not subtract observation time from process cost or add overlapping clocks. Memory deltas are W minus P and ordered comparison deltas are automatic minus fresh. Counters overlap and must not be summed.

## Review limits

Synthetic faults exposed three gaps before any model launch. The base comparison accepts matching counters smaller than the retained weight spans, extra nested worker keys, and some records with conflicting closure markers. Pin an independent closure audit before accepting each record. Reject unrecognized fields and require consistent accounting at both weight barriers and final observation. In this build the two live weight spans total 8,307,916,800 bytes. The allocator counter and physical process memory have different meanings.

Keep independent records of permission checks through execution, failure and stop, observed retirement before retry, both private ticket scopes and the four preserved pending messages. Both existing synthetic projects share one account. A valid comparison alone establishes neither account isolation nor revocation responsiveness. The four positions also cannot establish background progress or p95 chat performance.
