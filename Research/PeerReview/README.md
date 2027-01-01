# Shared checkpoint result review

**Decision.** Withhold comparisons from workers without role-specific access receipts. The original peer result included a successful native peer flag but no lease evidence per read. Its agent B read also preceded Orchard authorization. The instrumented SharedCheckpoint worker checks the registry and verifies the role's lease before each read. This reviewer accepts only complete four-position comparisons with those receipts.

Run `python3 -I -B -S Research/PeerReview/test_review.py` from the repository root. The nine offline tests use public historical controls with synthetic absolute clocks, counters, lease records, digit decoding and process envelopes. They provide no device results.

## Inputs and boundaries

Use the independent supervisor to verify registration, exact source and native provenance, build and checkpoint identities, tokenizer, external supply, load, no swap, cancellation, containment and complete process observations. Keep the original pins and all failures. This adapter does not authenticate the supervisor or dispatch work.

* `review(slot, raw, tok, samples, origin, elapsed_ns)` takes the original wire JSON object, registered tokenizer, physical samples with seconds relative to spawn, monotonic origin and duration in integer nanoseconds. Preserve the absolute worker clocks. An uninstrumented legacy row may be inspected and returns access_verified false. Require access_verified true before accepting a slot. Malformed or contradictory rows raise. Keep the raw evidence before reviewing it.
* `summary(terminals, build_pin, tok)` takes four ordered triples of terminal bytes, independent SHA-256 and outer status. Use None for missing data and pins. It checks the prior terminal chain, closure, sample coverage and external power readings, then recomputes the results using each raw field. A stopped series keeps its failure and missing positions and has no comparisons. Reject malformed evidence, changed order, changed donor or missing authorization. The terminal schema follows the original process envelope including elapsed in seconds and wall_ns. No previous isolated or review verdict supplies the role decision.

Only the public 8K agent B and short chat solo controls 6 and 7 supply prediction IDs and active-state anchors. Scoring independently checks natural inclusive stop, whole answers and foreign fields, including hidden text. Each role's scope and binding are recomputed using the frozen account, role owner, checkpoint and execution profile with the original AppleArchive length framing. Agent B access must occur during setup, baseline after setup before donor generation, and Willow after native admission before its first token. The logged read_ns marks entry to the read, not completion. These records depend on the pinned implementation. Predictions and hashes cannot independently demonstrate native workspace separation or physical erasure.

## Interpretation

Compare automatic minus fresh for positions 1 versus 0 and 2 versus 3. Both paths retain the donor. Report its generation and initial export audit separately, plus independent peer setup, selection, agent and chat service clocks, completion through the final audit and process duration. The selection period lies inside service. Never add overlapping durations. Each sampled peak is the original process estimate. Task and MLX highs are separate pre-serialization observations. Do not deduct a presumed alias from any measurement. Keep startup coverage, the strict 12 GiB ceiling and final observation through exit.

Slot 7 checks a four-ID cancellation trace and exact retry separately. It cannot certify retirement before retry from wire data alone. Slots 4–6 and the previous wrong answers remain outside this series. There is no matched no-chat regression test, cold no-donor result, percentile estimate or release grant here.
