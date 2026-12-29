# Necessary memory charges for a warm reader

Use this diagnostic to **rule out** a tighter total allowance before considering another physical trial. It never issues a reservation or authorizes dispatch. The only accounting outcomes are `insufficient` and `unresolved`.

## Run from the review root

~~~sh
R=Research/ProjectMemoryObservations
python3 -I -B -S "$R/test_review.py"
python3 -I -B -S "$R/review.py" "$SEALED" --pin "$PLAN_SHA256" --stamp "$REGISTRY_SHA256"
python3 -I -B -S "$R/review.py" "$SEALED" --pin "$PLAN_SHA256" --stamp "$REGISTRY_SHA256" \
    --ceiling-bytes 9663676416
~~~

The optional ceiling is an inclusive **total** byte allowance from 1 through 12,884,901,887 (strictly below 12 GiB). Supplying current free bytes would charge the loaded model twice. The Python entry point is `review(folder, pin, stamp, ceiling_bytes=LIMIT)`.

Pass the sealed six-file directory produced by [ProjectAdmissionProbe](../ProjectAdmissionProbe/README.md), with the plan and registry hashes retained independently by the coordinator. Public tests use its synthetic fixtures in memory, without a sibling native checkout, model, tokenizer, compiler or device. Never substitute those fixtures for physical evidence.

The reader requires canonical bytes and reproduces the registered command identities, [admission receipt checks](../ProjectAdmissionProbe/check.py) and sender summary including natural controls, active cache states, ACK and process samples. The two common plan digests bind device, checkpoint, scoring and control fields of the sealed 8K and 32K warm screens. Only the binary, additional manifest, schedule, arms, profile, purpose, source and study name come from the observation registration. The external pin binds the binary and raw shard lengths. A clean, complete replay is required. The earlier incorrect 32K A answer remains a failure. This companion checks frozen scores and cannot replace the original tokenizer replay or attest a device.

## Which request needs the largest reservation?

The [adapter](../ProjectAdmissionMetrics/AdmissionMetrics.cpp) charges the resident model allowance by counting the two page-rounded shard mappings once. Their combined span is a **policy charge**. It does not establish how many model pages are physically resident. For the stock 46,080-byte KV row, the reader makes the following reservations on the intended nested routes.

| Admission | 8,192 KV MiB | 32,704 KV MiB | Simultaneous work |
|---|---:|---:|---|
| Direct private chat | 22.5 | 22.5 | Private 512-row allocation |
| A | 495 | 1,575 | New mapping, larger of chunk and tail, future chat reserve |
| Chat during A | 405 | 1,485 | Paused A and the actual private allocation |
| B | 630 | 1,710 | Retained mapping, A and chat, new B tail, future chat reserve |

The paused caller contributes its outstanding extra KV once. Chat replaces the future 112.5 MiB KV reserve with 22.5 MiB, releasing 90 MiB of planned capacity. B later retains chat and adds both its 112.5 MiB tail and a new 112.5 MiB reserve. A check only during chat would miss the 225 MiB increase at B. The two loaded processes are separate and their charges never sum.

For each admission, the mapping charge plus required KV is a lower bound on the [envelope](../ProjectMemoryEnvelope/MemoryEnvelope.cpp) accounting total. The remaining margin is an **upper limit on the combined unknown charges**. It gives no entitlement to allocate. The adapter requires positive fixed and route bytes, plus separate paused or protected foreground scratch where applicable. Even one byte per mandatory positive class has to fit. That test can reject an allowance but cannot provide a realistic bound.

The tests use the earlier fictitious shard lengths, totaling 8,300,019,712 bytes after page rounding. With a hypothetical 9 GiB ceiling, 32K B falls short by 429,408,256 bytes before unresolved costs. At 8K B the margin is 703,053,824 bytes, yet the test's inherited warm process estimate exceeds 9 GiB. The example demonstrates why passing the arithmetic alone cannot establish feasibility.

## What to measure next

The report keeps sampled residency estimates, lifetime RSS, lifetime physical footprint and measured MLX peaks separate. None can be added to the mapping plus KV charge. The allocator's cumulative peak resets once after warmup. A rise between consecutive reads places a new high in that interval. For the window from the first chat admission active read through the return peak read, a rise gives the observed maximum. On a plateau the larger endpoint active reading supplies a lower bound and the prior high supplies an upper bound. Neither result isolates chat scratch. Sequential reads, prior work on the device and unresolved aliases prevent that attribution.

At B admission, first reconcile the retained public mapping, A tail and private chat tail with the allocator and outstanding reservations. Track canonical backing IDs across aliases, allocation, reuse, command completion and release. At chat pickup, separately verify the paused parent's scratch and transfer the protected foreground reservation under the same generation. Charge any other live workspace, enforce a route-specific capacity, and fail closed on a change in device pressure, identity or ownership. Until then the adapter remains `OSC_METRIC_MISSING` and all three non-KV bounds remain null.
