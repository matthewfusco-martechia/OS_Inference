# Separate-reader Willow admission study

**Refuse the two-reader design before opening a model or reading a ticket.** The hypothesis was that an independent ephemeral reader could serve the original Willow ticket on the first eligible Orchard boundary within the existing 12 GiB process cap. The conservative two-mapping charge alone exceeds that cap. No launch, timing, quality, isolation or swap result is claimed.

From the repository root run `python3 -I -B -S Research/SeparateReaders/test_guest.py`. They use only source and public summaries. The pure expression `stage(inputs(root))` returns one standalone Swift source as bytes. It combines the serial ProjectReader and PrefixWorker entry with a file-private extension. This input replaces both ProjectReader.swift and the probe entry in an isolated serial target and requires the separate OS_WILLOW_PAIR compile condition. The generated SHA-256 is `21fba7ff835dd366c7957661802685a6cfe81dfbbf5983e805a24586b500eb3b`. No build, parser, compiler, runtime, fixture generation or device validation was performed. Keep this source outside the standard engine and existing registrations.

## Why the single reader is on hold

The [registered manifest](../../docs/prefill/project-verification/manifest.json) assigns agent B and its donor to Orchard, but the 128-ID chat to Willow. The original [synthetic worker](../PrefixWorker/PrefixWorker.swift) passes the background scope to the private chat. Its offline adapter infers isolation from the expected result without binding the ticket to its registered project. Disable those paired slots before any input read. Keep the original records intact. An authorized request must satisfy both the source registry and the receiving reader’s lease.

## Why the existing handle cannot be borrowed

Pinned Engine.cpp owns a mutable OscModel with a GPU backend. projectDecode sets projectDecoding and clears it on return. In MetalBackend.mm, begin appends projectCache views and changes defaults.prefix. Decode writes the command ring and reads results.contents. Cleanup clears cache and projectCache. Serializing calls keeps them from overlapping but does not prove all scratch or results are erased. There is no independent workspace or tenant reset contract on that handle. The prototype gives Willow its own native handle, tokenizer and MLX model, referencing the same verified read-only MAP_SHARED files through separate wrappers. It makes no claim of physical page reuse or allocator sanitization.

## Admission accounting

The pinned footprint-02 summary reports shard sizes of 5,354,381,380 and 2,953,517,136 bytes. Their 16 KiB rounded spans sum to 8,307,916,800 bytes per handle. Charge both in full, with no alias discount. This is a conservative admission calculation. Resident memory remains unmeasured. Scratch, heaps and other runtime costs would still need separate coverage.

| Bytes | Fresh 0 and 3 | Automatic 1, 2 and retry 7 |
|---|---:|---:|
| Two full mapped spans | 16,615,833,600 | 16,615,833,600 |
| Held donor | 283,115,520 | 283,115,520 |
| Paused B tail | 401,080,320 | 117,964,800 |
| Protected ticket reserve | 117,964,800 | 117,964,800 |
| Total charge | 17,417,994,240 | 17,134,878,720 |
| Exclusive process limit | 12,884,901,888 | 12,884,901,888 |

The child's 23,592,960-byte private allocation fits inside the protected reserve. The native chat budget uses the held donor plus paused B tail as in-flight bytes and zero child holdings. B separately protects the full ticket reserve. The first gate runs before readiness and therefore cannot be used as a worker under the original controller. Slots 4–6 are outside this standalone pair study. No slot can be skipped, relabeled or retried through it.

## Unexecuted boundary contract

The private child would be provisioned asynchronously after donor verification, before B arrival, then used only on the synchronous boundary while the parent holds its lane. Its setup_begin and ready times are the absolute guest.setup_ns and guest.ready_ns. Charge their difference separately in whole-request cost. B service still starts at B arrival. The chat becomes due 250 ms later. The worker timestamps selection and authorization before reading ticket content, verifies both actual owners, archive bindings, shard identities and directory, and invokes native admission on Willow. No prefix grant, lookup, recursion or fallback is available to the child. Both readers audit their own branch and the worker rechecks the donor. The child's retirement timestamp follows branch reset and precedes lease revocation and final synchronization. It does not attest physical release. Failed checks propagate. The six tests check frozen source identities, transformed order, guard arithmetic, lane use, independent audits and the backend evidence. They cannot establish runtime behavior.

A separate study could register a genuine same-project synthetic ticket and preserve Willow as a negative pre-read test. An independent process for Willow would still need a combined device-memory guard, a single exclusive queue, separate authorization and complete scheduling and process costs. Neither alternative changes the present refusal.
