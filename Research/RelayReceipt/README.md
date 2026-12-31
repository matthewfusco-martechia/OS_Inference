# Independent arithmetic receipt replay, version 1

**Hold the order-sensitive step until its own terminal evidence is complete.** The earlier exact [small arithmetic result](../RelayAdmission/witness.json) remains spent. The initial order-sensitive submission stopped before dispatch on swap-ins. The later submission's original verifier reads the earlier observer with the later log. It can therefore fail even when the worker returns a correct result. Preserve that verifier and both attempts.

Run `python3 -I -B -S Research/RelayReceipt/test_review.py -v` from the repository root. Nine tests passed using synthetic records. In a separate local read-only replay, the first arithmetic result matched exactly with a 71,959,104-byte sampled process peak. The first order submission retained its refusal. An incomplete submission remains on hold. This is no evidence of production speed or model quality.

## Review contract

The caller must authenticate the original supervisor, process identity, initial submission prefix, executable and Metal library separately. The local collector records each immutable file and its actual creation and last-write nanoseconds, reads without following aliases and checks for changes during capture. It supplies one `Enrollment` tied to the pair of role and attempt. Never derive the expected prefix or program identities solely from a final receipt under review. For older attempts, disclose which hashes were collected retrospectively. Reject multiple possible load logs in a submission window. Keep raw device records private.

For a completed candidate, call `review(enrollment, files, process_exit, supervisor_sha)`. Supply the actual observer and supervisor log filenames, plus blobs labelled `load`, `launch`, `err`, `executable` and `library`. The independent exit is the observed process exit of the wrapper containing the verifier. The observer records the exclusive supervisor's exit separately. A nonzero wrapper exit always holds the attempt. When the lower-level records independently validate, report the exact arithmetic separately from that hold. Never promote a failed attempt or infer an exit from standard output.

The checker verifies strict JSON, ordered submission, outer log digest and dates, readiness thresholds, the four locked load measurements, swap counters, the executable and library hashes, startup and final memory samples, exact result counts, both child exit records and containment. The original supervisor enforces AC power and the monotonic deadline. File times here are secondary consistency checks and cannot reconstruct an unrecorded sensor. A valid record proves only the selected arithmetic fixture. Timing eligibility is always false.

A refusal, timeout or pending observation has no positive arithmetic credit. Inspect its terminal, load cause and launch markers separately. If any marker exists, preserve the attempt as spent even without usable output. Do not run a second observer for an active submission.
