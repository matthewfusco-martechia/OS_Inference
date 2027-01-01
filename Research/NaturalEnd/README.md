# Natural end witness

**Decision — hold physical use.** Keep this disabled overlay and supplemental
veto for review. No transport, build or launch interface is provided. No
accuracy, timing, cache equivalence or release credit follows from the tests.

## Baseline and hypothesis

[FitTransferRetry](../FitTransferRetry) already checks the entire prediction
sequence through the first EOS against a forced control. The natural overlay
stops lookahead and includes the stop token in its callbacks. The
[reusable prefix query](../../Review/Sources/OscillaEngine/Engine.cpp)
caps the comparison at the requested count minus one. A matching prefix
with an extra row can pass that test. A 64th prediction equal to EOS also
leaves the reason for stopping ambiguous if only the output list survives.

Can native callback decisions, serial decode counts and the uncapped logical
cursor distinguish those cases without changing greedy selection? Require
the native record, externally sealed witness and already authenticated
observation to agree exactly. Reject every missing or altered field, fail
closed on any exception and retain the first failure.

## Offline reproduction

From the repository root with Python 3.11 or later, run

```sh
python3 -I -B -S Research/NaturalEnd/test_end.py -v
```

Ten tests passed using only the standard library, synthetic fragments and
synthetic records. The first counterexample passed the capped comparison
with an extra EOS row. The new check rejected the extra row. It also rejected
a stop claimed at the limit without callback refusal, an alternate or early
EOS, lookahead, missing completion, failed drain, changed bindings, reordered
events, duplicate keys and source drift. Counts 2 and 64 are boundary tests.
Actual scoring retains the original answer requirements.

## Source contract

[observer.py](observer.py) accepts only an in-memory dictionary of source
bytes from the disabled [natural template](../FitTransferRetry/natural.py).
The map digest hashes sorted compact JSON of file names to SHA-256 hex
digests, including the final LF.

| Declared map | SHA-256 |
|---|---|
| Disabled natural input | `a9c4706ceeefb1fb338fa41a1f1eb12a0e18dcb297b1b80f4f5484037fe02244` |
| Disabled observer output | `408df1a5f5aec6325ca1c3dd9dc03285f5cb7f8b23a83a96c2feb2c5c34c666e` |

The standalone suite tests the substitutions and refusal paths on pinned
fragments. It does not reconstruct the complete template. Full source
verification requires the separately authenticated 12-file template.
Do not substitute the checkout's default engine. Both the natural CLI
guard and the separate transport refusal must remain in place here.

The observer rejects callback 65 before emission or indexing. It records
each actual callback return, successful contiguous submits and waits, then
the logical prefix size after drain. Reset, generation entry, exceptions
and extraction clear stored state. Swift takes the result once and passes
it through local return values. No witness is added to scorer output.

## Verification boundary and next action

[verify.py](verify.py) accepts the separately authenticated 326 little-endian
UInt32 words and fit-end-v1 sidecar plus their independent digests. The six
header values are event count, submitted count, completed count, prefix rows,
drain indicator and stop reason. Both final indicators must be one. Each
of 64 slots holds ordinal, prediction, callback continuation, submitted and
completed counts. Unused slots must be zero. See the synthetic packet in
[test_end.py](test_end.py) for the sidecar layout.

A future collector must authenticate the build, sidecar transport, attempt
marker, exact stdout and matching forced row independently. Bind them to
one action before calling check(). Never derive a missing witness from the
answer. Provenance, clocks, resource policy, answer quality and writes outside
native accounting require separate checks.

A separate offline replay reproduced all twelve output files byte for
byte from the pinned template. Checks on each changed or removed file
and on both disabled routes rejected drift. The three precision modes
retain the same selection logic. The existing receipt chain pins a
different source map. Before any physical use, separately register the
actual observer source, build and transport while preserving the old
markers and scoring.
Preserve the interrupted attempt and all exclusions. Require the original
21 forced positions before the 21 natural positions, all original scorers
and the [active-state veto](../FitTransferIntegrity). The standard engine,
MLX fallback, admission rules and reserved inputs remain untouched. No
compiler, physical test or full build suite ran for this offline study.
