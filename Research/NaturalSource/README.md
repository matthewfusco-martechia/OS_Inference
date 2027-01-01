# Reversible source binding for natural answers

**Keep the source disabled.** A source map identifies the exact files used for a build. The collector and independent replay must agree with the separately approved template and evidence digest. Both can agree with each other while using the same stale evidence.

## Question and baseline

Can we add the [NaturalEnd observer](../NaturalEnd/observer.py) and a fixed Swift encoder test while preserving both execution refusals and recovering every byte of the disabled template? The [retry template](../FitTransferRetry/natural.py) is the starting point. Its later evidence substitution changes the input that NaturalEnd checks. The observer must run first. The original observer leaves the transport stub closed.

[Binding](binding.py) checks the complete template and observer digests, adds a comparison with the supplied digest beside the unconditional false condition, and inserts the fixed fixture before the unconditional transport error. Only the command file changes after the observer step. Undo must restore the original twelve files. Both proposed file sets and their evidence and source digests must match this derivation. The comparison writes nothing, issues no authority and leaves the original receipt chain unchanged.

## Public reproduction

From the repository root, use Python 3.11 or later.

```sh
python3 -I -B -S Research/NaturalSource/test_binding.py -v
```

Ten tests passed using only public code, synthetic fragments and a fixed byte vector. The first stale collector failed even though it supplied a matching digest of its own files. The tests also reject stale replay, both roles stale together, a relabeled digest, changes to each of twelve files after rehashing, missing or repeated guards and malformed digests. The strict entry rejects fragment maps. The fragments exercise edit order and reversal without representing a complete template.

[FrameFixture.swift](FrameFixture.swift) contains the exact fixture block used by the edit. Its standalone wrapper uses Foundation and CryptoKit. The frame consists of ASCII `FITEND01`, 32 bytes of `0x5a`, the SHA-256 digest of the three bytes `7b 7d 0a`, and 326 zero UInt32 words. Its 1,376 bytes hash to `734a7bebf9428cb1c8c5697c1538610d919208b4f75ce28b3e0653bb4e04cd2c`. The Python test independently computes that value and distinguishes a missing final newline. The zero words cannot represent a valid end witness or distinguish byte order. A second standalone self-test uses the same encoder with nonzero words and a different precommit. Its little-endian frame digest is `aef5c89a28c8901aa1d5a2246007ce5598f698560fc6b28604d8aa6d9d88ad82`. The Python tests reject the big-endian alternative and verify that the second case stays outside the disabled source map. Neither Swift self-test has been compiled or run at this milestone.

## Separate full-source result

An offline comparison with the complete source bytes restored all 12 files exactly. Three stale role combinations and 12 individually changed and rehashed maps failed. This check used a synthetic evidence digest. The complete starting template bytes are **not bundled**. The public test command cannot reproduce this full-source result from the digests alone.

| Identity | SHA-256 |
| --- | --- |
| Disabled template | `a9c4706ceeefb1fb338fa41a1f1eb12a0e18dcb297b1b80f4f5484037fe02244` |
| NaturalEnd overlay | `408df1a5f5aec6325ca1c3dd9dc03285f5cb7f8b23a83a96c2feb2c5c34c666e` |
| Synthetic evidence | `6585c7bc7ec62f36a387b51d1d12fbe41c44f405b7efb15fbf2b81669766b705` |
| Disabled result | `56a270969e4dddf45f547fbeca3d6dfddcae199b43a89433b654f4bf71152882` |

Given the separately authenticated disabled template as a dictionary of relative names to bytes, `derive(template, EXAMPLE)` requires the exact result above. `undo(result, EXAMPLE)` must return the template. Each candidate for `compare` consists of its file dictionary and a dictionary with `source` and `evidence`. Supply the expected evidence independently.

## Next decision

Check the standalone Swift known answer separately before considering a new build identity. Preserve the original 21 fixed controls and seal before 21 natural answers, scoring, state checks, prior failures, reserved inputs and resource limits. The example supplies no transport, authenticated execution, benchmark, accuracy result or eligibility.
