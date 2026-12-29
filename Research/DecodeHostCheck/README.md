# CPU check of the pinned partial-layer handoff

Run here with the matching engine source and the frozen sibling DecodeContinuation package.

```sh
python3 -I -B -S test_check.py -v
python3 -I -B -S check.py
```

The first command runs seven Python source and refusal tests. The second uses the system C11 and C++17 compilers to run one temporary host entirely on the CPU. It requires the LP64 ABI, writes only to a disposable subdirectory here, and does not invoke an engine build, Apple frameworks, Swift or a device workload. On this Mac the system compiler wrapper emitted developer-cache discovery warnings. Both compiler invocations succeeded. All fixture bytes, events and clocks are synthetic.

## Scope of the proof

* The generator SHA-256 is `eac9e04f7275175f67c476b5eb1c829ac586e91f94922c4c646c2976ef8167d2`. The expected 44-file render is `ae638c4cbc8a5bd5b0e660e792750f4191dd539aa2d8c57effd85b71cc0a29db`. The ten extracted source units have aggregate digest `0f76dde0a937bcb8ec8633134abe76b356e3a791d311a5719c8e4a09beaab987`. The three host inputs have digest `660597ebc4af1047200e5ea9a6c8e730ea700672da947e462c84552d8f93aa90`. The last two hashes cover the compact sorted JSON map from basename to file SHA-256.
* The original generated DynamicDecode, BeforeCommit and ABI headers are included verbatim. Engine.cpp contributes the actual model struct, generate, projectDecode and dynamicDecode functions. The test extracts the C++ suspension, binding, abandonment and final recheck logic from MetalBackend.mm. It substitutes synchronous fake commit, completion and new-encoder calls at the three intermediate boundaries. A model-free backend supplies layer arithmetic, feedback and the ring. No external state or checkpoint is opened.
* Both C and C++ assert the field offsets and alignments, including a 152-byte OscVetoStep and 88-byte OscDynamicContext. C initializes the native context and checks C++ writes back through the same storage. The test changes a consumed byte count and requires rejection. Clock ticks check order only.
* One 112.5 MiB private address space is reused across all scenarios. The harness touches only synthetic private row stripes at the real 2,560-row pitch. The 30,720-row public mapping and 512-row foreground branch use disjoint address ranges for pointer comparisons only. Neither is dereferenced. There is no physical memory result or retirement credit.
* The fake writer applies two independent residual recurrences to all 10,240 bytes per vector on each completed layer. The expectation uses a closed form and independently calculates all six plane addresses across eight heads, 40 layers and every consumed prediction. It compares every newly active row byte and emitted ID. It also checks exactly-once visits versus deliberate recomputation, outstanding commands, callback counts, owner cleanup and scratch restoration. Prompt rows before the synthetic prediction sequence are outside this check.

## Expected matrix

| Cases | Expected observation |
| --- | --- |
| 48 | Recompute and retain at 10, 20 and 30 completed layers. Issue the request either immediately after completion or before committing the next group. Exercise seed ordinals 1, 8, 16 and 63. |
| 12 | Six denied tickets with no callbacks and six foreground cancellations after four deliveries. The fake host suppresses child publication and the parent still matches. |
| 3 | Whole command, first-group veto, and arrival after the final command. No carry or retroactive early interruption. |
| 126 | Twenty-one faults per cut and observation edge. Include cancellation before admission, refusal after child completion, thrown callback, child error, duplicate pickup, changed receiver, stale buffers, seed drift, busy ring and command failure. No next parent callback. |
| 144 | Change the last byte of each of six planes for every head at each cut. Every draft fails before the next prediction. |

The run reported **333 sessions, 63 completed outer requests and 270 expected refusals**. The 63 include the 12 intentionally unserved foreground cases. An additional **54** rejected low-level operations cover invalid identities, stale cursor or ordinal, double consumption, corrected retry after a failed take, repeated save and malformed attempt headers. These are misuse checks of internal C++ functions. No external resume handle is exposed.

## Integration boundary

There was no discrepancy in this CPU matrix. A C++ pointer and shape check cannot authorize an independent sender. The real Swift lease, admission, inbox, publication and final active digest checks remain essential. The entry point here begins inside dynamicDecode after the native prefix authorization layer. The tests check source anchors for that layer and Swift lifetimes, without executing them. A simulated revoke is an explicit refusal by the host callback. CPU cancellation and fake publication provide no evidence for a simultaneous owner race in Swift.

Before the timed comparison, verify the Swift import of this C layout and run a supervised, untimed parity check on each actual cut. Require matching natural IDs and full active cache digests, exact generation and scope on both sides of chat, cancellation after four foreground callbacks, refusal before admission and after child completion, no publication of failed drafts, and a fresh independent follow-up. Verify actual Metal completion ordering and shared storage lifetimes. Preserve exact error outcomes and all earlier quality failures. No latency, release or admission decision follows from this test.
