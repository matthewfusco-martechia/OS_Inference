# One shared-prefix prediction for two private writers

This is a disabled, in-memory source proposal for Qwen3-14B, 8,192 prepared IDs, G64 affine4 KV. It targets two replacements of existing histories under a single project owner on one exclusive actor. A single Metal command contains two ordinary compute encoders. Both private writers are outstanding at the same drain, with independent storage. The encoders are ordered. This does not demonstrate concurrent GPU execution, batched matrix arithmetic, lower latency, or greater throughput.

## Reproduce the CPU review

Run from the project-cycle2 checkout using Python 3.10 or newer.

~~~sh
D=Research/ProjectPairedDecode
python3 -I -B -S "$D/test_pair.py" --root . -v
python3 -I -B -S "$D/stage.py" --root .
~~~

The first command runs seven portable tests and four source checks. Without a native source tree omit `--root .` on the test command. The portable fixtures reuse the pinned [admission state machine](../ProjectBatchAdmission/step.py). No launch, native build, prompt or model is needed. The second command prints a deterministic unsigned inventory. Its Python API is `render(root) -> dict[str, bytes]` with four source replacements in memory only. The native parent hash covers the pinned 11 files in the engine. A separate hash binds the kernel Swift sources. These hashes are source checks, not proof of compiler, shader library, asset, binary or execution identity.

| Inventory | SHA-256 |
|---|---|
| Native inputs | bb53c95eb5814c4071b2db2fed481522ef9cc4f20baf35f5d7b751c262690e32 |
| Kernel sources | 09bfa47c426151336c1acc03dc2a51e21733a9345eaf6f568d91a8ab046b8740 |
| Generator and templates | a700cebc5c84f3c0f0753da645f408aa30e2de266cc071716c4c9542d449038d |
| Four rendered inputs | 56ae1bc75badede4575ef5487ce38b0550855a115dfc533cd0cc14ab76653334 |
| Extracted encoder | 961c313aa1fd134f32596a228237fec56489321008527d6cd6222e8dd579a150 |

Every insertion requires OS_PROJECT_PAIRED_DECODE=1. The tests remove these guarded blocks and compare every remaining byte. The C ABI, application, GPU kernels, stock submit and fallback paths stay untouched. Because the opt-in extends an internal virtual interface, all private translation units would need to be rebuilt together with the same define. No host authority or route is installed.

## Why a separate command path

* [MetalBackend.mm](../../Sources/OscillaEngine/Metal/MetalBackend.mm) lines 64–137, 237–289 and 290–388 own the scratch, KV bindings and three-slot feedback ring. [Argmax.metal.swift](../../Sources/OscillaKernels/Metal/Argmax.metal.swift) lines 52–99 write the next input word. Scheduling A into slot 0 and B into slot 1 of the same backend overwrites B's seed. Even separated ring words leave one shared cache vector and one scratch bank.
* [Pair.mm.in](Pair.mm.in) imports the exact stock allocation and dispatch bodies. It retains the owning weight file buffers behind the non-owning Ref fields and copies immutable pipeline and frequency references. Each writer gets fresh mutable resources and bindings, owns slot 0 of its own ring and writes feedback to slot 1. A and B share only the sealed project views as KV. The old backend stays idle. There is one commit gate, one mandatory drain, and a separate pending result check for each true slot. No direct user callback occurs under a lock or on an undrained command.
* [Prefix.cpp.in](Prefix.cpp.in) checks the native sealed mapping, same model and scope, both original prompts, exactly 6,144 authorized IDs, equal 2,048-row balanced widths, 2,560-row private capacities and 480 disjoint plane intervals and IDs. After k accepted predictions, the last seed is still unconsumed. The absolute position is 8,192+k−1 and the private row is 2,048+k−1. The shader reads the prefix at pitch 6,144 and appends at private pitch 2,560. The CPU test follows [LongContext.hpp](../../Sources/OscillaEngine/Metal/LongContext.hpp) lines 30–58 for each half of every key and value head, and compares against an independent per-head row calculation at k = 1, 8, 16 and 63. Its symbolic predictions exercise addressing only.
* [Engine.cpp.in](Engine.cpp.in) preserves the serial reentry guard. The trusted actor must burn each attempt once, pre-debit and pin all immutable inputs, evaluated owners, identities and reservations before the first dereference, and atomically recheck cancellation, authorization, pending chat and current headroom under the same mutex through commit. A rejected attempt before commit leaves the cursor unchanged. A submitted cancellation always drains, and may leave one written row in its tentative tail. Drop the entire cancelled candidate after witnessed retirement. Preserve its old branch. Quarantine ambiguous commands, partial failures and uncertain releases. Do not retry or infer memory credit from a return status.
* The actor must also enforce the exact checkpoint, prompt grants, consumer epochs, stop history and uninterrupted custody of all real backing allocations. Disjoint virtual addresses do not rule out physical aliases. Staging is private to the matching attempt, and delivery requires another current grant check. A pending chat must run before delivery or another agent step, with its own grant, admitted storage and explicit outcome. For a pending precommit chat, discard the never-enqueued command first. For a postcommit chat, wait for the full pair. A delayed second encoder may worsen responsiveness.

## Byte floor

| Storage | Bytes |
|---|---:|
| One immutable prefix, 6,144 × 46,080 | 283,115,520 |
| Two old private branches, 2 × 2,560 × 46,080 | 235,929,600 |
| Two new private candidates, same pitch | 235,929,600 |
| Protected maximum future chat | 117,964,800 |
| KV floor | 872,939,520 |
| Per new lane, 24 resources, logical | 11,341,336 |
| Both lanes, individual 16-KiB rounding | 23,101,440 |

The 832.5 MiB KV floor assumes no earlier chat or retirements. Add 22.5 MiB for a retained 512-row chat while renewing a full future reserve. One additional 16 KiB per private plane across those six private banks gives a sensitivity of 877.5 MiB. Enforce the 2,560 MiB KV cap using the actual backing ledger, including all held and retiring work. The 22.03125 MiB incremental rounded scratch already contains 98,304 bytes of controls and both four-byte pending result words. It excludes additional actor staging. Keep the existing serial backend, command and wrapper overhead, prefill and chat workspaces, prompt storage, model, allocator residency and process pressure charged separately. Reject unexpected resource sizes. Unknown process bounds block authorization. The 12 GiB process guard remains independent.

## First supervised falsifier

1. Use a separately reviewed host. The current [ProjectReader.swift](../../Apps/BaselineBench/Sources/OscillaSessionKit/ProjectReader.swift) lines 672–731 evaluates one private tail, runs the entire generation inside a single lifetime and publishes on success. It does not expose two paused uncommitted cursors. Start only after a sealed map and two existing slot histories have been committed. Pin the host identity and approved same-project 8K agent A and B fixtures. Never use old private history as the new writer. Disable pairing when any prerequisite is missing and consider serial work under its own independent admission.
2. From independent fresh candidate buffers, compute both ordinary controls through ordinal 9 in A→B and B→A order. For the pair, prepare each independently through ordinal 8, using an exact native limit of 8 with the same physical pitch. [Engine.cpp](../../Sources/OscillaEngine/Engine.cpp) lines 149–169 can queue a prediction ahead. Stopping a longer generation by refusing the eighth callback could already have written the row being tested. Require all eight accepted IDs, no early stop, exactly 8,199 active rows and no pending commands. Hold if seeds are indistinguishable for the seed-collision test. Keep terminal and denial results visible.
3. Compare stock controls with one two-encoder command in each order from the same initial state. Slot identity stays fixed. Require exact prior and next IDs, both active cache digests, all 46,080 newly written bytes per agent, untouched padding, unchanged prefix, old histories and unrelated chat, and identical slot ownership. Require the original ring canaries, both success masks, an independently witnessed drain and no duplicate emission. Callbacks and continuation still need the original serial actor. No prompt, token or KV payload belongs in public logs.
4. Repeat negative cases before encoding, after encoding, after submission, after drain and between callback acceptances. Revoke or cancel either grant, present a stale attempt or alias, offer chat, force a failed drain and reject a callback. Require no later publication by the failed recipient, no discarded delivery counted, preservation of accepted results and old branches, safe progress of the surviving lane, explicit chat disposition and no unverified release. Include all work, full power and memory gates, and reject any ambiguity. No speed or tail claim follows from these correctness cases.

The source checks do not execute Objective-C++, prove driver behavior, authenticate a grant, validate a device drain or provide callback parity. The first integration blocker is the missing trusted two-cursor actor and independent process headroom proof. No existing test, scheduler, publication path or entitlement changed.
