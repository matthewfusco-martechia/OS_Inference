# Swift import and continuation ownership

The probe is a disposable CPU command-line test. It requires the frozen sibling DecodeHostCheck and DecodeContinuation sources, their repository source inventory, Python 3.10+ and the system C++ and Swift compilers on a compatible LP64 Mac.

```sh
python3 -I -B -S test_probe.py -v
python3 -I -B -S probe.py
```

The first command runs four source and aggregate tests with no compiler. The second uses a temporary directory here for the object, Swift executable, imported header and module caches. The compiler wrappers emitted developer-cache discovery warnings on this machine. Both builds and both synthetic runs succeeded. No engine target, Swift package, model, Metal framework, queue, private fixture or external input is required.

## Source boundary

The parent render is `ae638c4cbc8a5bd5b0e660e792750f4191dd539aa2d8c57effd85b71cc0a29db`. The authenticated extraction digest is `d99283ae9f6d9f555562a7a9756c145ca079d0ae9f42f7cb3d0143b9d67ae229`. The local bridge, layout and trial digest is `c0c2428326bdd168c21f9fd9fd3d2d60ef02353e586105848a66879528791363`. The last two hashes cover compact sorted JSON of basenames and SHA-256 values, using the previous checker's digest function.

The C++ double and the closed-form byte and ID oracle come from DecodeHostCheck. The generated dynamic decoder, carry and C headers remain unchanged. Swift imports the exact C structs, checks sizes, alignment and offsets for every field, writes the context and reads the actual C++ trace through WarmTrace and VetoLog. OscVetoStep is 152 bytes and OscDynamicContext is 88. Invalid capacity, repeated binding and window-closed depth selection are checked separately.

The generated LiveInbox, InteractiveProducer, DynamicBridge, WarmTrace and VetoControl are exercised directly. OS_PROJECT_RELIABLE exposes the existing bounded join and idle observer for cleanup checks. The synthetic lane takes the full-match path, completes the required 39 layer polls and the last prompt poll, then enters native decode. Only in the fake host, the detached sender is triggered at a specified post-command hint. The lane waits for that submission to make each interleaving deterministic. Producer delays and all waits here have **no timing value**. Cancellation and revocation at chosen boundaries are issued from a separate thread while the lane is outside the publication mutex.

The test owns inert branch references. It uses explicit synthetic principals and a separate grant per slot. As in the reader, the displaced reference is held across synchronous inbox publication. Replacement of any other branch is rejected. After every scenario a new grant and an open B window distinguish a denied stale sender from a sender that simply missed the window. Failed attempts cannot deliver or publish twice, cancel a fresh receipt, or revive when an identical principal is reissued.

## Result and limits

For each of two trigger ordinals and three cuts the test exercises 18 outcomes. These include cancellation before pickup, cancellation and consumer failure at four IDs, revocation before and after publication, aborting the outer agent while an independent child runs, refusal of a private alias and release of an orphan after an observer error.

| Observed in the CPU harness | Cases |
| --- | ---: |
| Both branches committed | 24 |
| Only the independent foreground committed | 18 |
| Only the outer branch committed | 36 |
| Neither committed | 30 |
| Total | 108 |

Cancellation after publication returned false. Revocation hid IDs from the old receipt, while the trusted snapshot retained its original terminal status. This does not demonstrate physical erasure. The generated C++ backend and independent checker agreed on the synthetic outer IDs and new active rows. Synthetic chat returned six values and an accepted stop when uninterrupted.

**Receipt substitution is a separate constraint.** The current pendingForDrain check is a Boolean hint. If the first waiting job is cancelled, finish clears waiting while accepting stays true. Another valid send can occupy the opening before the terminal poll. The same holds after revocation and reissue. In 12 of the 108 scenarios the real inbox therefore claimed a different, valid job bearing identical prompt bytes. The supplemental identity check in Trial.swift refused it before child execution, and owner cleanup failed the orphan explicitly. This check belongs to the test. No wrong grant was accepted by the inbox.

For a one-producer, one-submit untimed trial, require the original single sender and reject retries or replacement at the supervisor. Before generalizing, bind the first affirmative drain hint to its exact LiveJob under the inbox mutex. Close further submissions for the remainder of that outer generation while still permitting the terminal poll to consume that same job. Cancellation or revoke must release the lane without transferring the wake to another ticket. Retest both substitution cases and independently verify cleanup on each exceptional return.

The CPU bridge starts after the real prefix matcher and substitutes a fixed reservation, inert branch references and fake storage. It provides no lease, actual reader admission, receipt-to-authority proof for a different host, MLX owner lifetime, Metal completion ordering, model parity, speed or deployment evidence. A real untimed test still requires those checks, independent full active digests and a controlled way to observe each actual cut. The current timing labels alone cannot force one.
