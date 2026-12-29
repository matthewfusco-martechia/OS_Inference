# Admission for a second private prediction

This is a disabled CPU state machine. It starts at the same prepared ordinal 22 as [PairedCustody](../ProjectPairedCustody/README.md) and considers at most ordinals 23 and 24. [BatchAdmission](../ProjectBatchAdmission/README.md) covers one command. The new question is what remains affordable **after** that command, including when one delivery is stalled, one grant has been cancelled or a private ticket interrupted the step. No actor, certificate, allocator, live grant, model or device is created. The calculations do not depend on any paired pilot result.

## Run from the review root

~~~sh
D=Research/ProjectOverlapAdmission
python3 -I -B -S "$D/test_overlap.py" -v
python3 -I -B -S "$D/audit.py"
python3 -I -B -S "$D/test_overlap.py" --root . -v
python3 -I -B -S "$D/audit.py" --root .
~~~

Use Python 3.10 or later. The first two commands need the published research sources and public evidence. The optional source check needs the matching full source tree, regenerates the paired sources in memory, checks the pinned manifest and computes scratch from the existing allocation list. No staged files are produced. [audit.py](audit.py) emits aggregate JSON in bytes and nanoseconds. It omits payloads, token IDs, addresses and opaque handles. All synthetic decision records forbid dispatch.

## A concrete fork

The [current paired host](../ProjectPairedHost/Host.cpp.in) and its serial control allocate both writers. The [Metal overlay](../ProjectPairedDecode/Pair.mm.in) creates both lane objects before the serial versus paired choice. Running the existing serial arm therefore does **not** save a writer or a scratch lane. A true single requires a separate one-writer build.

The 8K G64 pilot starts with **no** prior chat, holds 495 MiB of KV and needs 1,057.5 MiB including two additional prepared tails, two private writable copies and one full protected ticket. Allowing one extra 16 KiB page per MLX plane increases that scenario to 1,076.25 MiB. The following continuation example deliberately adds an old 512-row chat, keeps its grant and holds both prepared snapshots. Numbers are MiB of KV with 1,048,576 bytes per MiB.

| Shape | First pair by pitch | Pair including page allowance | True single including allowance | Evidence limit |
|---|---:|---:|---:|---|
| 8,192 G64 | 1,080 | 1,102.5 | 990 | Serial A/B/A/B answers available through 24 |
| 32,704 K32/V64 | 2,280 | 2,302.5 | 2,183.75 | Serial A and B references, different native layout |
| 32,704 G64 | 2,160 | 2,182.5 | 2,070 | A stopped at 21 on the reviewed natural control. Hold |
| 8,192 K32/V64 | 1,140 | 1,162.5 | 1,043.75 | No matching registered profile. Hold |

Only the 8K G64 shape exists in the paired overlay. The other rows are counterfactual geometry. The K32 row uses 30,660 public IDs at 2,044-token chunk width and 30,720 allocated rows. At ordinal 23 the write is absolute row 32,725 and private row 2,065. Subtracting the allocation instead of the authorized prefix would corrupt the private offset by 60 rows. The 8K values are 8,213 and 2,069.

Now require another 512-row foreground ticket during the first command and retain it after service, even on cancellation. Keep the original ticket, all four MLX histories, the independent writer banks, and the **full future 2,560-row reserve**. No partial, expired or dropped history earns credit. The new ticket consumes the reserve during service. Repay the full reserve before proposing further work.

| Attempt at ordinal 24 | 8K G64 | 32K K32/V64 | Modeled outcome at the 2,560 MiB cap |
|---|---:|---:|---|
| Copy both again | 1,353.75 | 2,567.5 | Both 8K. At 32K only one fresh copy fits, leaving the peer deferred |
| Transfer one accepted writer, copy the peer | 1,241.25 | 2,448.75 | Both fit the modeled KV guard |
| Transfer both accepted writers | 1,128.75 | 2,330 | Both fit the modeled KV guard |

A nominal 32K K32 copy-only second pair appears to fit at 2,541.25 MiB. Seven non-native banks including both tickets and the future guarantee contribute up to another 26.25 MiB in the [cache-page scenario](../ProjectRestoreChatPitch/README.md). Each contains 240 planes. The four page-aligned native anonymous banks are exact under the modeled allocation contract. With that allowance the pair misses by **7.5 MiB**. A one-writer fallback at 2,448.75 MiB permits A alone. Trying B immediately afterward would recreate the 2,567.5 MiB peak. A transfer does not refund bytes. It moves the exclusive right to write the next private row in the **same** live owner. An old committed branch or an immutable MLX preparation cannot be transferred. Unknown backing sizes outside the modeled allocator path require a separate bound or a hold.

Different shapes can fail before this fork. The [edited G64 parent](../../docs/prefill/project-cycle2/evidence/rc-32704-01/verified.json) observed 2,430 MiB then refused a single replacement at 3,172.5 MiB. [Tight retained K32 chat](../ProjectRestoreChatPitch/README.md) would still require 3,341.25 MiB for even one additional 16,896-row preparation with the larger future reserve scenario, before another copy or extra slack on the added preparation. [Independent K32 B](../../docs/prefill/project-cycle2/evidence/inventory-32704-01/data/04.json) initially required 3,182.5 MiB, then 1,662.5 MiB after logical removal of A. That row transition alone cannot establish the return of the 1,520 MiB private allocation.

## Actor and memory contract

[Window](admission.py) reuses the prior pinned Pair and inspect logic for scope, grant generation, sealed map, 240 independent private owners per bank, disjoint feedback rings and unsettled charges. A fixture is an immutable synthetic snapshot, valid only under its original authority. Revalidate that authority and bounds under a serial owner before each transition. Call invalidate on expiry, ownership loss or pressure change. There is no thread safety or authenticating service here.

1. Plan, pre-debit and encode. Pair only aligned ordinals. If both lanes do not fit, try one true single at the earliest cursor, breaking ties by slot. Reject invalid evidence. Use an explicit never-enqueued witness for an encoded veto. Keep every debit through the window.
2. After submission, require the exact command, successful drain and all wrapper returns, even after cancellation. The simulation represents verified returns with a count. A native owner must still check each callback identity and lifetime. A missing, stale, duplicated or ambiguous completion prevents reuse. The one independent foreground ticket preempts further work at the next safe edge. No second pickup or grant reuse is allowed.
3. Hold an independent private pending word and its writer for each slot. Only the matching live receipt can advance one position. A stalled recipient may be bypassed by **at most one** separately admitted single while it remains stalled. Never issue the stalled lane twice. If its outcome is unresolved, wait or explicitly cancel. Preserve already accepted callbacks and both old commitments. Cancellation, stop, inability to replenish the reserve and failed delivery are distinct from completion. At most four productive command issues and one additional veto fit the challenge. This is a count bound, with no elapsed-time guarantee.
4. A transfer requires the same accepted result and grant, a retained live anonymous owner, no aliases and a single-use exclusive witness. The current host unmaps its writers on close and cannot supply this witness. A caller assertion is used only to test the hypothetical transition. Unproven capacity from returned wrappers, elapsed time or sampled footprint is always zero.

Per additional writer the current 8K layout has 24 independent resources totaling 11,341,336 logical bytes and 11,550,720 individually rounded bytes. This includes all three control allocations. The separately charged Controller payload adds a private prompt array and one UInt32 pending word per slot, 32,772 bytes at 8K. The example retains these and all scratch even across drain, cancellation and discard. A two-pair window therefore carries 46,202,880 scratch bytes plus 131,088 payload bytes at 8K. C++ bookkeeping, earlier controls, model and reader lifetime, command objects, allocator overhead, ticket scratch and other concurrent obligations need a separate disjoint bound. The 32K illustration scales prompt descriptors and holds the same scratch term, which is not a verified native 32K bound.

The default missing process bound yields defer. The state-machine examples use **invented stress bounds** of 8 GiB for everything else and 256 MiB for simultaneous additional growth while unobserved. Neither value is an estimate inferred from a run. A byte exactly at 12 GiB fails the process condition. A byte over the KV ceiling fails the independent KV condition. Any actual implementation also needs its host/device pressure guard and precise live ownership evidence.

## Sampling and next falsifier

The [four sustained 8K turns](../../docs/prefill/project-cycle2/evidence/sustained-8192-01/data/02.json), [two serial K32 agents](../../docs/prefill/project-cycle2/evidence/inventory-32704-01/data/03.json) and [G64 B](../../docs/prefill/project-cycle2/evidence/c-screen-32704-01/data/24.json) have **zero sample timestamps** within all seven 22→24 callback intervals, including a one-microsecond tolerance. Those intervals last approximately 67–88 ms within 797–805 ms sample brackets. Sampling sweeps may still overlap a callback. These traces are serial controls, not measurements of the paired step. In G64 case 24 the observed process peak is only 5,944,848 bytes below the cap, smaller than even one lane's rounded scratch. That comparison shows why a historical maximum cannot finance a new grant. It does not place the peak at the proposed step or establish that any memory limit was breached.

After an independently clean ordinal-23 pilot, first extend **only the 8K G64** test under a separate registration. Preserve both old branches and immutable preparations. Establish independent serial 24-ID controls, exact active byte digests and complementary AB/BA canaries. Exercise copy-only, then a single proven handoff of A's live 240 anonymous planes after all original views retire. Keep B pending while A appends exactly private row 2,070 with a fresh command and new feedback ownership. Verify B's unchanged pending word and bytes, then accept or revoke B exactly once. Reconcile both cursors, active digests, canaries, owner lifetimes, wrapper returns, unmaps and all cancellation edges. Preserve the earlier peaks and refusal gates, check per-command allocation counters in addition to the external sampler, and stop on a missing memory, custody or quality proof. No K32 launch, speed, completed-answer or latency qualification follows.
