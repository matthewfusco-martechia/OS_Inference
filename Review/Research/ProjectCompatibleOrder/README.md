# Scheduling compatible project requests

The [combined screen](../ProjectCombinedCheck/design.py) fixes the lengths for its related A and B pair. It does not establish that arbitrary questions about the same project will share. With the original balanced reader, the 32K notes questions of 32,679 and 32,676 IDs both start with 2,043-ID chunks. They can reuse 30,645 of the 30,660 authorized rows. Change the second length to 32,704 and its first chunk becomes 2,044 IDs. Reuse drops to zero.

## Reproduce offline

~~~sh
python3 -I -B -S Research/ProjectCompatibleOrder/test_order.py -v
python3 -I -B -S Research/ProjectCompatibleOrder/order.py
~~~

Requires Python 3.10+ and two pinned inputs in this tree. The [balance and ledger reference](../ProjectPrefixPlan/compare.py) checks the [length corpus](../../docs/prefill/project-cycle/evidence/length-mix.json) against the 1,090 original matcher and budget tuples. Only its original balanced schedule is used. No tokenizer, model, device or native build is needed. The JSON report includes the completed order, per-pair reuse and byte counts.

## What the queue assumes

* Use each of the [16 questions](../ProjectLengthMix/README.md) once, in recorded order. Assign even numbers to A and odd numbers to B. Keep each role, length, private request and original chunk list, including the partial last chunk and separate logits ID. Both roles may seed. The 16 independent descriptors are ready before ordering. Only eight are visible at once. At most two background histories are live.
* The synthetic host attests to distinct private requests, matching owner, project, checkpoint, execution profile, current grant generation, authorized cap and exact public IDs. Lengths alone never authorize reuse. Only completed identical chunks through the cap count. An edited public identity conservatively misses. Real callers would have to verify the current grant, mapping and exact IDs again before use. Dependent requests and mixed grants are excluded.
* Process one pair at a time. The oldest starts first. Both histories and the immutable mapping require explicit owner release after delivery before another pair starts. A denied second request consumes no new allocation. Charge all of its prompt again privately after release of the seed and mapping. No automatic eviction or implicit replacement.
* FIFO takes the next two requests. The blocked policy only considers a promotion when the second would be denied. The optional bounded policy also considers one when the second fits but misses. In a group of 4, 6 or 8, bring its last request forward to second only for a compatible hit. Keep every displaced request in order and commit the entire group before another promotion. Require more hits, fewer processed input IDs and no extra refusals over that group. Choose the largest reduction, then the shortest group.
* A job may be passed by at most one younger background dispatch, with at most 4,096 extra input IDs processed ahead of it relative to FIFO. The measured quantity here is planned input work including the last logits ID. This is no guarantee on seconds, foreground traffic, answer generation or time waiting for owner releases. The eight-ticket limit is exploratory. The in-process queue would still need to handle independent descriptors for each occupied slot.
* At a drained boundary, next_action checks current holds and gives an authorized private foreground request precedence even while waiting for release. It waits for a safe point and denies an unfunded dispatch. An explicit matching release and reduced hold are necessary to retry a deferred request. The function assumes the host reports the real held bytes, drained state, releases and authorization. It does not implement synchronization, grant issuance, cancellation or actual KV management.

## Results on the recorded order

Matches are out of 240 ordered pairs of distinct questions. Hits and denials count the eight proposed pairs. Input savings compare the bounded policy to FIFO. Blocked and bounded give the same results at 32K. At 8K the blocked policy always preserves FIFO.

| Base, layout | Actual ID range | Matches | Hits FIFO / blocked / bounded | Denials FIFO / bounded | Input IDs saved | Peak admitted MiB | Peak held MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| 8K ticket | 6,177–6,222 | 16 | 1 / 1 / 2 | 0 / 0 | 4,638 | 742.5 | 630 |
| 8K notes | 8,164–8,209 | 20 | 2 / 2 / 2 | 0 / 0 | 0 | 900 | 787.5 |
| 32K ticket | 30,693–30,738 | 74 | 2 / 5 / 5 | 6 / 3 | 86,145 | 1,620 | 1,507.5 |
| 32K notes | 32,676–32,721 | 78 | 3 / 5 / 5 | 5 / 3 | 61,305 | 1,800 | 1,687.5 |

KV planning uses 46,080 bytes per row, 512-row rounding, 64 output slots, a retained 41-ID chat with 64 outputs (22.5 MiB), a transient 2,048-row seed chunk and a protected 2,048 + 256 chat reservation (112.5 MiB). The peak admitted column includes the reserve and creation transient where applicable. Peak held covers committed KV only. Both peaks are unchanged by ordering. The 2,560 MiB cap rejects simultaneous requests reaching 2,880 or 3,037.5 MiB. These requests never coexist in this simulation. Deferral gives no memory saving credit. The analysis cannot estimate resident memory, elapsed time or model quality.

Across 16 rotations in both directions the bounded policy saved input in 24, 14, 32 and 30 of 32 orders respectively. Other orders tied. The largest extra work ahead of one job was 2,043 IDs. The orders are dependent sensitivity checks and the policy selects only improvements by construction.

For a device study, first compare blocked ordering to FIFO on the 32K notes group numbered 4 through 7, including a reversed control. Verify original predictions and active digests independently, denial with unchanged state, explicit owner releases, foreground wait, total completion and maximum older-job delay. Include actual process peak and charge every retry. Neither this projection nor a faster queue could qualify changed arithmetic.

## Offline C++17 check of blocked ordering

Run from a writable workspace with a C++17 compiler on PATH. Set ENGINE to the root of a checkout containing the pinned budget sources or to its Sources/OscillaEngine directory. In a Review bundle the engine can be external to the bundle.

~~~sh
D=Research/ProjectCompatibleOrder
ENGINE=.
python3 -I -B -S "$D/test_order.py" -v
python3 -I -B -S "$D/test_verify.py" --engine "$ENGINE" -v
python3 -I -B -S "$D/verify.py" --engine "$ENGINE"
~~~

[verify.py](verify.py) pins the original Python planner, which checks the length corpus and balance reference. It checks the SHA-256 of both ProjectBudget.cpp and include/OscillaProjectBudget.h, then copies those exact bytes and the two isolated C++ files into a disposable subdirectory of .build. It runs the following command there, feeds the 128 generated orders to the executable and removes that subdirectory. The only engine code linked is the unchanged admission planner.

~~~sh
c++ -std=c++17 -O0 -Wall -Wextra -Werror -pedantic check.cpp ProjectBudget.cpp -o check
~~~

[CompatibleOrder.hpp](CompatibleOrder.hpp) independently chooses each group with the blocked policy. It computes the balanced width from the full request minus its last ID. Every seed, receiver, retry and private chat admission calls osc_project_budget. A different attested public identity forces the receiver fully private, even if some earlier chunks might match. Any eventual caller must disable partial reuse on that path. A seed with no complete authorized chunk falls outside this experiment. Only the two frozen public caps are admitted.

[check.cpp](check.cpp) checks the simulated pair lifecycle and tries a maximum private chat at every tested drained stage. It checks for refusal without allocation, owner release before retry, stale or mismatched releases, unsealed or edited publications, revoked grants, paused work, invalid widths and the one-byte limit crossing. The Python comparison requires exact ticket order, published and reused rows, seed and receiver charges, held bytes, private retries, admitted peak and maximum retained bytes for each pair.

**Reference result.** All 128 orders and 1,024 pairs agreed. The emitted numeric rows have SHA-256 51bc493a19f214020335336a0964f87b525b1440d74b25ab8acfd1539de41d8a. The aggregate improvement can shift a denial to a different request. In the recorded 32K ticket order, FIFO retries 5, 7, 9, 11, 13 and 15. Blocked ordering retries 9, 11 and 14. Across the dependent rotations, 29 of 32 ticket orders and 12 of 32 notes orders have at least one newly deferred receiver. A release delay can outweigh a favorable input-work bound for that job. The four-ticket notes test avoids this shift in both directions.

### What the host must still prove

* A trusted host must bind fresh, non-reused batch and grant generations to immutable descriptors. It must verify the public IDs, current permissions, independent roles and mapping identity when using them. The test handles merely stand for those attestations. A gate that sees a revoked grant permanently refuses further action. The host must discard the remaining plan, perform authorized cleanup and replan after a cancellation, revocation or changed descriptor.
* The simulated release requires the exact pair, delivered branches, current authority and the post-release hold. An existing private chat still costs 22.5 MiB. The host must serialize delivery, release and the start of the next pair, retaining that chat independently. This CPU check does not demonstrate a live reader reset that preserves chat.
* The foreground admission check follows the [combined reservation convention](../ProjectCombinedCheck/design.py), using the dedicated private chat work type for both idle and paused cases. A host that spends that reserve only on paused work must account separately for idle dispatch. The check does not submit chat or measure a real interruption. The host must claim the ticket once, reserve its bytes and reconcile actual post-chat holds before proceeding.
* No model, actual KV, cancellation cleanup, concurrency, token outputs, runtime latency or process memory were tested. There is no automatic change to a reader or queue.
