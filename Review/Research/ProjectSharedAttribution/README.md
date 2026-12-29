# Which project answers recover?

The standalone 32K controls show a real content change for **one agent on one seen synthetic project**. G64 and K32 both supply all five distinct expected codes somewhere across A and B. That pooled count hides the failure for A. Its first code ends in 54 instead of 41 and it omits the middle code. The other two codes move up one slot. K32 restores both missing codes to A and places the other two correctly. B stays correct. A separate private chat does not enter these denominators.

| One answer per agent, through first stop | G64 | K32/V64 |
|---|---:|---:|
| Distinct facts present across both authorized responses | 5/5 | 5/5 |
| Common public facts present for **both** agents | 1/3 | 3/3 |
| Requested codes present for their own agent | 6/8 | 8/8 |
| Codes in the requested position | 4/8 | 8/8 |
| Exact agent answers with stop | 1/2 | 2/2 |

These are [K32-02](../../docs/prefill/project-cycle2/evidence/k32-02/index.json) prefixes of 64 forced predictions. A changes at zero-based ID 4, before its first release code is complete. B first changes at 31, **after** its stop at index 27. A's middle fact starts at input index 16,351, one digit before the 2,044-ID chunk boundary. B reads the same fact correctly from the same position. Neither observation establishes the cause.

The literal comparison constructs expected answer IDs from the public fixture codes and single spaces, then checks the actual ordered IDs and the actual stop. It independently agrees here with the frozen whitespace and positional scorers. Eight loaded G64 [projection pairs](../../docs/prefill/project-cycle2/evidence/p-packed-32704-02/index.json) also retain the exact natural fresh streams and within-profile active digests on both stock and packed paths. Both still get A wrong. These are optimizer controls with their own schedule.

## What establishes shared recovery

`review(bank, root)` takes the trusted post-replay bank from ProjectOutcomes and a docs/prefill directory. The default root is the local docs/prefill. With no bank the result covers only the frozen public controls. To include available shared studies in standalone mode, pass the independently trusted digest of the reviewed catalog.

~~~sh
R=Research/ProjectSharedAttribution
python3 -I -B -S "$R/test_review.py" -v
python3 -I -B -S "$R/review.py"
python3 -I -B -S "$R/review.py" --catalog-sha256 "$CATALOG_PIN"
~~~

~~~python
import runpy
audit = runpy.run_path("Research/ProjectSharedAttribution/review.py")["review"](bank)
~~~

* `same_command_pairs` becomes available after a complete shared-k32 study. These comparisons pair all 14 [smoke](../../docs/prefill/project-cycle2/evidence/c-smoke-32704-01/index.json) commands by exact role order, prompts, trigger, switches and generation policy. Natural shared indices 8, 10, 11 and 13 exercise A donating to B. Index 8 cancels B, checks the unchanged live slots and retries. Indices 9 and 12 require a deferral and release before the private retry. Forced tails are integrity controls only. The two widths were run separately.
* `matched_field_changes` attaches the same per-request deltas only once every trajectory agrees with its own control. The private chat must agree through stop. Its K32 path also changes live prefill arithmetic. Active digests are comparable only within an equivalent profile and history. Retention costs and throughput need independent gates.
* `within_k32` requires the receiver study for B donating to A and both cancelled retries. A successful shared-packed supplement checks projection activity and equivalence in both directions. No matching reversed G64 case exists. `reversed_g64_pair` remains null.
* Missing studies yield null comparisons. Terminal failures keep their failed index, reason and pending positions in `sealed`. A successful partial prefix earns no decision. Different successful controls for the same study type are ambiguous. The pinned [SharedAnswers](../ProjectSharedAnswers/README.md) companion cross-checks the links, controls, active states and optimizer receipts. Its dependencies, the public projection package and the companion test fixture helper are needed for portable tests. The checker supplements the primary replays. It never authorizes a route.

## A stronger cancellation test

The four delivered IDs are identical across the two agents in each profile. They verify an aborted prefix but cannot identify who owned it. The wire's true slots, request order, prior committed state and retry evidence therefore matter. Even those do not reveal the aborted cache or show physical erasure.

`cancellation.k32` derives the first difference from the two observed prefixes. Both match canonical replies, their only distinct requested field is private, and the first 21 predictions agree. Delivery 22 is the first private digit. Since a decode consumes the previous prediction, **delivery 23** is the earliest boundary after that digit has fed back into generation. The logical active length then would be 32,704 + 23 − 1 = 32,726. Both stops are delivery 28. This bound concerns logical dependency, not observed allocation or speculative writes.

After fresh natural confirmation and a successful reversal, separately register the same two K32 directions with cancellation at 23. Reject a changed fresh prefix, an earlier stop, any extra callback, a receiver prefix matching the donor, a committed receiver before retry, a modified donor or private-chat digest, or a retry that differs in any ID or active row digest from its clean control. Check both independent 23-ID prefixes and the one-use grant. Keep the existing four-ID evidence. G64 A stops at 21, so there is no matched late G64 intervention. Repeated schedules on this project cannot estimate performance on new documents.
