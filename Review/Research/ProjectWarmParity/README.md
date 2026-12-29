# Did a warmed interruption reach a private digit?

A 32K warm chat can interrupt the same **ordinal** in two different answer fields. The public [G64 warm screen](../../docs/prefill/project-cycle2/evidence/w-screen-32704-01/index.json) kept A's incorrect reply in every loaded run. The [K32 natural controls](../../docs/prefill/project-cycle2/evidence/sharedk32-32704-01/index.json) restored its missing early and middle codes. B and the separate chat remained correct. This is one project and three questions.

| A's delivery, counting from one | G64 | K32 |
| --- | ---: | ---: |
| First difference from B | 5 | 22 |
| First digit of A's actual private code | 15 | 22 |
| First delivery after that digit feeds back | 16 | 23 |
| Stop | 21 | 28 |
| IDs still to deliver at signal 8, including stop | 13 | 20 |
| IDs still to deliver at signal 16, including stop | 5 | 12 |

The G64 difference at delivery 5 is a wrong public code. Its final private code is present one slot early. K32 A and B give the same first 21 predictions even though their private **input** histories differ. Their first differing **output** is also their first private digit. A matching prefix alone cannot authenticate ownership.

The eight G64 generation arrivals all led to real A continuations. Four occurred after private feedback, two per ring. At signal 16 the depth-one runs drained at 17 and the depth-two runs at 18. That left four and three A IDs respectively, including the stop. The four prompt arrivals and four idle processes are separate. G64 got 28/40 repeated service turns correct. Its timing evidence cannot qualify K32. Even the 8 and 16 signals correspond to different generated contexts. A successful K32 screen would still need a separate powered trial for a tail claim.

## Run offline

Use Python 3.11+ from the repository root. With no additional inputs this reads only [WarmAnswers](../ProjectWarmAnswers/README.md) and its pinned public dependencies. K32 service and cancellation results stay null. The synthetic tests additionally reuse the public WarmKeys and WarmEligibility fixture helpers. They need no installed tokenizer or device.

```sh
R=Research/ProjectWarmParity
python3 -I -B -S "$R/review.py"
python3 -I -B -S "$R/test_review.py" -v
```

After a complete [WarmKeys](../ProjectWarmKeys/README.md) primary replay, pass the externally pinned sealed contract. Add the sealed warm screen when available. Do not point these at unfinished work.

```sh
python3 -I -B -S "$R/review.py" --control "$CDIR" "$CPIN" "$CSTAMP" \
    --screen "$SDIR" "$SPIN" "$SSTAMP"
```

The callable is `review(root=docs_prefill, *, control=None, screen=None)` with one `(data_directory, plan_sha256, registry_sha256)` triple per optional input. A screen requires its own preflight. The main replay owns executable provenance, resource checks, prompt authorizations, receiver ancestry and original scoring. This supplement cross-checks profile-bound answers and committed slots, retains late arrivals, and reconciles signal, request, drain, nested service, resumed callbacks and actual per-segment decoder counts. It excludes speculative post-stop submissions. The feedback boundary is logical. The aborted mapping and physical erasure are unobserved.

## What would settle the remaining questions?

* Check `k32.after_private_feedback_by_ring` first. A delayed sender might reach later IDs than the scheduled signal. If a ring lacks coverage, add one separately registered warm K32 generation case for that ring at A delivery 23. Require actual pickup after 23–27 deliveries, at least one resumed A delivery, and all three original natural replies and final active digests. A late fallback cannot count. This is a functional check only.
* The same-binary preflight checks B's four-ID cancellation, unchanged committed A and chat, then B's clean retry. The [late receiver design](../ProjectLateReceiver/README.md) addresses private feedback at 23 in both directions using a separate Combined contract. Neither establishes cancellation of the independently submitted warm chat.
* Warmup resets and verifies zero retained KV, then repeats exactly the same chat. For a stronger claim about stale private data, a separate warm control would preload a distinct, independently authorized 160-ID prompt with an early difference and common suffix. Cancel the replacement through its real receipt while A is paused. Require no committed cancelled ticket, unchanged surrounding branches, and a clean separately authorized completion matching its own control. Do not interpret the two 128-ID [8K controls](../ProjectDistinctChatCheck/README.md) as that 32K experiment.
