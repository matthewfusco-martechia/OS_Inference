# Shared histories and interruptible chat

[Combined pilot](../Review/Research/ProjectCombinedCheck/README.md) · [Admission accounting](../Review/Research/ProjectAdmissionReview/README.md) · [Latency analysis](../Review/Research/ProjectWarmReview/README.md)

One 8K synthetic workload shared 6,144 public tokens. Retained history fell from 787.5 to 517.5 MiB. With foreground priority the last output arrived in 14.57 seconds versus 20.82 seconds serially. All three replies were correct.

At 32K, two independent histories exceeded the cache budget and one agent returned an incorrect reference answer. Keep the two-agent limit and measure admission, failures and delayed work explicitly. The pilot cannot establish tail latency. Require 100 matched busy and idle arrivals per condition before judging the 1.10× p95 target.

## Interrupted 8K comparison

The [extended screen](../Review/Research/ProjectCombinedStop/README.md) stopped on a system swap-out change during launch 36 of 42. Ten fresh controls and 25 loaded sessions had finished. The original verifier reproduced 85 correct answers and matched all 1,575 delivered IDs and 75 active states from the loaded sessions to the controls. The 36th process has only a start marker. The whole attempt is excluded from timing and release decisions. Any new screen starts with all controls.

## Who waits under a different order?

In the [32K planning exercise](../Review/Research/ProjectCompatibleOrder/README.md), the native C++ admission code and Python ledger agreed on 1,024 simulated pairs. On the two recorded 32K layouts, planned deferrals dropped from six to three and five to three. Keeping arrival order at 8K was the right choice for this policy. Deferrals can move to different requests. A previously admitted ticket would wait in 29 of 32 tested orderings in the ticket layout and 12 of 32 with notes.

The [opt-in Swift operation](../Review/Research/ProjectBackgroundRelease/README.md) requires explicit host approval and rejects stale state. With simulated contents it preserved private chat while releasing the background agents and mapping. The original entry checks also reject use on a bound live inbox. The combined reader passed full type checking both ways. Model state and user-visible delay remain open. Keep both changes experimental. The [preflight](../Review/Research/ProjectStableScreen/README.md) protects the fresh 8K screen without changing its scoring.
