# Shared histories and interruptible chat

[Combined pilot](../Review/Research/ProjectCombinedCheck/README.md) · [Admission accounting](../Review/Research/ProjectAdmissionReview/README.md) · [Latency analysis](../Review/Research/ProjectWarmReview/README.md)

One 8K synthetic workload shared 6,144 public tokens. Retained history fell from 787.5 to 517.5 MiB. With foreground priority the last output arrived in 14.57 seconds versus 20.82 seconds serially. All three replies were correct.

At 32K, two independent histories exceeded the cache budget and one agent returned an incorrect reference answer. Keep the two-agent limit and measure admission, failures and delayed work explicitly. The pilot cannot establish tail latency. Require 100 matched busy and idle arrivals per condition before judging the 1.10× p95 target.

## Interrupted 8K comparison

The [extended screen](../Review/Research/ProjectCombinedStop/README.md) stopped on a system swap-out change during launch 36 of 42. Ten fresh controls and 25 loaded sessions had finished. The original verifier reproduced 85 correct answers and matched all 1,575 delivered IDs and 75 active states from the loaded sessions to the controls. The 36th process has only a start marker. The whole attempt is excluded from timing and release decisions. Any new screen starts with all controls.
