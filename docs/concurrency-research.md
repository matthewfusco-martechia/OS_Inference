# Shared histories and interruptible chat

[Combined pilot](../Review/Research/ProjectCombinedCheck/README.md) · [Admission accounting](../Review/Research/ProjectAdmissionReview/README.md) · [Latency analysis](../Review/Research/ProjectWarmReview/README.md)

One 8K synthetic workload shared 6,144 public tokens. Retained history fell from 787.5 to 517.5 MiB. With foreground priority the last output arrived in 14.57 seconds versus 20.82 seconds serially. All three replies were correct.

At 32K, two independent histories exceeded the cache budget and one agent returned an incorrect reference answer. Keep the two-agent limit and measure admission, failures and delayed work explicitly. The pilot cannot establish tail latency. Require 100 matched busy and idle arrivals per condition before judging the 1.10× p95 target.
