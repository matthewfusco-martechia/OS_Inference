# Prompt and generation performance

[Packed projection probe](../Research/ProjectPacked/README.md) · [First-read comparison](../Review/docs/prefill/project-cycle2/evidence/ac-02/summary.json) · [Attention budget](../Review/Research/ProjectAttentionBudget/README.md)

The prepared first prediction fell from 10.320 to 8.255 seconds at 8K and from 54.256 to 45.091 seconds at 32K. The 1,024 timed predictions and four active-history audits matched. The sampled 32K peak reached 10.95 GiB.

The [shuffle experiment](../Review/Research/ProjectShuffledMerge/README.md) saved 117.04 microseconds per 40-dispatch batch on synthetic BF16 inputs. This qualifies the kernel for a separate decoder comparison. Only full first-read measurements count toward the 60% goal.
