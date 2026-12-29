# What did the correct replies cost?

[The native timing study](../../Review/docs/prefill/project-cycle2/evidence/widths-01/verified.json) ran the same eight known requests through G64 and K32/V64 at 32,704 prepared tokens on an M5 Pro. Both scheduled 64 predictions with zero prompt reuse. The experiment kept the original grading rules. Changing the key group size recovered three exact stopped answers. One field in the archive logbook still failed. Several requests share text.

| Profile | Correct fields | Correct replies | Failed replies | All process seconds | Seconds spent on failures | Correct per process minute | Peak sample |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| G64 | 28/48 | 4 | 4 | 419.14 | 194.74 | 0.573 | 10.948 GiB |
| K32/V64 | 47/48 | 7 | 1 | 414.85 | 47.58 | 1.012 | 11.064 GiB |

**What the rate measures.** Divide 60 times the number of correct stopped replies by the sum of process times for all eight requests, including every error and any predictions forced after stop. The separate through-ID-64 rate uses the sum of first-token time plus 63 decode intervals per request. Both exclude time spent waiting in the shared queue. These ratios describe this serial test. They cannot predict interactive throughput, multi-agent performance or latency to a correct natural answer.

K32 used 82.5 MiB more KV allocation. Both profiles stayed below the 12 GiB sampled ceiling. Two G64 polls coincided with confirmed process exits. Sampled peaks cannot bound memory between observations.

## Why the reader stays unchanged

* The mean first-token change was −0.472 s. The four G64-first requests averaged **+0.587 s** and the other four averaged −1.530 s. Omitting chat reversed the pooled change to +0.030 s. Launch order and prompt differ together.
* The time through prediction 64 also increased in the G64-first subset. The registered rule requires both clocks to hold for the full set, each order and every one-request omission. The measured result fails that rule.
* Correct replies per process minute increased in both ordering groups and every one-request omission. That secondary finding leaves the original decision unchanged. The field gains and losses are matched within each case. There were 19 gains and zero losses in this set.
* Each profile reproduced all of its own earlier predictions. The profiles can give different answers. These data establish neither active-state equality nor release readiness. No new prompts were opened.

## Independent accounting

Run after the standard [snapshot replay](../../Review/README.md). This postprocessor authenticates the exact index and its report, checks the original 16-attempt chain, input and output identities, clock consistency, coverage, memory gate and original timing decision. It consumes the original scores and does not rescore outputs.

```sh
cd Research/WidthWork
python3 -I -B -S test_account.py
python3 -I -B -S account.py | shasum -a 256
```

The expected report digest is `0e02275ff029f6029279d5ae553474951433709f40a4c742be9caacf23a0293a`. This code has no model, launch or selection interface.
