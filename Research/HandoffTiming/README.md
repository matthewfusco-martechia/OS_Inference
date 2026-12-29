# First K32 scheduler decision

[check.py](check.py) asks whether a sealed [LongHandoff](../../Review/Research/ProjectLongHandoff/README.md) service caught **all four** intended chat receipts while the next agent prediction was still being encoded. A clean result supports a controlled scheduler comparison only. Four windows cannot establish a p95, a causal speedup or launch eligibility.

## Why check the scheduler first

In the published [100-pair G64 audit](../../Review/Research/ProjectWarmQueueAudit/README.md), scheduled and submitted 32K first-visible p95s were 287.179 and 287.169 ms against 235.135 ms idle. Both missed the 258.649 ms cutoff. Mean sender delay was 0.009 ms. In all 100 busy runs the receipt preceded the next agent callback, but detection came one prediction late. Mean receipt-to-callback was 44.466 ms of the 50.002 ms queue. Private service averaged 234.300 ms busy and 237.541 ms idle. A repeated its wrong answer throughout.

The [G64 precommit screen](../../Review/Research/ProjectPathCheck/VETO.md) caught four uncommitted steps and cut the mean queue from 49.65 to 4.24 ms. It failed the memory comparison and preserved A's error. Those observations motivate testing the existing depth-one recheck under K32/V64. They supply no K32 timings.

## Reproduce

Run from the checkout root with Python 3.10+. The tests use synthetic K32 windows derived from the public 8K fixture. They block subprocesses, exercise the original validator and need no model, tokenizer or new receipts. The test seal lives in an automatically removed temporary directory here. `diagnose(plan, records, report)` always returns `unverified` on valid input, even with four simulated successes.

```sh
python3 -I -B -S Research/HandoffTiming/test_check.py -v
```

For an actual decision use only complete, externally sealed data directories and separately trusted plan and registry SHA-256 values. Use the original offline Python with `tokenizers==0.22.2` and the registered tokenizer. Supply absolute physical paths. No live panel was used to set these checks.

```sh
"$PYTHON" -I -B Research/HandoffTiming/check.py \
  --receipt "$HANDOFF" "$HANDOFF_PLAN" "$HANDOFF_SEAL" \
  --control "$WARM_CONTROL" "$CONTROL_PLAN" "$CONTROL_SEAL" \
  --screen "$WARM_SCREEN" "$SCREEN_PLAN" "$SCREEN_SEAL" \
  --tokenizer "$TOKENIZER"
```

The equivalent API is `review(receipt, *, tokenizer, control, screen, receiver=None, g64=None)`. Each receipt, including optional `g64`, is a triple in the order above. Add `--g64 DIR PLAN SEAL` exactly when the registration links a separate SustainedLong G64 result. Preserve its four incorrect attempts. Investigate any common protocol failure before proceeding. This checker cannot discover unreported results. Report later G64 evidence independently. Optional `--receiver` takes an exact copy of the published Receiver **package**, including its index.

The checker pins [ReceiverInputs](../ReceiverInputs/check.py) and [LongHandoff](../../Review/Research/ProjectLongHandoff/study.py), verifies file inventories and repeats the original linked replay. It requires SharedKeys, both Receiver directions, the 8K sustained control, the G64 warm references, WarmKeys' cancellation control and its same-binary 16-command screen, including the independent quality check. LongHandoff must have its own binary. No code comes from evidence folders. No executable, dispatch authority or physical release claim is verified here.

## Hold conditions

* Replay the cancellation, idle and loaded commands in order. Require separate preload resets, foreign-owner and replay refusals, no chat prefix reuse, correct generations and actual committed and retired state digests. The second cancellation-arm chat must end after four callbacks with no publication. Require fresh grants thereafter, all eight agents producing more than a final stop after resume, exact natural stops and zero deferrals. The success case has 19 correct completions in 20 attempts, 305 callbacks including the cancellation, plus 21 preload callbacks. Failed work remains in the original cost totals.
* Match busy A, B, A replacement, B replacement to idle **by window index**. Trigger at callback 8, 16, 16, 8 respectively. Require a rechecked, unsubmitted depth-one attempt at that exact ordinal, receipt in the inclusive host interval from attempt to end of encoding, one discard, request and drain at the same ordinal, private return and continued native delivery. Report `no_trigger_encoding`, `before_encoding`, `during_encoding` or `after_encoding`. A hint outside the interval can serve correctly without demonstrating this opportunity. The clocks do not locate a GPU commit.
* Use integer nanoseconds. For each pair require submission to pickup ≤20 ms and **both** signal-to-visible and submission-to-visible ≤1.10 times that idle submission-to-visible duration. The endpoint is the original verified first visible digit. Submission to pickup includes receipt, request, drain and claim. Pickup to visible is private service. Only the scheduled clock adds sender latency. Do not drop a slow window. Agent elapsed times include B waiting behind A. Use the whole loaded service interval for throughput, since agent intervals overlap.
* Retain the 2,560 MiB KV cap. Charge the 30,720-row backing for 30,660 shared rows, each 2,560-row private tail, replacement overlap and the 2,560-row foreground reserve (118.75 MiB at 48,640 bytes/row). Nested chat charges the paused allocation and its own 512 rows. Peak required KV is 1,900 MiB. Final retained storage is 35,840 rows for 34,802 active rows. Require each sampled, lifetime and MLX peak individually below 12 GiB, zero missed polls and zero within-process swapouts. Report any between-process swap counter change separately and hold this comparison without rewriting the original score. None of these tests proves that old physical allocations have drained.

Exit 2 rejects incomplete or invalid evidence. Exit 1 reports a replayed hold. Exit 0 reports `compare_scheduler` only. The original scores stand. All paths keep launch, timing qualification, release and paired-tail flags false.

## What a crossover would establish

This first panel has one loaded policy. Idle and G64 cannot stand in for an ordinary K32 scheduler. A subsequent **separately registered** comparison could keep the same binary, four direct controls and cancellation preflight, then use ordinary/recheck/recheck/ordinary in one loaded process and the inverse in another. Match by slot, trigger and replacement. Keep the producer, arrival signal and checks identical. No sleeps, notification changes or retries. Require all four rechecks to meet the checks above and save at least 30 ms on average on each user clock versus matched ordinary windows. Late receipts or unchanged private-service delays remain visible even on a hold.

For promotion require a homogeneous comparison as well. Mixed orders cannot isolate lifetime maxima or total background cost by policy. Require no increase in individual memory maxima and at most 3% slowdown in each agent's enqueue-to-return, last delivery and full service horizon including grants, retirement and audits. Preserve exact safety and cancellation controls. A separate registered 100-pair study would still be required for the two nearest-rank p95 comparisons. Identical synthetic prompts cannot establish isolation for arbitrary private edits.
