# First visible digit timing check

Use [review.py](review.py) after the existing seal, plan, clock and job replay. A warm tail also needs its [eligibility link](../ProjectWarmEligibility/README.md). The function performs no file I/O. Supply the decoded plan, replay report with its original summary and runs, and ordered raw process records already verified by their hashes.

~~~python
import runpy
review = runpy.run_path("Research/ProjectVisibleCallback/review.py")["review"]
guard = review(plan, report, records)
~~~

For these fixed digit-leading replies, the synchronous observer marks visibility inside callback one. Every measured job must meet `callback_times_ns[0] <= visible_ns <= token_times_ns[1]`. Equal clock ticks are allowed. The old checks permitted visibility as late as the last callback. That could inflate the idle reference or loaded wait even with exact predictions and timing aggregates. The companion also checks the chat durations in the replay against the same raw instant. Warm `submit_ns` is an instant in the raw event and a duration in the replay. Sustained `visible_ns` is an instant in the raw job and a duration from the signal or direct submission in the replay.

* Both warmed screen sizes, all three warm tail profiles and the four-window 8K sustained protocol use pinned natural controls. The 32K A control remains incorrect. Only jobs with measured visibility are in scope. Preload and zero-output denial challenges have separate checks upstream.
* `visibility_valid` requires all expected callbacks. The planned four-callback cancellation in the sustained fault process is checked and tallied separately. It earns no success. A deferred window without a visibility observation blocks timing. Incomplete ordered prefixes show pending process indices and missing jobs. Wrong identities, command order or registration raise an error. Do not read unsealed studies to construct these inputs.
* Keep `original_target_met`, `original_functional_screen` and all original failures unchanged. **Withhold timing interpretation if the guard errors or latency_usable is false.** A correctly measured miss can still be interpreted as a miss. Passing adds no release eligibility or percentile authority. Warm screens and sustained windows remain descriptive. Only the full linked 100-pair tail can supply a matched timing decision.

Run the tests from the review root.

~~~sh
python3 -I -B -S Research/ProjectVisibleCallback/test_review.py -v
~~~

The two published warm screens pass 40/40 measured jobs each. On in-memory copies of 8K indices 00, 04 and 05, moving first visibility to the final callback added 228.60, 196.48 and 257.91 ms. The previous per-event verifier accepted all three perturbed clocks and this check rejected all three. Tail and sustained tests use synthetic clock fixtures only. No sampled timing, foreground answer or published study changed.
