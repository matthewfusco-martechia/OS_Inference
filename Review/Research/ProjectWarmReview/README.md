# Reading a completed warm chat panel

[review.py](review.py) is a read-only companion to [ProjectWarmEligibility](../ProjectWarmEligibility/README.md).
It requires both externally pinned seals, the selected stage and the registered
tokenizer. It first checks the exact file sets and replays the linked 16-process
screen and 200-process tail. It then reads the same hash-bound events and verifies
their clocks, scores and nearest-rank results against the frozen report.
No unfinished study is accepted.

From the project-cycle2 root, use the same Python and local tokenizer as eligibility replay.
SCREEN and TAIL are the sealed data directories. STAGE is prompt or generation.

~~~bash
"$PY" -I -B Research/ProjectWarmReview/review.py "$SCREEN" "$TAIL" \
  --tokenizer "$T" --stage "$STAGE" --screen-pin "$SP" --screen-stamp "$SS" \
  --tail-pin "$TP" --tail-stamp "$TS"
~~~

The exit status is 0 for a met timing target, 1 for a measured miss and 2 for
invalid evidence. Both measured outcomes print JSON. Add --include-pairs for
zero-based pair and process indices plus nanosecond durations for all 100 pairs.
Use the same arguments from Python.

~~~python
import runpy
review = runpy.run_path("Research/ProjectWarmReview/review.py")["review"]
result = review(screen, tail, tokenizer=T, stage="generation",
                screen_pin=SP, screen_stamp=SS, tail_pin=TP, tail_stamp=TS,
                include_pairs=True)
~~~

**The linked target_met remains authoritative.** Both busy/idle p95 ratios
must be at most 1.10 with all frozen evidence and service-window conditions met.
For each arm the p95 is observation 95 of 100 after sorting. The difference of
the two arm p95s can differ from the p95 of signed within-pair differences.
The latter is descriptive. No samples are trimmed or retried.

## Reading the output

* **paired_components_ms** compares idle and busy durations and busy minus
  matched idle. Submission runs from deadline or producer signal to actual
  enqueue and is zero for direct chat. Queue runs from enqueue to chat begin,
  including any deferred wait. Service runs from begin to first visible text.
  Intended wait includes all three. Submitted wait includes queue and service.
  The raw event's submit_ns is a timestamp. The replay row's submit_ns is a
  duration. The row's service_ns spans **all** jobs from clock_ns to end_ns.
* **tail** identifies the largest component on each slow busy observation
  and the largest positive contributor to its excess over its own idle partner.
  If the overall excess is nonpositive the label is no_excess. Equal leaders
  receive tie. Counts include every tie at the cutoff. The six displayed
  positions use pair number to order equal waits. Never add marginal p95s.
* **busy_detail** splits queue at the original receipt and service at the first
  delivered ID and first callback. **request_detail** covers only records with
  a native interruption request. Its drain interval starts at detection.
  These are host clocks and do not identify GPU execution cost.
* **by_order** compares the two 50-pair orders. Prompt deadlines differ by
  14 ms on average between orders. Generation also reports signal ordinals
  8 and 16 separately. **delete_ten_ratio_range** omits one consecutive
  ten-pair block at a time. These repeated synthetic trials cannot establish
  a causal order effect or characterize independent users.
* **work** reports chat, A and B separately using the original answer scores.
  Rates share each panel's total clock-to-end time so interrupted jobs do not
  count the same second twice. Warmup, process setup and final audits fall outside
  that clock. Delivered IDs include stops. The separate non-stop count excludes
  them. Matching a known incorrect 32K A response still scores zero for that job.
  A met timing target alone never establishes release quality.

The [CPU fixtures](test_review.py) include a boundary ratio of exactly 1.10,
cutoff ties, signed paired changes, swapped clock meanings and all three
possible registered tail profiles. They use synthetic times and published
numeric answer controls in temporary folders without the tokenizer or a model.

~~~bash
python3 -I -B -S Research/ProjectWarmReview/test_review.py -v
~~~
