# Resource evidence for one supervised attempt

The existing K16 stock stop stays a **resource hold with unresolved cause**. Its
single code cannot distinguish time, power or swaps. This optional host
observer can preserve that distinction on a **separately authorized future
index**. It cannot reopen a stopped study, authorize a retry, promote a
result, or certify that a device was safe. The original runner, child,
score, registration, receipts and release policy stay unchanged.

## CPU check

From the Performance checkout, with Python 3.11+ and the standard library

~~~sh
python3 -I -B -S Research/ResourceEvidence/test_observer.py -v
~~~

Fixtures pass the same synthetic request through the original and observed
loops. They check byte identity of the parent files and equality of clock,
counter, launch, kill and wait calls. All those calls use fakes. The suite
also checks interrupted cleanup, mixed failures, exit-only polls, torn records,
digest substitution and one-use storage. It opens no model, tokenizer,
original job directory or hardware interface.

## What gets observed

[RecallTrial](../../Review/Research/ProjectRecallTrial/study.py) inherits
[LayerHistory](../../Review/Research/ProjectLayerHistory/study.py)'s 12 GiB
sample stop, the [ListOrder transaction](../../Review/Research/ProjectListOrder/study.py)
and the [G32 collector](../../Review/Research/ProjectG32Check/g32.py#L378).
[observer.py](observer.py) pins these four source files from `48f136b` and
uses private function namespaces. The parent still verifies its dependencies,
jobs, queue flags, pressure, binary, checkpoint, attempts and outputs. Its
regular replay and sealing procedure remain mandatory.

* After an expired 0.75 s wait the collector requires elapsed time **below**
  360 s, then an unchanged swap-out counter, then AC power. Each failed
  predicate skips all later reads. `guard_trigger` identifies that first
  violation. A timeout says nothing about concurrent power or swap activity.
  A decrease is a counter mismatch, not evidence of new swap-outs.
* Both preflight and normal postflight obtain *both* counters. Preserve
  every observed change, even if one is already fatal. Final validation
  permits elapsed time **up to** 360 s. These reads are sequential and
  system-wide. They neither establish simultaneity nor attribute a change
  to the child. A normal final counter read follows the second attestation.
* A poll stores `[elapsed_s, swap_delta_pages, on_ac, sample_status,
  sample_or_miss_s, observed_exit]`. The preflight delta uses the first
  counter read. All later deltas use the post-attestation baseline. A null
  means no reading. A sensor exception, footprint timeout and sampled
  resident stop are distinct. An exit-only failed sample still needs the
  [parent exit check](../../Review/scripts/project/kv_quality.py#L200)
  and full replay, including the output, timing, two samples, 1.5 s coverage
  limit and final miss less than 0.5 s before return. A gap over the
  observed prefix cannot establish coverage through a missing endpoint.
* `kill_call=returned` describes the call. The child can already have exited.
  Only a recorded child return code supports `reap_observed`. A truncated
  observer cannot confirm cleanup. Keep the outer supervisor's exit and
  reap checks and the exclusive lock until independently resolved.

The observer stores relative values in RAM during the measured interval.
It adds no independent poll, wait, clock read or file write there. Python
wrapping has nonzero overhead. Keep this diagnostic separate from performance
comparisons. The sidecar contains no command, PID, paths, model contents,
input or answer, wall timestamps, global counter baselines or exception text.

## Coordinator integration

Use only for a new authorized diagnostic under the **existing** exclusive
queue and its normal watchdog. Pre-register the observer digest, exact
parent plan digest, single index and post-reap choice independently. Have
the trusted coordinator verify that registration *before* loading code.
Use a new absolute file in a separate canonical owner-only directory outside
all study and build trees. An existing sidecar is refused. No second lock or
additional job is created.

Inside that coordinator, preserve the usual interpreter and `run` arguments
in `sys.argv[1:]` (`run DATA --pin PIN --index I --cli CLI`). Instead of the
ordinary main call, invoke the following **once**, after the usual outer
checks. Retain the existing nonzero exit behavior.

~~~python
from hashlib import sha256
from pathlib import Path
import runpy

source = Path("Research/ResourceEvidence/observer.py").resolve()
if sha256(source.read_bytes()).hexdigest() != registered_observer_sha:
    raise ValueError("observer changed")
api = runpy.run_path(str(source))
api["wrap_main"](sidecar, registered_plan_sha, registered_index)
~~~

This calls the pinned main with its existing CLI parser, signal handlers
and checks. The observer does not acquire the lock or set queue flags.
An optional fourth argument is a tuple of coordinator-supplied, bounded
callbacks `(monotonic_seconds, swapouts_pages, power_string)` using the
same clocks, units and power labels as the parent. Omit it unless those
callbacks are already available under the outer deadline. Only on a
returned terminal resource, resident, sample or exit failure with confirmed
cleanup does it take one later pair, **after** the collector returns. The
reported window is `[start_s, swap_delta_pages, on_ac, end_s]` relative
to the original start. These observations can reveal additional conditions
at review time. They cannot fill missing predicates at the abort. No
follow-up read can delay kill or reap. Record failures of this extra check
and all outer costs separately.

## Independent sidecar replay

Retain the SHA-256 of the exact sidecar outside the file. The header and
entry marker are synchronized before the inner capture. The terminal line
is synchronized after return or unwind. Losing the process can leave only
the header or a partial line. Never infer a launch, guard pass or successful
reap from that prefix. A missing header cannot be matched.

~~~sh
python3 -I -B -S Research/ResourceEvidence/observer.py "$SIDE" \
  --pin "$PIN" --index "$I" --sha "$SIDE_SHA" --evidence "$EVIDENCE"
~~~

Use the authenticated parent's evidence digest for that exact prefix.
Add `--post-reap` only when preregistered. The raw API is
`replay(raw_bytes, plan_sha, index, sidecar_sha, evidence=parent_sha, post_reap=False)`.
The helper rejects changed bindings and malformed terminal lines. A
truncated file or unresolved parent has no linked outcome and can be
inspected without `--evidence`. A successful *diagnostic parse* can report
a failure. Always inspect `status`, `parent`, `findings`, `unknown` and
the separate `after_reap_only` list within `observations` when present.
The parent remains the sole authority for the original failure codes.
External digest custody and the supervisor are necessary for provenance.
