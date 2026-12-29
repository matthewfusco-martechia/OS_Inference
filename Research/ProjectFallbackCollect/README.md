# Private cutover collector

This module can perform **one** externally authorized step of the [two-process empty-archive check](../ProjectFallbackAudit/README.md). It has no CLI, startup launch, task selection, build procedure or queue control. Its default is to refuse. No physical result or latency claim accompanies these sources.

## Offline tests

From the Concurrency checkout, use Python 3.10+ and the standard library.

```sh
python3 -I -B -S Research/ProjectFallbackCollect/test_collect.py -v
python3 -I -B -S Research/ProjectFallbackAudit/test_check.py -v
```

The first suite uses temporary test folders, synthetic process pipes, a simulated monotonic clock and private-registration stubs. The pinned, public v9 control IDs and digests are the only existing answers used. Starting a real subprocess in the fixture is an error. Tests cover withholding, changes of identity, roles and permissions, termination, late and interior observer failure, cleanup interference, swaps, power, load and memory limits, changed predictions and retained evidence. They cannot establish that a device or an external supervisor behaves as required.

## Restricted integration

Only the trusted queue owner may provide the following inputs. The owning wrapper must pin the checker and collector source before loading either one. Use the original exclusive lock, check its holder and require the existing build and model approvals. The supplied predicate must check the actual owner and safety conditions every time, including while the child is being admitted. The caller is responsible for the build receipt, immutable executable and checkpoint, stable host and queue identity, readiness policy and independent approval of each command. A Python function argument alone cannot convey an operating-system capability.

1. Use the audit API to produce the plan from the full registration, reviewed build receipt digest and SHA-256 of [collect.py](collect.py). Store canonical compact sorted JSON with a trailing LF under `plan.json`, mode 0600. Its newly created evidence directory must be owned, mode 0700, and otherwise empty. Retain the plan pin independently. Recheck source, dependency and binary provenance before each index.
2. Load the module with `runpy.run_path`. Use `replay(folder, pin)` for the next index. Keep each returned `terminal_sha256` separately. Compare it against a fresh replay before continuing or accepting the completed result. Index 0 is the audited fresh control. Only its valid terminal permits index 1, a restored request against a new, private, empty directory. Stop on any refusal, discrepancy, cancellation, exception or incomplete prior attempt.
3. The exact keyword-only interface is `collect(*, folder, plan, pin, registration, index, fixtures, probe, model, held, approved=False)`. The approved synthetic supervisor supplies literal `True` for that call only. The three queue flags `OS_CORE_QUEUE`, `OS_LOCAL_M5_QUEUE` and `OS_REQUIRE_POWER` must each equal `1`. The zero-argument `held()` must return literal `True` under the verified parent. It is called repeatedly. Keep any readiness requeue outside this component and before a durable start.
4. Supply absolute physical paths to the evidence folder, verified generated fixture root, serial executable named `project-probe` and checkpoint directory. Keep those paths and consumed files protected from modification by others. Individual checkpoint files follow the existing ten-input [registration](../../scripts/project/registration.py) policy. The collector checks this registration on both sides of the child and rehashes the binary before launch. It forwards a minimal offline environment. The second process alone receives exactly 32 transient bytes on stdin. An unexpected directory entry blocks cleanup and acceptance. No payloads, keys, stderr, user paths or prompts are recorded.
5. Treat either a non-passing result or a missing receipt as a hold. The one expected partial state after index 0 has `status="incomplete"` and `next_index=1`. After index 1 require `passed=True`, `status="verified"`, both accepted coverage reports and a matching independently held terminal digest. The module does not queue the second index.

## Coverage and failure handling

Both attempts require AC power and over 10 GiB free. Monitor both swap counters, including between these two attempts. Require two valid CPU idle readings and GPU busy at most 15% using the reviewed restore preflight. The fresh arm accepts only its first reading. The second arm permits up to three load observations before launching. External readiness requirements still apply. The time limit is 640 seconds. The [campaign observer](../../scripts/project/campaign.py) polls at 750 ms waits from spawn through exit, retaining aggregate footprint counters. The independent [process check](../../scripts/project/report.py) validates the resident estimate, clocks and coverage. Require at least two good readings, coverage during work, no gap over 1.5 seconds including the ends and strictly less than 12 GiB for the sampled estimate and reported MLX peak separately.

A single failed final observation can be retained only when the child has already exited successfully, its one complete response predates that miss, and exit is within 500 ms. The good-sample gap rule still applies. An interior miss, a second miss or any aborted process cannot qualify. This serial probe has no final hold handshake. The largest observed estimate is a sample, not proof that shorter peaks never occurred.

Each index exclusively creates and syncs `NN.started`, then `NN.json` containing the audit envelope, start digest and resource evidence. The second start binds the first terminal. Any orphan, damaged record, duplicate or extra file blocks replay and reuse. Keep the complete folder private for independent review. There is no repair or resume after an incomplete start. The raw process outcome can be successful while its predictions or state fail. Consult the combined verdict. The checks preceding any start, including explicit authorization and plan matching, can refuse without writing an attempt.

`rows(folder, pin)` returns the exact local envelopes for the frozen auditor. `replay(folder, pin)` and `collect(...)` return the audit summary, accepted resource summaries, a fixed guard failure code where available, and the digest of the last terminal. Only reviewed aggregate fields may leave the private evidence folder. The recorded approvals, input checks, device readings and folder observations depend on the trusted supervisor. This exercise cannot demonstrate a real cache hit, deletion, durability or general service admission.
