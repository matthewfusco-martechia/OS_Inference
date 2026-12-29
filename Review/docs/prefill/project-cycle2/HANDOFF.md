# OS Inference milestone handoff

Use [OS_Inference](https://github.com/matthewfusco-martechia/OS_Inference) for reviewed source, decisions and reproducible research. Keep the application's macOS interface in its separate development workflow. In-flight device tests own their input files until their last verification completes.

## What to resume

Use the [approved roadmap and scorecard](ROADMAP.md). Work on hardware-adaptive selection and memory admission together next. Keep the three parallel efforts focused on first reads, concurrency and retrieval quality. Check 8,192 and 32,704 fresh IDs separately at zero reuse against same-device, same-power controls. Preserve the 60% target, every original score, fallback checks, the isolation and cancellation gates, and the protected confirmation set.

At each handoff list the tested device and build, active queue owner, unfinished registrations, first failure, latest validated branch and commit links, commands or evidence for replay, changes still local and the next gate. Keep correct-answer latency, work per minute, chat tails and energy separate from first-token improvements. Record missing competitor measurements and configuration differences explicitly.

The [first native dispatch replay](../../../Research/ProjectAdaptiveDispatch/README.md) covers the archived M5 Pro AC routes on four specific prepared inputs. It uses synthetic resource certificates. Keep live selection disabled. The [memory audit](../../../Research/ProjectAdmissionMetrics/README.md) identifies the missing admission data. Next, observe live accounting without changing the scheduler, then verify the real executed path and exact results. Keep fallback, cache capacity, software identity and both power sources separate.

## Where a milestone goes

| Branch | Work |
| --- | --- |
| `research/performance` | Matrix and attention kernels, prompt processing, generation speed and fallback comparisons |
| `research/concurrency` | Shared histories, memory budgets, request isolation, scheduling and cancellation |
| `research/intelligence` | Retrieval, model and cache precision, scoring and independent correctness checks |
| `development` | Validated, compatible work from the three research branches |
| `main` | Stable releases only. Never push or merge milestones directly here. |

## Closing a milestone

1. Record the frozen input, hypothesis, gate, results, first failure and next decision. Keep rejected and interrupted runs separate from successful timings. A failed experiment can be a completed milestone.
2. Commit scoped code, tests and reviewed evidence. Check remote branch heads and the latest `Review/README.md` before porting anything. The original research checkout has independent Git history. Use an isolated publication checkout based on the current remote tips. Apply only reviewed deltas. Never attach private ancestry.
3. Verify replay, source tests, links, file inventory, redaction and digests. Keep credentials, device identifiers, model files, private histories, sensitive captures, compiled products and temporary logs out of the repository. The public examples use synthetic data.
4. Push the completed change to its research branch. Keep native changes on the appropriate branch. Shared offline evidence can retain a common history beneath `Review/`. Integrate compatible work into `development` after verification. Leave experiments off by default. Passing a replay does not establish hardware acceptance of the integrated engine.
5. Check the full remote commit ID for each updated branch and confirm the stable branch stayed unchanged. Never force-push. If another contributor moved a branch, reconcile their work in the isolated checkout and repeat the checks. Include the branch, commit link, tests, limitations and any unpushed work or blocker in the milestone update.

Use one exclusive benchmark queue per device. Preserve a process that already holds the lock. Require the original hardware, checkpoint, power, memory, storage and sampling controls. Leave reserved evaluation inputs untouched until all eligibility rules pass. Keep the standard engine and MLX fallback available.
