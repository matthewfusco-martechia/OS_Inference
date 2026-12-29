# One-check chat pilot receipt contract

**Read-only, no authorization.** This checks an isolated future experiment with the [service budget source](README.md). All historical failures stand. There is no new 32K device result.

Run this check from the repository root with Python 3.10 or later.

```sh
python3 -I -B -S Research/ServiceBudget/test_contract.py -v
```

The tests use the sealed public warm and veto records and fabricate new labels, clocks, command flags and allocator marks in memory. Small temporary **synthetic** packages inside this directory are removed on exit. No model, tokenizer, credentials, launcher or live capture is involved. For repeatability the tests use a fake executable digest, which must never be used by a supervisor.

## Coordinator interface

Load `check.py` with `runpy.run_path` or as a module. Keep the three identities (actual binary SHA, original plan SHA, terminal registry SHA) independently of the evidence folder.

1. `p = plan(binary)` binds the 44-file inventory, dry rendering, implementation digest, proven model/host inputs, previous controls, schedule and options. The revision field identifies the source inventory. The source is rendered in memory. `pin = sha(encode(p))` uses sorted compact JSON and one LF. Pin **before** the first start. A historical binary cannot substitute for the new source. The coordinator must verify the actual build inputs, exact new executable and all filesystem aliases.
2. `command(i)` returns `([interactive, label, mode, value], variant)` using strings. Supply the original fixture and 32704 before that tail. Use only the original isolated offline environment with `options(variant)` overlaid. Keep the externally verified lock, AC, quiet and swap checks and durable single-use starts. This module has no command executor.
3. Follow the [reviewed sender envelope](../../Review/Research/ProjectPathCheck/sender_study.py) and [held ACK sampler](../../Review/Research/ProjectPathCheck/receipt.py). Require an ordinary exit, exactly one event followed by ready, a retained sample and the original ACK. Normalize the event with the original `relative` helper. Use `normalize_marker(complete_stderr_bytes, spawn_monotonic_ns)` for the sole `PROJECT_SERVICE_BUDGET ` JSON line. Both origins must be identical. Only absolute timestamps end in `_ns` on native output. The outer item `arm` is baseline, moved or bounded. The inner marker carries that same `variant` and the native `arm` old or recheck. Require closed pipes and retain failures separately.
4. `verify_one(i, item, binary=binary, pin=pin)` checks the individual normalized record. Before each next start, authenticate the entire registered prefix externally, then call `review(items, binary=binary, pin=pin)` to check ordering, duplicate traces and gaps between swap counters. A single-row check cannot establish those. No attempt may be repeated or skipped. A valid late or deferred arrival stays in the paired record and loses opportunity credit.
5. On a failed guard, nonzero exit, orphan, cancellation or malformed record, stop at that index. Preserve its actual protected evidence and original start receipt. Pass only the valid prefix plus `terminal_failure={"index": len(items), "status": reason, "receipt_sha256": retained_receipt_hash}` to review and package. Reasons are preflight, launch, orphan, cancelled, interrupted, rejected or postflight. An external supervisor must authenticate that terminal receipt. No private logs appear in the package. A stopped report shows outstanding commands, includes no comparison and earns no credit. The failed attempt must never be passed as a successful row.
6. `package(items, binary=binary, pin=pin, terminal_failure=None)` returns a dictionary of canonical bytes without writing anything. Open prefixes cannot be sealed. Complete or stopped packages have plan, numbered successful envelopes, verified and registry JSON files, plus stop.json exactly when stopped. Externally protect `stamp = sha(files["registry.json"])`. `replay(folder, binary=binary, pin=pin, stamp=stamp)` requires a physical directory containing exactly those standalone files, authenticates the external identities, rebuilds the full result and compares bytes. The validated report is returned. Rewriting a summary and recomputing its self-hash cannot bypass recomputation.

## Frozen comparisons

Labels run from `service32-00` through `service32-23`. Within each block apply the indicated order to both contexts.

| Indices | Trigger on A | First context | Variant order |
|---|---:|---|---|
| 00–05 | 8 | Idle | baseline, moved, bounded |
| 06–11 | 16 | Loaded | baseline, moved, bounded |
| 12–17 | 16 | Idle | bounded, moved, baseline |
| 18–23 | 8 | Loaded | bounded, moved, baseline |

The pilot retains the original verified warm decoder, grant refusal, private reset, full ID lists, natural stops, active state, KV charges, deadlines, both first-digit clocks and native progress. It reuses the unaltered veto checker on baseline and all B commands. The moved A proof derives the exact sequence independently. The first seed still uses the original hint. Every subsequent initial attempt on depth one has exactly one precommit hint. The single abandoned encoding must correspond to the observed interruption with the right ordinal and no submission or cursor advance. The resumed two-deep ring starts with that same ordinal and no extra hint. Each decoder's count must match its delivered ordinals. The four elements in `timing.queue_parts_ns` are submission to receipt, receipt to detection, detection to drain, and drain to claim. Foreground work starts at claim.

Only a joined producer with a served, nested A chat and actual resume can expose B's limit window. Require all six ordered marks around B, including checks between the existing polls 30/31 and 39/40. The bounded limit is the lower of the prior value and 192 MiB and must return to the original value. Cached bytes can transiently exceed that limit. Unchanged lower limits, failed joins or incomparable original limits cannot demonstrate a cap effect. No allocator value authorizes KV reuse or overrides the original protected reserve.

The checks retain the strict <12 GiB limits, exact held coverage, zero swaps including gaps, no missed observations and four separate high-water comparisons on both idle and loaded. All three comparisons must respect 3% per-pair background and completion limits and 1% idle mean limits. Against baseline, both moved and bounded require at least three genuine precommit wins spanning both orders and triggers, at most 20 ms queue on each trial and at least 20 ms mean savings on queue and both user waits. A bounded memory win requires lower loaded sampled maxima in both orders versus both other variants. Any rise in any registered maximum blocks the combined diagnostic. The 24 processes would cover 756 delivered IDs, 168 separate preload IDs and 48 active histories. Even perfect identity matching preserves 12 wrong A answers, 36 correct jobs, no p95 inference and no release or advancement.

## Remaining prerequisites

The first check after prerequisite validation is one supervised **00 baseline idle** after source, build, compiler, authorization and native negative checks. It tests transport, clock origin, held coverage and no receiver marks. Treat a failed or abandoned start as terminal. One complete six-process block is the smallest comparison that also touches B and restoration. Only all four blocks support the descriptive checks.

The offline replay cannot prove the binary was used, infer a true producer join from time, verify ARC/Metal lifetime or prove the allocator obeyed a setting. Native tests must cover stale grants, cancellation and failed consumer before and after drain, failed B and unwinding restoration, no second claim or write, late arrivals, the original unqueued command status, actual runtime peaks and exact hardware response parity. The setter requires exclusive use in a fresh single-reader process. A new all-correct profile and independent matched tails would still be necessary.
