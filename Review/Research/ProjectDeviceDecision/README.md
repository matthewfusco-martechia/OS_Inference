# Can a faster trial support this particular request?

**Keep the existing reader policy.** Three faster historical comparisons survive the same-profile timing check. None satisfies the full quality, same-request state, verified memory and deployment gates. This offline tool can identify a historical comparator for planning. It never issues a launch, grant, route switch or reservation.

[RouteRegret](../ProjectRouteRegret/README.md) already examined blind AC-02 ranking. The missing decision here is **whether a second result can supply a first result's missing evidence**. The answer depends on the exact attempt, arithmetic, pitch, scope and denominator. The [frozen register](pins.json) binds 15 selected [catalog rows](../../docs/prefill/project-cycle2/catalog.json) and the corresponding public summary SHA-256 values. A new attempt on any pinned plan forces review. Unrelated additions are allowed.

## Findings

| Same-profile pair | Mean first ID, control → alternative | Matched timed streams | Strict replies per arm | Separate state pairs |
| --- | ---: | ---: | ---: | ---: |
| [G64 8,192](../../docs/prefill/project-cycle2/evidence/ac-02/summary.json), ref → m5extended | 10.320 → 8.255 s | 4/4 | 2/4 | 1 |
| [G64 32,704](../../docs/prefill/project-cycle2/evidence/ac-02/summary.json), ref → m5attnl | 54.256 → 45.091 s | 4/4 | 0/4 | 1 |
| [K32/V64 32,704](../../docs/prefill/project-cycle2/evidence/fast-k32-02/summary.json), reference → native | 50.534 → 45.381 s | 4/4 | 3/4 | 4 |

The two G64 documents repeat twice. Across four observations their field scores are 30/32 at 8K and 8/32 at 32K. The [AC detail](../ProjectRouteRegret/report.json) retains two wrong and two capped 32K replies. The four seen K32 requests have different membership and timing order. The K32 report separately checks the published [23/24 field, 3/4 strict grade](../../docs/prefill/project-cycle2/README.md) by paragraph digest. It cannot derive correctness from the matched 64 IDs. None of these summaries establishes active state equality on the timed processes themselves.

* [Fast K32 attempt 1](../../docs/prefill/project-cycle2/evidence/fast-k32-01/summary.json) and [attempt 2](../../docs/prefill/project-cycle2/evidence/fast-k32-02/summary.json) share a registration. The former stopped at index 7 despite a zero return code. Plan-only caching could reuse the successful outcome for the stopped trial. Both attempts remain required, with distinct catalog stamps and summaries.
* The [K32 reference](../../docs/prefill/project-cycle2/evidence/k32-02/summary.json) changed computation. The [8K comparison](../../docs/prefill/project-cycle2/evidence/control8k-01/summary.json) changed 32 forced IDs. No G64↔K32 speed ranking is supported. A [shared K32](../../docs/prefill/project-cycle2/evidence/sharedk32-32704-01/summary.json) success supplies no zero-reuse timing. The [smaller G64 cache](../../docs/prefill/project-cycle2/evidence/tight-01/summary.json) grants no timing credit or cross-profile memory credit.
* The [two operand](../../docs/prefill/project-cycle2/evidence/operand-01/summary.json), [rolling](../../docs/prefill/project-cycle2/evidence/rolling-01/summary.json), [locality](../../docs/prefill/project-cycle2/evidence/locality-01/summary.json), [paired](../../docs/prefill/project-cycle2/evidence/pairedattn-01/summary.json) and [staggered](../../docs/prefill/project-cycle2/evidence/stag-01/summary.json) operator screens failed their gates. [Half operands](../../docs/prefill/project-cycle2/evidence/half-01/summary.json) measured synthetic arithmetic only. Neither those comparisons nor stopped [frequency](../../docs/prefill/project-cycle2/evidence/range-01/summary.json) or [value-group](../../docs/prefill/project-cycle2/evidence/v32-01/summary.json) trials can qualify a reader.

## Capacity checks

Protect a separate 2,560-row foreground chat and count 40 layers × 8 heads. The row charge is 46,080 bytes for G64, 48,640 for K32/V64. The [project host](../ProjectWidthAdmission/README.md) and [fast CLI](../ProjectFastK32/README.md) have different pitches. A K32 budget of 1,718,353,920 bytes covers the 32,768-row project case with chat, yet falls **49,807,360 bytes short** for the measured 33,792-row CLI. Applying the 45 MiB saving from the G64 memory experiment to that CLI would also give a false pass.

| Reader | Required KV including chat | 12 GiB example host shortfall |
| --- | ---: | ---: |
| G64 8K | 566,231,040 B | 0 B |
| G64 32K | 1,675,100,160 B | 64,373,792 B |
| K32/V64 32K | 1,768,161,280 B | 186,778,584 B |

The example adds 960 MiB of other commitments and 64 MiB of chat scratch to the rounded-up maximum observed process estimate and independent chat KV. The reader KV is already in that observed process cost. AC uses the greater arm estimate. K32 uses the pilot maximum including its audits. These hypothetical maxima do not measure simultaneous allocation or certify fit. A sample at or above the process limit vetoes comparison. Equality fits the inclusive host and KV checks. Missing bounds still block live use.

## Run and integrate

Python 3.10+, standard library. No raw records, checkpoint, tokenizer, executable, compiler or SDK. Run from the checkout containing the public summaries.

~~~sh
D=Research/ProjectDeviceDecision
python3 -I -B -S "$D/test_decision.py" -v
python3 -I -B -S "$D/decision.py"
~~~

Use review(repo) to inspect profiles and exclusions. Pass decide(request, repo) a dictionary with ticket equal to an exact profiles[i].ticket and integer kv_bytes, host_bytes, process_bytes, other_reserved_bytes and chat_scratch_bytes. The CLI accepts the same single JSON object with --stdin. Set --repo to choose a public packet root. For example, this prints the first historical comparator under the illustrative commitments.

~~~sh
python3 -I -B -S -c 'import json,runpy; d=runpy.run_path("Research/ProjectDeviceDecision/decision.py"); print(json.dumps(d["example"](d["review"]()["profiles"][0]["ticket"])))' | python3 -I -B -S "$D/decision.py" --stdin
~~~

The exact ticket describes a historical, prepared-ID, zero-reuse comparison on the declared 48 GiB M5 Pro on AC. It is caller-supplied metadata. It cannot attest a live device, request, model or binary. Invalid or unsupported tickets, corrupted joins and observed pressure vetoes return no historical comparator. The sole operational answer is action=existing_policy with live_winner=null, grant=false and launch=false. Any real handoff requires a separately authenticated complete same-profile trial, independent resource bounds and successful task and release checks.
