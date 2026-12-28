# Pre-tail cache-pool observation

The original 32,704-ID ceiling trial crossed 12 GiB during request 8, `dropchat/edit_before`. Two of its 45 request samples reached the threshold. The maximum was 13,472,418,912 bytes. Falling strictly below 12 GiB from that value would require 587,517,025 bytes, about 560.3 MiB. No cache-pool counter was recorded in that original process.

The new instrumented probe brackets one optional cache clear immediately before private-tail allocation on an admitted partial edit. Both modes also bracket the existing clear after the first evaluated tail chunk. The comparison preserves the default 2,560 MiB KV limit and pause reserve, admission decisions and explicit slot releases.

## Register and collect

Use the probe built from `efa1dcd4d00c8af2f9ccfa1b50b32c076615f8b4` in a separate trusted directory. Keep a new study directory D for each length N. The frozen registrar needs only the verified sidecar and executable SHA-256. Run the command before hardware measurement. Add `--repo PATH` to each command when the pinned research checkout is separate from this checker.

~~~bash
R=Research/ProjectReclaim
python3 -I -B -S "$R/register.py" init "$D" --n "$N" --binary-sha256 "$HEX" --sidecar "$SIDECAR"
~~~

Record the printed pin, ceiling_pin and sidecar_sha256 outside D. The checked sidecar is now D/registration.json. Use the existing locked campaign driver on AC power with the same ten-file checkpoint and probe before and after each run. Set OS_PROJECT_RECLAIM_MODE to the mode printed for that invocation. A separate outer controller supplies the lock and records the start and end of each campaign inside the lock.

| Name | Mode | Phase folder relative to D |
| --- | --- | --- |
| controls | baseline | N-controls |
| edits | baseline | N-edits |
| 00 | baseline | 00/N-ceiling |
| 01 | clear | 01/N-ceiling |
| 02 | clear | 02/N-ceiling |
| 03 | baseline | 03/N-ceiling |

Stop at 01 for 8,192 IDs. Run through 03 for 32,704. For the first two invocations, load the frozen campaign driver with `ceiling["ref"]["load_driver"]()`, point its process-local PROBE at the registered binary and call `campaign(fixtures, phase_folder, n, phase)`. Use the existing ceiling runner for the numbered invocations.

~~~bash
python -I -B scripts/project/ceiling.py run "$N" --binary "$PROBE" \
  --sidecar "$D/registration.json" --stamp "$SIDECAR_SHA" --pin "$CEILING_PIN" \
  --fixtures "$FIXTURES" --root "$D/$NAME"
~~~

Append exactly one compact JSON line to D/clocks.jsonl per invocation in the registered order. Use sorted keys, no spaces between fields and a final LF. The keys are ended_ns, mode, name and started_ns. The timestamps are positive integer values from time.time_ns() around the whole invocation. The names are strings including leading zeros.

## Seal and audit

Use Python with the original local tokenizer and tokenizers 0.22.2. Both seal and replay require the same-length [prior ceiling package](../../docs/prefill/project-cycle/evidence) from the original `6a13916` probe. The checker independently verifies the fixed legacy plan, request and trace digests. The tests use the 8K package. While it is being assembled, `--reference-8k PATH` can supply the original folder containing 8192-ceiling for the isolated simulation.

~~~bash
python -I -B "$R/reclaim_test.py" --tokenizer "$TOKENIZER"
python -I -B "$R/reclaim.py" seal "$D" "$OUT" --pin "$PIN" --tokenizer "$TOKENIZER"
# Record the printed package digest externally as STAMP.
python -I -B "$R/reclaim.py" replay "$OUT" --stamp "$STAMP" --tokenizer "$TOKENIZER"
~~~

Use a new OUT and keep redirected output elsewhere. Only expected synthetic rows, numeric traces, verified allocator counters, registrations and checksums enter the package. No stderr stream, archive key, KV contents, weights, model directory or machine path travels. Timestamp and process evidence relies on the local collector.

## Confirm the measurement boundary

The original long study missed one memory poll during the edit control. Eight of eleven post-chunk measurements also saw the active count change while reading the counters. The pre-tail counts remained stable. Keep those results visible.

The second registered trial uses revision `fe72e80` and the [source delta](fence.diff) against `efa1dcd`. Both measurement modes explicitly synchronize the GPU stream after a partial prefix match and before the first evaluated tail chunk's pool measurement. The intervening evaluation, output rules, 2.5 GiB KV limit and modes stay the same. A stream completion does not guarantee that deferred releases have finished.

Use `fence.py` for init, seal and replay in a separate trial folder. The capture script stays the same. The long plan digest is `795b7f28fe103c097a63ece20d4527e1c4bd9ff25203a43f2043873af84072f1`. Preserve the two independent control phases and baseline, clear, clear, baseline order. Use this experiment only to compare the synchronized modes. Advance to new edits only if the original peak, coverage and allocator checks all pass. A second failure pauses this change.

## Read the result

A complete trial checks every active slot before and after each operation, exact predictions and cache digests against fresh controls from the new binary, all deferrals and agreement with the earlier probe. The report separates controls, edits and each ceiling process. Positive saved bytes mean a lower peak with the optional clear. Latency deltas subtract baseline from clear and include audit work. The request peak uses footprint samples timestamped from request start through its wall interval. The process peak also includes initialization and gaps. Neither is a continuous high-water mark.

Trial qualification requires both long pairs to reduce the whole-process and request-8 peaks, all clear peaks below 12 GiB and full sampling. The short pair cannot establish repetition. The separate capacity check compares the pre-tail pool and observed bytes released against the original excess. A smaller available pool cannot directly account for that excess. Sufficient capacity alone cannot establish causality. The four allocator snapshots are sequential reads, and pool bytes need not be resident. The report flags unexpected counter changes. No product eligibility or release follows.
