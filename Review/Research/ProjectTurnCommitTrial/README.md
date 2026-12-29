# Measuring completion of the aligned 16K follow-up

This is a **one-use, same-binary research pilot** of [TurnCommit](../ProjectTurnCommit/README.md). No new timing is claimed. The first-turn and follow-up inputs, weights, tokenization, 16-bit cache, 64-ID limits and natural stopping are fixed to the [original diagnostic](../ProjectFollowUpReview/README.md). The original first-visible miss at 424.071 ms stays on record.

The standard reader can commit a second native prediction before it learns that the first native prediction was a stop. The proposed follow-up limits only the initial window to one submission. If generation continues it immediately refills the ordinary two-command window. The decision sees no future ID. It happens after the first callback, so it cannot directly reduce the time to first text.

## Commands

Run from the project-cycle2 root. The Python checks need only the standard library. The optional source rendering reads the public sibling at `a21dc7fac2ce96e5e376af82a3367e11bbeb2167`. It does not invoke Git, compile, open the prompt file, inspect the checkpoint or run a device.

~~~sh
D=Research/ProjectTurnCommitTrial
python3 -I -B -S "$D/test_trial.py" -v
python3 -I -B -S "$D/test_trial.py" --source ../project-interactive-check -v
python3 -I -B -S "$D/pilot.py" dry --source ../project-interactive-check
~~~

The 16-file staged source map must hash to `3d81e3f5c9e77c47001a0ebe508d98d602b9c0a616ff4634111c6b9bb96933d3`. The pilot, review and reader files have SHA-256 digests `e41aa983206a0f4861ebad40b5f2d509405a55a404747bc84b52bc5a99ef9be1`, `40dedee1017f914b21ac26d25903f8d2f63ace65f293d7026e6b7652682d604e` and `4bc523f60fa92f6e796f5ce4e0e0427d14c0c0857418a70174273fb62cdb4e8e`.

### Authorized queue owner only

Use the original 48 GiB M5 Pro on macOS 27.2, AC, the direct exclusive parent wrapper, existing physical `.build` with more than 3 GiB free, original Xcode Release inventory and the aligned six-file 14B profile in STANDARD_MODEL. The extended 4× YaRN profile has a different configuration hash. The parent [stage](../ProjectFollowUpReview/stage.py) supplies the names and pins for all Release objects, Swift modules, headers, bundles, stock binary and synthetic fixture. Both the source directory and original products remain read-only.

~~~sh
export OS_CORE_QUEUE=1 OS_LOCAL_M5_QUEUE=1 OS_REQUIRE_POWER=1
D=Research/ProjectTurnCommitTrial
S=turn-window-01
bash "$LOCK" "$PY" -I -B -S "$D/pilot.py" build "$S"
~~~

Save the printed registration digest as PIN outside the slot before invoking collection. The source map and registration pin have different meanings. The registration binds the operator-built executable, five native objects, Release inventory, source identities, host, model, parent evidence, schedule and thresholds. The build compiles a separate copy of the native code, links the probe Swift host in place of the old CLI and omits the old engine and session objects. No installed reader or existing evidence is modified.

~~~sh
bash "$LOCK" "$PY" -I -B -S "$D/pilot.py" collect "$S" --pin "$PIN" --model "$STANDARD_MODEL"
~~~

Use one uninterrupted lock acquisition for collection. Keep the printed evidence_sha256 separately as SHA. The expected duration is several minutes. The hard limits are 120 seconds per child and 20 minutes for the series. The first exclusive creation of started.json consumes this registration. A failed slot is never resumed. Preserve it, including every completed record and the failure marker. No automatic fallback, retry or second inference is made after a failure. Unsupported requests remain on the unchanged installed reader outside this isolated experiment.

### CPU replay

Copy only the private slot's `trial` directory for independent replay. Never distribute its sibling `reader` or generated native dependencies.

~~~sh
"$PY" -I -B -S "$D/pilot.py" replay ".build/$S/trial" --pin "$PIN" --evidence "$SHA"
~~~

Use `--partial` for a terminal failure. An interrupted prefix supplies no speed comparison. The evidence digest covers the sorted compact JSON map of all trial filenames to file hashes, with a final LF. The chain starts at started.json and links every accepted event to the previous file. A complete run ends in closed.json after a second full model and build check. Truncated, altered, duplicate or extra records fail reconstruction. A hard interruption without a failure marker can only be described as unsealed. Recomputing a digest on an untrusted copy cannot create provenance.

The portable path uses the files in this directory, [TurnCommit](../ProjectTurnCommit/window.py), the three parent [FollowUpReview](../ProjectFollowUpReview/replay.py) scripts, ProjectStockMac/milestone_capture.py, ProjectOutcomes/kernel_power.py and the script pins in [review.py](review.py). It uses the public follow16-01 data and verified summary, aligned data/processes.jsonl and verified summary, and the original m1-v7 and m1-v9 streams and verified summaries. It needs no tokenizer, native siblings or checkpoint.

## Fixed protocol

| Physical indices | Policy | Purpose |
|---|---|---|
| 0, 1 | Ordinary, then narrow on the follow-up | Direct active-state audits at both turn boundaries |
| 2 | Narrow also on the initial four-ID parent | Untimed continuation and refill safety check with the identical two inputs |
| 3–14 | Ordinary/narrow, narrow/ordinary, repeated three times | Six timed pairs, each in two fresh processes |

Every process uses the same CLI. The supervisor supplies OS_TURN_WINDOW, OS_TURN_AUDIT and OS_TURN_PARENT_CHECK explicitly. Only job 2 permits the diagnostic parent challenge. This tests continuing after the initial window without introducing another question or changing the timed parent path. It does not establish performance or safety across arbitrary long answers.

Expect four exact parent IDs and the correct one-ID follow-up, both with an actual natural stop. Both stop IDs must agree with the first control because the historical output did not record the stop IDs. Parent commands submit five, wait four and publish 16,388 rows. The follow-up reuses those rows, appends 26 prompt IDs, waits once and publishes 16,415 rows. It submits twice under stock and once under narrow. All other dimensions, output text, prompt identity, callback order and capacity must agree with the original anchors.

The first three audits read all 80 K/V buffers directly after each native drain. In **every** process, after the measured follow-up API returns, the Swift host reborrows those retained tensors, verifies original addresses, pitch and non-overlapping extents, and hashes both the retained 16,388 rows and all 16,415 active rows. It visits each head in plane order. No inactive slack, speculative row or raw cache bytes enter the receipt. The first control's direct parent and final hashes must match both post-return roots. Every subsequent pair of roots must match that anchor. Digest agreement is a strong observation on this fixture, not a general proof of semantic equivalence.

External guards require the exclusive parent, all three flags, AC, exact host, no swap-out delta, three or fewer prelaunch idle observations with CPU idle at least 65% and GPU busy at most 15%, and unchanged assets. Model hashing before and after the series can warm OS file caches. Each child must exit successfully with empty stderr, exact output and a complete footprint trace. Poll after 0.75 s intervals, require at least two samples, no missed polls and no gap above 1.5 s. The process RSS, snapshot counters and adjusted sampled peak must stay below 12 GiB. A sampled peak provides no bound on brief transients.

## Clock interpretation and decision

`timed_mean_ms` includes all six timing observations per arm. First text, stop, native return and API return are **separate** follow-up offsets from before template assembly. Only a correct response with the observed natural stop counts as completed at `stop`. The later `post_stop` interval includes the callback return, any draining and bridge overhead. It cannot independently price a GPU command. `post_native` measures remaining synchronous API work. `series_stop` and `series_api` start with first-turn entry and include the inter-turn gap.

All post-return checks stay in process cost. `hash` measures the two-digest check. `post_to_reap` includes final snapshot, serialization, exit and parent observation delay. `launch_to_entry` includes startup and load. `child` is the whole process from spawn through wait4. Two host–child CLOCK_MONOTONIC boundaries and the independent Swift uptime interval must reconcile within 10 ms. Intervals overlap and must not be added indiscriminately. Direct audit processes, including the longer safety probe, are listed individually and excluded from timing means by registration.

A service signal requires all exactness and resource checks, at least five of six faster synchronous returns and, **in each pair order**, mean savings of at least 20 ms on both API and post-stop intervals, at least 5% on API time, and no regression in mean visible, natural-stop, native-return or cumulative stop and API clocks. Every first-visible miss at 300 ms remains visible. A post-stop win alone cannot be described as faster answer generation. Full child clocks and hash costs are reported independently. No dispatch, release, original first-text gate or new-document decision changes.
