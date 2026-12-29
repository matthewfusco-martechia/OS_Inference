# Observe cold reader memory through process exit

**Decision remains NotBounded.** This one-shot research overlay records where a fresh process first reaches its memory high water and which allocations appear around opening, initialization, prompt evaluation and drain. It can disprove an allowance on the observed build. It cannot certify a maximum, distinguish every allocation owner or issue a dispatch grant.

## What changes

[TimedState](../ProjectTimedState/README.md) already checks all 64 predictions, the known scores including mistakes, the complete active G64 digest, dictionary prompt anchors, paired logbook state, route proofs, zero reuse and exact KV allocation on each timed request. It preserves the AC first-ID, visible-text and last-ID clocks, the synchronous native drain and the separately charged audit. Its parent collects periodic process estimates and waits for exit with wait4.

The new [stager](stage.py) requires those same private source, object, module, header, resource and recipe fingerprints. It builds a separate slot with the same local target names. Removing the observation statements recovers every prior generated file byte for byte. The original active-state observer, kernels, linked object list, evaluation and synchronization calls, callbacks, scorer and decode loop remain intact. The new binaries require the extra OS_LAUNCH_FOOTPRINT=1 flag. The controller supplies it only to the observed executable. No process can choose another arm or fall back on a touched request.

The [recorder](Footprint.swift.in) appends one LAUNCH_FOOTPRINT line to the original route and TIMED_STATE notices, after the ordinary command returns. The controller verifies the complete stderr fingerprint before replaying the original checks. It retains the same redacted 64 IDs, hashes, sampled process series and command clocks. No additional tokens, prompt text, pointers or model bytes are published.

## What each number means

Each phase has a begin and end relative to the original CLI entry. The sample contains task VM current physical footprint and resident size, their independent lifetime high water, internal, external and compressed bytes. Metal currentAllocatedSize starts only after the original guard touches the device. MLX active, cached and peak-active counters start after native open. A value of −1 means unavailable at that boundary. The plan binds the counter order, phase order, two raw shard lengths and page-rounded lengths under the same ten-input checkpoint attestation.

| Boundary | Evidence |
|---|---|
| entry, setup, tokenizer | Earliest task counters, validated request, tokenizer loaded before native open |
| opened, wrapped | Two disjoint, page-aligned native spans, native setup and the change across YaRN, model creation and MLX no-copy wrappers |
| loaded, ready | Existing model evaluation and synchronization before the original cache clear, then the initialized reader with zero KV |
| reserved, prepared | Logical lazy KV capacity, then prompt rows consumed before the held token |
| prefilled, drained | Evaluated 240 planes disjoint in address space from both mappings, then synchronous native return including all 64 callbacks |
| audited, serialized, scope_exit | Existing active-byte audit complete, ordinary stdout complete, command scope returned and weak native-owner status |
| parent exit | Original periodic samples, monotonic and wall clocks through confirmed exit, wait4 maximum RSS and postflight |

The one-shot process may encounter a warm filesystem cache. Preflight itself hashes the model. At opened, ready, prefilled, drained and audited, mincore counts resident pages through freshly borrowed shard pointers in 8,192-page batches. The two addresses and lengths must remain identical at every scan. File-cache pages can belong to other processes. The new range check and the existing cache checks prove virtual disjointness at the observed boundaries. They cannot rule out physical aliases, hidden copies, deferred releases or overlapping driver charges. Metal can count the model more than once through no-copy wrappers.

MLX resets **only the peak statistic** after each read from opened through serialized. The first high covers prior activity. Later readings can be zero when no new allocation occurred. For each interval, take the maximum of its endpoint and interior active values and intervening raw highs. The excess above its larger endpoint measures observed MLX activity beyond those two snapshots. The report includes the increase over ready during prefill and the signed residual *if* the whole allocated KV were present at that high. Lazy allocation, buffer reuse, asynchronous work and varying model ownership prevent interpreting that subtraction as isolated scratch. The reset and the preceding reads are separate calls. A native watermark rise indicates a new reported maximum. A plateau can hide substantial work. No new GPU wait, cache clear, extra model or second turn is introduced.

Keep logical KV, MLX active/cache, Metal allocation, process residency, charged footprint and mincore counts separate. Never sum the maxima. The cutoff is strictly below 12 GiB for each original process observation and each new task resident or footprint observation, including both native high waters. Metal and MLX are overlapping allocator views. They are displayed independently. The largest observed process value leaves at most the reported margin, with no protection for additional host commitments or future chat. The [cold admission review](../ProjectColdAdmission/README.md) still requires independently trusted, disjoint backing and route allowances.

All probes add cost, including residency walks before the first callback. Observation time covers the instrumented reads between their own ticks. It excludes some bookkeeping, observer setup and final marker serialization. No correction is subtracted. The process residual outside entry through scope_exit includes invocation, final serialization, teardown and parent reaping together. Their individual endpoints are unknown. Losing the weak owner does not guarantee every allocation was reclaimed. This is a memory study. Timings stay attached to their own measurements and cannot replace clean AC-02 clocks.

## Reproduce without a model

Run from the research checkout with Python 3.10+. The first test uses synthetic counters, the frozen public entries and inert collectors. The optional second test reads only the original Swift inputs and recipes. Dry staging additionally verifies the unchanged private Release dependencies without creating a slot or launching a process.

~~~sh
R=Research/ProjectLaunchFootprint
python3 -I -B -S "$R/test_footprint.py" -v
python3 -I -B -S "$R/test_footprint.py" --sources "$PB" -v
python3 -I -B -S "$R/stage.py" "$PB" --dry
~~~

The offline dependencies are the original [TimedState](../ProjectTimedState/README.md) stager, supervisor, template and their pinned dependencies. The CPU tests additionally use its frozen synthetic fixture helpers. Replay requires no model, tokenizer, SDK, native build or sibling checkout.

| Identity | SHA-256 |
|---|---|
| Original TimedState stage | 4baab5ab0ec1eb368896f4e5f8e9a595b4b38161a43073310669e5f8a20a3464 |
| New staged Swift set | bcc198534f689884f6be4a6fb5bd1cc58118eeea243701b2ec9a5e42216dbaed |
| New stage manifest | 9506292961cfa33309902b34cd8a159d15817a0446f6c16a08f31978b11c28c6 |
| Stage generator | 73fa3583854dea0dd0d2f3b029be7b0074d7a884086fb1b3bbfa6924fc00a15b |
| Study and replay | 60bc7c0cb8c04547aa8cfeffe58c0143c19317d05be9417374b32d7aabec1066 |

## Single-queue procedure

Only the coordinator builds or collects under the existing exclusive launcher. Use absolute paths. PB is the original M5 pbench. S, D and SEALED must be unused directories with existing parents outside PB and separate from any TimedState directories. PY is the approved interpreter with tokenizers 0.22.2. Keep the original OSCILLA_MODEL_DIR, system dictionary and AC controls. Save all pins and reports outside the run folders. The three environment flags do not acquire the lock.

~~~sh
set -eu
umask 077
R="$PWD/Research/ProjectLaunchFootprint"
export OS_CORE_QUEUE=1 OS_LOCAL_M5_QUEUE=1 OS_REQUIRE_POWER=1
test "$(python3 -I -B -S "$R/stage.py" "$PB" "$S")" = 9506292961cfa33309902b34cd8a159d15817a0446f6c16a08f31978b11c28c6
for name in tsref ts8 ts32; do
    bash "$LOCK" bash "$S/build$name.sh"
done
python3 -I -B -S "$R/stage.py" "$PB" "$S" --check
PIN=$(bash "$LOCK" "$PY" -I -B "$R/study.py" init "$D" --pbench "$PB" --slot "$S")
printf '%s\n' "$PIN" >"$D.pin"
for i in 0 1 2 3; do
    bash "$LOCK" "$PY" -I -B "$R/study.py" run "$D" --pbench "$PB" --slot "$S" --pin "$PIN" --index "$i" || break
done
python3 -I -B -S "$R/study.py" status "$D" --pin "$PIN"
~~~

Review four verified rows and a null failure before continuing. The 8K dictionary runs ref first, then current. The 8K logbook reverses order. The two 32K pairs reverse those orders. Each invocation rechecks all ten inputs, build identities, hardware, idle, pressure and AC before starting the one child. Each process has a 360 s deadline, with 750 ms sampling and a maximum 1.5 s gap. The original terminal-poll exception requires completed unchanged output and confirmed successful exit within 250 ms. No swap-out delta is allowed. The eight-process ceiling is 48 minutes excluding registration, building and guards.

~~~sh
for i in 4 5 6 7; do
    bash "$LOCK" "$PY" -I -B "$R/study.py" run "$D" --pbench "$PB" --slot "$S" --pin "$PIN" --index "$i" || break
done
python3 -I -B -S "$R/study.py" seal "$D" --pin "$PIN" --out "$SEALED" >"$D.summary"
~~~

A started attempt is consumed. On an exception the original handler kills and waits for a still-running child before removing the private per-invocation scratch directory. It retains a terminal failure and stops the sequence. Preserve any torn or interrupted attempt for investigation. Never delete a marker to retry. Seal complete or terminally stopped evidence. A failed study returns a nonzero exit even when the evidence is preserved. Keep the printed evidence digest independently as STAMP. After verifying the seal, the coordinator may retire only the disposable build slot under the same exclusive owner once no invocation is active. No cleanup command here removes registrations, failed attempts, source trees or recordings.

~~~sh
python3 -I -B -S "$R/study.py" replay "$SEALED" --pin "$PIN" --evidence "$STAMP" >"$D.replayed"
cmp "$D.summary" "$D.replayed"
~~~

For an independent link, supply the completed TimedState seal and both of its digests from their own trusted record. The extra check requires complete verified panels, all distinct instrumented executable identities, matching plan slots, all 512 IDs and original scores, eight active and eight prompt digests. A different logbook digest that was internally consistent within each panel still fails the link. Neither the slot names nor the existence of a previous file grants authority.

~~~sh
python3 -I -B -S "$R/study.py" replay "$SEALED" --pin "$PIN" --evidence "$STAMP" \
    --timed "$TS_SEALED" "$TS_PIN" "$TS_STAMP" >"$D.linked"
~~~
