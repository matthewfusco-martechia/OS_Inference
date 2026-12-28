# Native cache widths on the eight seen 32K requests

Compare two separately built M5 readers. Both use the same native projection,
feed-forward and attention schedule, 4-bit key and value storage, the same ten
checkpoint inputs, model settings and Release objects. The control uses groups
of 64 for keys and values. K32 uses 32 for keys and 64 for values. The question
is whether each build transfers its own recorded answers to this schedule and
how their times compare **on this schedule**.

Only the device queue owner may launch this test, after separately checking the
FastK32 active-state study. That external prerequisite is outside this timing
collector. This check computes no cache digests and establishes no cache
identity. It says nothing about release readiness, the earlier timing target,
the 8K regression, authorized reuse or any reserved evaluation.

## Fixed order and decision

Each process reads one fresh 32,704-ID prompt and emits 64 forced predictions.
The eight prompts are in the earlier K32-02 order, after omitting its 8K pair.
Reverse the two profiles inside every pair. Names containing `held_out` denote
the earlier wording study's now-seen requests. Several requests share text.

| Indices | Case | First | Second |
|---|---|---|---|
| 00, 01 | baseline | K32 | G64 |
| 02, 03 | agent_b | G64 | K32 |
| 04, 05 | held_out_dictionary | G64 | K32 |
| 06, 07 | held_out_logbook | K32 | G64 |
| 08, 09 | archive_dictionary | K32 | G64 |
| 10, 11 | archive_logbook | G64 | K32 |
| 12, 13 | agent_a | G64 | K32 |
| 14, 15 | chat | K32 | G64 |

* Replay the complete earlier attempt chain. Check all 64 IDs within each
  profile against its corresponding answer, including after-stop predictions.
  Compare the first stop, prefix through stop, visibility, format, strict and
  positional grades, raw slots and private markers. Retain reproduced errors.
  The G64 anchors score 28/48 fields and 4/8 strict, and K32 scores 47/48 and 7/8.
* Match both stage digests, every staged source, the corresponding native
  decoder, both distinct executables, build receipts, model and raw prompt
  identities before launch. Recheck after completion. Require zero reuse, the
  expected width flag and a single matching route receipt. Both builds must
  report 16 chunks of width 2,044, 680 appends, 3,120 projections, 195 projection
  tails, 585 histories, 39 history tails and 624 fusions. Require the 33,792-row
  allocation at 46,080 or 48,640 bytes per row.
* Stop on the first failure, including a power change, swap-out, invalid
  measurement, polling gap above 1.5 seconds, unconfirmed miss, or sampled peak
  of at least 12 GiB. Separate confirmed final exit misses. Retain each attempt
  and never rerun an index. Finish all pairs if the only concern is slower time.
* `no_mean_loss` requires complete valid evidence. For both first-ID time and
  forced completion (first ID plus 63 divided by decode IDs per second), require
  K32's arithmetic mean to be at most G64's across all eight pairs, within each
  first-arm group of four, and in each of eight leave-one-request-out sets of
  seven. A single failed comparison holds the result. Per-request deltas,
  percentages and median deltas are K32 minus G64. Percentages for groups use
  the ratio of means. Median arm times and the median paired difference are
  separate measures. The per-profile memory counters are maxima. The sampled
  resident estimate, process footprint peak and resident readback measure
  different quantities. Polls can miss transient peaks.
* There is one observation per profile per request. Order subsets have
  different requests. This small transfer study gives no natural-stop timing,
  distributional estimate or speed comparison to the earlier commands.

## Run from the integrated repository root

Use the matched interpreter with tokenizers 0.22.2 and the macOS web2
dictionary. The synthetic tests require only standard Python 3.10 or later.
Set OLD to the K32-02 data folder. Put reports and external pins outside all
records folders.

```sh
R=Research/ProjectNativeWidthCheck
T="$OSCILLA_MODEL_DIR/tokenizer.json"
OLD=docs/prefill/project-cycle2/evidence/k32-02/data
OLDPIN=da3677a94585ccdd188c5159dc19643c110428b5cbf3a977a5e3f9b270449d10
OLDSHA=ed4ac870c7ed7b1753d124b7f8c05eb6dbac3fe9561593b44a933926e150421b
python3 -I -B -S "$R/test_width.py"
TOKENIZERS_PARALLELISM=false "$PY" -I -B "$R/test_width.py" \
  --tokenizer "$T" --screen "$OLD" "$OLDPIN" "$OLDSHA"
```

Set G and K to the two private ProjectNativeWidths stage folders containing
their compiled `oscilla` commands. The pinned manifests are
`553e79b2b975579cdbbec596a5957292910d0733ffbff9a7fca17c4d6c954024`
for G64 and `9c55e2dd7129c628973b0236fa9281e5bcbb969107b5ca23b4cd989fdcd688c5`
for K32. Set D to a new private directory. Record the returned plan digest as
PIN externally before any launch.

```sh
"$PY" -I -B "$R/width.py" init "$D" --screen "$OLD" "$OLDPIN" "$OLDSHA" \
  --tokenizer "$T" --g64 "$G/oscilla" --k32 "$K/oscilla"
```

Under the exclusive M5 lock with both OS_CORE_QUEUE and OS_LOCAL_M5_QUEUE set
to 1, invoke once per I from 0 through 15. Only `run` starts an engine. The
runner supplies OS_NATIVE_WIDTH and the exact input bytes.

```sh
"$PY" -I -B "$R/width.py" run "$D" --screen "$OLD" "$OLDPIN" "$OLDSHA" \
  --pin "$PIN" --g64 "$G/oscilla" --k32 "$K/oscilla" --index "$I"
```

## Export and replay

Set OUT to a new folder outside D. Record the seal's evidence_sha256 as SHA.
For a stopped attempt add `--partial` to seal and replay. A recorded failure
returns exit 1 even after a successful partial export. A clean prefix can be
reviewed with `replay --partial` but cannot be sealed.

```sh
"$PY" -I -B "$R/width.py" seal "$D" --screen "$OLD" "$OLDPIN" "$OLDSHA" \
  --pin "$PIN" --tokenizer "$T" --out "$OUT"
"$PY" -I -B "$R/width.py" replay "$OUT" --screen "$OLD" "$OLDPIN" "$OLDSHA" \
  --pin "$PIN" --tokenizer "$T" --evidence "$SHA"
```

The compact records include redacted output IDs, route and process receipts.
They exclude raw prompts, decoded answers, tensors and local paths. Keep OUT
alongside the parent capture and import it into the same evidence catalog under
a separate name. Replay uses the original ProjectFastK32Check runner, contract
and launch helpers and their ProjectActiveKV, ProjectSelective, ProjectG32Check
and scripts dependencies. It also needs the groups-comparison plan, the frozen
project-verification and project-quality manifests, and both
`docs/prefill/scheduling/m5/original/*-original-32704.json` anchors. CPU replay
needs no binaries, weights, new prompt panel or hardware.
